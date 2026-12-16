#!/usr/bin/env python3
"""
실험 폴더 점검 스크립트.

사용법:  python check_block.py <실험 폴더> [<실험 폴더> ...]
예:      python check_block.py ../data_new/big_rock/20261216_101500_blk01_big_rock_v0.2

실험 폴더 = run_exp.py 가 만든 <timestamp>_<name>/ (audio/, robot_raw/, event_timestamps.txt, config.json).

하는 일:
  - event_timestamps.txt 에서 총 시도 / 성공 / 실패(사유별) 집계
  - 성공 샘플마다 wav(존재, 샘플레이트, 길이)와 로봇 npy(shape) 확인
  - 로봇 데이터에서 |Fz| 최대값, 충돌 시점, 충돌 직전 50 ms 의 EE z 기울기로 실제 충돌 속도 계산
  - 무접촉 폴더는 |Fz| 최대값이 임계값 미만인지 확인
  - 폴더당 한 줄을 <data_root>/block_summary.csv 에 추가

로봇 npy 열(0부터): 0 time, 1-3 EE x y z, 4-9 O_F_ext_hat_K (Fz = 6), 10-16 q, 17-23 tau_ext
"""
import argparse
import csv
import json
import os
import sys
import wave
from collections import Counter
from datetime import datetime

import numpy as np

COL_TIME, COL_Z, COL_FZ = 0, 3, 6
N_COLS = 24
EXPECTED_SR = 128000
PRE_IMPACT_MS = 50          # 실제 충돌 속도를 구하는 구간 [ms]
N_ROWS_RANGE = (500, 10000)  # 1 kHz x 수 초
VEL_TOLERANCE = 0.25        # 실제 속도가 명령 속도와 이 비율 넘게 다르면 표시
# 녹음 시작부터 로봇 기록 첫 행까지의 시간 [s]. 재실험 데이터에서 잰 값(7.22 +- 0.1 s):
# 첫 패킷 뒤 2 s 대기 + 준비 자세 이동 + 2 s 대기 + 준비 100 주기
AUDIO_ROBOT_OFFSET_S = 7.22
AUDIO_AFTER_IMPACT_S = 0.7  # dataset_bringup.py 가 충돌 뒤로 잘라 쓰는 길이 [s]
AUDIO_AFTER_MARGIN_S = 0.1  # 위 시간 추정의 오차 여유 [s]

SUMMARY_COLUMNS = [
    "checked_at", "folder", "block", "material", "box_id", "mode", "base_yaw_deg",
    "cmd_vel", "thresh_f", "thresh_g", "attempts", "success", "fail", "fail_reasons",
    "wav_ok", "npy_ok", "fz_max_mean", "fz_max_min", "fz_max_max", "impact_found",
    "actual_vel_mean", "actual_vel_std", "actual_vel_min", "actual_vel_max",
    "impact_z_mean", "impact_z_min", "impact_z_max", "issues",
]


def read_log(log_path):
    """event_timestamps.txt 를 읽는다 (1차 형식: Fail_Reason 열 없음, 새 형식: 있음)."""
    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row.setdefault("Fail_Reason", "")
    return rows


def wav_info(path):
    """(sample_rate, channels, bytes_per_sample, duration_s, peak_dbfs, clipped)"""
    with wave.open(path, "rb") as w:
        sr, ch, bps, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    peak_dbfs, clipped = float("nan"), 0
    if n > 0 and bps in (2, 3, 4):
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, bps)
        x = np.zeros(len(b), dtype=np.int64)
        for i in range(bps - 1):
            x |= b[:, i].astype(np.int64) << (8 * i)
        x |= b[:, bps - 1].astype(np.int8).astype(np.int64) << (8 * (bps - 1))
        full_scale = float(2 ** (8 * bps - 1))
        peak = np.abs(x).max()
        peak_dbfs = 20 * np.log10(peak / full_scale) if peak > 0 else float("-inf")
        clipped = int((np.abs(x) >= full_scale - 1).sum())
    return sr, ch, bps, (n / sr if sr else 0.0), peak_dbfs, clipped


def find_impact_index(fz_abs, f_th, g_th, dt=0.001):
    """제어 루프와 같은 조건(|Fz| > f_th and d|Fz|/dt > g_th)을 처음 만족하는 행. 없으면 None."""
    grad = np.diff(fz_abs) / dt
    hit = np.flatnonzero((fz_abs[1:] > f_th) & (grad > g_th))
    return int(hit[0]) + 1 if len(hit) else None


def slope(t, z):
    """z(t) 의 1차 기울기 [m/s]."""
    if len(t) < 10:
        return float("nan")
    t = t - t[0]
    if t[-1] <= 0:
        return float("nan")
    return float(np.polyfit(t, z, 1)[0])


def check_folder(folder, expected_sr=EXPECTED_SR):
    folder = os.path.abspath(folder.rstrip("/"))
    log_path = os.path.join(folder, "event_timestamps.txt")
    cfg_path = os.path.join(folder, "config.json")
    if not os.path.exists(log_path):
        print(f"\n[{os.path.basename(folder)}] event_timestamps.txt 가 없습니다. 실험 폴더가 아닙니다.")
        return None

    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    mode = cfg.get("mode", "impact")
    rows = read_log(log_path)
    ok_rows = [r for r in rows if r.get("Success_Flag", "").strip() == "1"]
    fail_rows = [r for r in rows if r.get("Success_Flag", "").strip() != "1"]
    reasons = Counter(r["Fail_Reason"].strip() or "unknown" for r in fail_rows)

    issues = []
    samples = []
    for r in ok_rows:
        s = {"iter": r["Iter"], "audio": r["Audio_File"], "cmd_vel": float(r["Velocity"]),
             "f_th": float(r["Thresh_F"]), "g_th": float(r["Thresh_G"]),
             "log_impact_z": float(r["Impact_Z"]), "flags": []}

        # ---- wav ----
        wav_path = os.path.join(folder, "audio", r["Audio_File"])
        s["wav_ok"] = False
        if not os.path.exists(wav_path):
            s["flags"].append("wav 없음")
        else:
            try:
                sr, ch, bps, dur, peak_dbfs, clipped = wav_info(wav_path)
                s.update(sr=sr, dur=dur, peak_dbfs=peak_dbfs)
                s["wav_ok"] = (sr == expected_sr and dur > 0)
                if sr != expected_sr:
                    s["flags"].append(f"sr {sr}")
                if dur <= 0:
                    s["flags"].append("빈 wav")
                if clipped:
                    s["flags"].append(f"클리핑 {clipped}")
            except Exception as e:
                s["flags"].append(f"wav 오류 {type(e).__name__}")

        # ---- robot npy ----
        npy_path = os.path.join(folder, "robot_raw", r["Robot_File"])
        s["npy_ok"] = False
        if not os.path.exists(npy_path):
            s["flags"].append("npy 없음")
        else:
            a = np.load(npy_path)
            s["shape"] = a.shape
            shape_ok = a.ndim == 2 and a.shape[1] == N_COLS
            n_ok = shape_ok and N_ROWS_RANGE[0] <= a.shape[0] <= N_ROWS_RANGE[1]
            s["npy_ok"] = bool(n_ok)
            if not shape_ok:
                s["flags"].append(f"shape {a.shape}")
            elif not n_ok:
                s["flags"].append(f"N {a.shape[0]}")
            if shape_ok and a.shape[0] > 1:
                t, z, fz = a[:, COL_TIME], a[:, COL_Z], np.abs(a[:, COL_FZ])
                s["fz_max"] = float(fz.max())
                s["z_min"] = float(z.min())
                dt_med = float(np.median(np.diff(t)))
                if not (0.0008 < dt_med < 0.0012):
                    s["flags"].append(f"dt {dt_med * 1000:.2f} ms")

                if mode == "nocontact":
                    # 닿지 않았어야 한다: |Fz| 최대값이 임계값 미만인지
                    s["below_threshold"] = bool(s["fz_max"] < s["f_th"])
                    if not s["below_threshold"]:
                        s["flags"].append("Fz 임계값 초과")
                    # 20 ms 창으로 본 최대 하강 속도
                    w = 20
                    if len(z) > w:
                        v = (z[w:] - z[:-w]) / (t[w:] - t[:-w])
                        s["actual_vel"] = float(-v.min())
                else:
                    idx = find_impact_index(fz, s["f_th"], s["g_th"])
                    s["impact_idx"] = idx
                    if idx is None:
                        s["flags"].append("충돌 시점 없음")
                    else:
                        s["impact_z"] = float(z[idx])
                        # 스트림이 밀려 녹음이 충돌 직후(또는 전)에 끝나는 경우가 있다
                        if s.get("dur"):
                            s["audio_after"] = s["dur"] - (AUDIO_ROBOT_OFFSET_S + idx / 1000.0)
                            if s["audio_after"] < AUDIO_AFTER_IMPACT_S + AUDIO_AFTER_MARGIN_S:
                                s["flags"].append(f"충돌 뒤 녹음 {max(s['audio_after'], 0.0):.2f} s (추정)")
                        if abs(s["impact_z"] - s["log_impact_z"]) > 0.0005:
                            s["flags"].append(f"Impact_Z 불일치 {1000 * (s['impact_z'] - s['log_impact_z']):+.1f} mm")
                        lo = max(0, idx - PRE_IMPACT_MS)
                        s["actual_vel"] = -slope(t[lo:idx], z[lo:idx])
                        if not np.isfinite(s["actual_vel"]):
                            s["flags"].append("속도 계산 불가")
                        elif abs(s["actual_vel"] - s["cmd_vel"]) > VEL_TOLERANCE * s["cmd_vel"]:
                            s["flags"].append("속도 차이 큼")
        samples.append(s)
        if s["flags"]:
            issues.append(f"iter {s['iter']}: " + ", ".join(s["flags"]))

    # ---- 출력 ----
    name = os.path.basename(folder)
    print("\n" + "=" * 100)
    print(f"[{name}]  mode={mode}  block={cfg.get('block', '')}  material={cfg.get('material', '')}  "
          f"box={cfg.get('box_id', '')}  yaw={cfg.get('base_yaw_deg', 0)}")
    reason_text = ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())) or "-"
    print(f"시도 {len(rows)} / 성공 {len(ok_rows)} / 실패 {len(fail_rows)}  (실패 사유: {reason_text})")

    def fmt(v, spec, missing="-"):
        return format(v, spec) if isinstance(v, (int, float)) and np.isfinite(v) else missing

    if samples:
        vel_title = "최대하강v" if mode == "nocontact" else "실제v"
        z_title = "최저z" if mode == "nocontact" else "충돌z"
        print(f"{'Iter':>4} {'wav':<14} {'sr':>7} {'길이s':>6} {'peak dBFS':>9} {'npy N':>6} "
              f"{'|Fz|max':>8} {'명령v':>6} {vel_title:>8} {'비율':>5} {z_title:>7}  비고")
        for s in samples:
            actual = s.get("actual_vel", float("nan"))
            ratio = actual / s["cmd_vel"] if np.isfinite(actual) and s["cmd_vel"] else float("nan")
            z_val = s.get("z_min") if mode == "nocontact" else s.get("impact_z", float("nan"))
            n_rows = s["shape"][0] if "shape" in s else "-"
            print(f"{s['iter']:>4} {s['audio']:<14} {s.get('sr', '-'):>7} {fmt(s.get('dur'), '6.2f'):>6} "
                  f"{fmt(s.get('peak_dbfs'), '9.1f'):>9} {n_rows:>6} {fmt(s.get('fz_max'), '8.2f'):>8} "
                  f"{s['cmd_vel']:>6.3f} {fmt(actual, '8.4f'):>8} {fmt(ratio, '5.2f'):>5} {fmt(z_val, '7.4f'):>7}  "
                  f"{', '.join(s['flags'])}")
    if mode == "nocontact" and samples:
        stop_z = cfg.get("stop_z")
        below = sum(1 for s in samples if s.get("below_threshold"))
        print(f"무접촉 확인: |Fz| 최대값이 임계값({samples[0]['f_th']:.2f} N) 미만 {below}/{len(samples)}"
              + (f", stop_z {stop_z}" if stop_z is not None else ""))
    if not ok_rows:
        issues.append("성공 샘플 없음")
    print("문제: " + ("; ".join(issues) if issues else "없음"))

    # ---- 요약 행 ----
    def stat(key, fn):
        vals = [s[key] for s in samples if key in s and np.isfinite(s[key])]
        return f"{fn(vals):.4f}" if vals else ""

    first = rows[0] if rows else {}
    summary = {
        "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "folder": name,
        "block": cfg.get("block", ""), "material": cfg.get("material", ""), "box_id": cfg.get("box_id", ""),
        "mode": mode, "base_yaw_deg": cfg.get("base_yaw_deg", ""),
        "cmd_vel": first.get("Velocity", ""), "thresh_f": first.get("Thresh_F", ""), "thresh_g": first.get("Thresh_G", ""),
        "attempts": len(rows), "success": len(ok_rows), "fail": len(fail_rows),
        "fail_reasons": ";".join(f"{k}:{v}" for k, v in sorted(reasons.items())),
        "wav_ok": sum(1 for s in samples if s["wav_ok"]),
        "npy_ok": sum(1 for s in samples if s["npy_ok"]),
        "fz_max_mean": stat("fz_max", np.mean), "fz_max_min": stat("fz_max", np.min), "fz_max_max": stat("fz_max", np.max),
        "impact_found": "" if mode == "nocontact" else sum(1 for s in samples if s.get("impact_idx") is not None),
        "actual_vel_mean": stat("actual_vel", np.mean), "actual_vel_std": stat("actual_vel", np.std),
        "actual_vel_min": stat("actual_vel", np.min), "actual_vel_max": stat("actual_vel", np.max),
        "impact_z_mean": stat("z_min" if mode == "nocontact" else "impact_z", np.mean),
        "impact_z_min": stat("z_min" if mode == "nocontact" else "impact_z", np.min),
        "impact_z_max": stat("z_min" if mode == "nocontact" else "impact_z", np.max),
        "issues": " | ".join(issues),
    }
    return {"summary": summary, "samples": samples, "issues": issues, "data_root": cfg.get("data_root", "")}


def append_summary(path, summary):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(summary)


def main():
    parser = argparse.ArgumentParser(description="실험 폴더 점검 (로그 집계, wav/npy 확인, 실제 충돌 속도)")
    parser.add_argument("folders", nargs="+", help="실험 폴더 (<timestamp>_<name>/)")
    parser.add_argument("--summary", default="",
                        help="요약을 추가할 csv (기본: config.json 의 data_root 아래 block_summary.csv)")
    parser.add_argument("--no_summary", action="store_true", help="csv 에 쓰지 않고 화면에만 출력")
    parser.add_argument("--audio_sr", type=int, default=EXPECTED_SR, help="기대하는 샘플레이트 [Hz]")
    args = parser.parse_args()

    any_issue = False
    for folder in args.folders:
        result = check_folder(folder, expected_sr=args.audio_sr)
        if result is None:
            any_issue = True
            continue
        any_issue = any_issue or bool(result["issues"])
        if args.no_summary:
            continue
        summary_path = args.summary
        if not summary_path and result["data_root"] and os.path.isdir(result["data_root"]):
            summary_path = os.path.join(result["data_root"], "block_summary.csv")
        if summary_path:
            append_summary(summary_path, result["summary"])
            print(f"-> 요약 추가: {summary_path}")
        else:
            print("-> 요약 csv 위치를 알 수 없어 쓰지 않았습니다 (--summary 로 지정하세요)")

    sys.exit(1 if any_issue else 0)


if __name__ == "__main__":
    main()
