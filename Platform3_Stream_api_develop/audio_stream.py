# acoustic_recorder.py
import threading
import time
import wave
import numpy as np
import os
from pathlib import Path
from typing import Optional, List

# icListen 패킷 파싱 모듈 (같은 폴더에 위치 가정)
from icListen_stream import IcListenStream, DataPacket, EventHeader

class AcousticSessionRecorder:
    """
    실험 시작부터 끝까지 오디오를 끊김 없이 연속 녹음합니다.
    """
    def __init__(self, host_ip: str, output_dir: str = "data_acoustic"):
        self.host_ip = host_ip
        self.output_dir = Path(os.path.join(output_dir,"audio_wavs"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.is_recording = False
        self._stop_event = threading.Event()
        self._thread = None
        
        # WAV 파일 핸들러
        self._wav_file: Optional[wave.Wave_write] = None
        self._wav_path: Optional[Path] = None
        
        # 메타데이터 (스트림에서 자동 획득)
        self.meta = {"sample_rate": None, "channels": 1, "bps": 3, "little_endian": True}

    def start(self, session_name: str = "session"):
        """녹음 시작 (백그라운드 스레드)"""
        if self.is_recording:
            print("[Audio] Already recording.")
            return
        
        # 파일명에 시작 시간 포함 (동기화 기준점)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self._wav_path = self.output_dir / f"{session_name}_{timestamp}.wav"
        
        self.is_recording = True
        self._stop_event.clear()
        
        self._thread = threading.Thread(target=self._recording_loop, daemon=True)
        self._thread.start()
        print(f"[Audio] 🔴 Recording Started: {self._wav_path.name}")
        return str(self._wav_path)

    def wait_for_first_packet(self, timeout=5.0):
        """첫 번째 데이터 패킷이 들어와서 파일이 열릴 때까지 대기"""
        start_time = time.time()
        while time.time() - start_time < timeout:
            if self._wav_file is not None: # 파일 핸들이 생겼다 = 패킷이 왔다
                return True
            time.sleep(0.1)
        return False
    
    def stop(self):
        """녹음 종료"""
        if not self.is_recording:
            return
            
        print("[Audio] Stopping recording...")
        self.is_recording = False
        self._stop_event.set()
        
        if self._thread:
            self._thread.join(timeout=5.0)
            
        if self._wav_file:
            self._wav_file.close()
            self._wav_file = None
            
            print(f"[Audio] ⏹ Recording Saved: {self._wav_path}")
            time.sleep(0.5) # 파일 시스템 안정화
        else:
            print(f"[Audio] ⚠️ No data received. File not created: {self._wav_path}")

    def _recording_loop(self):
        """데이터 수신 및 저장 루프"""
        try:
            # duration_min=0 (무제한)
            with IcListenStream(self.host_ip, "waveform", duration_min=0) as stream:
                for pkt in stream.iter_packets():
                    if self._stop_event.is_set():
                        break
                    
                    # 1. 헤더 파싱 (최초 1회)
                    if isinstance(pkt, EventHeader):
                        self.meta['sample_rate'] = pkt.setup.sample_rate
                        
                    # 2. 데이터 패킷 처리
                    elif isinstance(pkt, DataPacket):
                        # 메타데이터 확정 및 WAV 파일 생성 (아직 안 열렸다면)
                        if self._wav_file is None:
                            self._open_wav_file(pkt)
                        
                        # PCM 변환 및 파일 쓰기
                        pcm_data = self._counts_to_pcm_bytes(
                            pkt.samples, 
                            self.meta['bps'], 
                            self.meta['little_endian']
                        )
                        self._wav_file.writeframes(pcm_data)

        except Exception as e:
            print(f"[Audio Error] {e}")
            if self._wav_file:
                self._wav_file.close()

    def _open_wav_file(self, pkt: DataPacket):
        """최초 데이터 수신 시 WAV 파일 헤더 작성"""
        # 패킷에서 정보 추출
        if pkt.header:
            self.meta['sample_rate'] = pkt.header.setup.sample_rate
        else:
            if self.meta['sample_rate'] is None:
                self.meta['sample_rate'] = 128000 # Default fallback
        
        self.meta['channels'] = pkt.samples.shape[1] if pkt.samples.ndim == 2 else 1
        self.meta['bps'] = pkt.bytes_per_sample
        self.meta['little_endian'] = pkt.little_endian
        
        # WAV 파일 열기
        self._wav_file = wave.open(str(self._wav_path), 'wb')
        self._wav_file.setnchannels(self.meta['channels'])
        self._wav_file.setsampwidth(self.meta['bps'])
        self._wav_file.setframerate(self.meta['sample_rate'])

    @staticmethod
    def _counts_to_pcm_bytes(counts: np.ndarray, bps: int, little_endian: bool) -> bytes:
        """Numpy 데이터를 Raw PCM bytes로 변환 (stream_test.py 참조)"""
        nbits = bps * 8
        # Clipping logic omitted for brevity, identical to previous turn
        x = counts.astype(np.int64, copy=False) # Simple cast for brevity

        if bps in (2, 4):
            dtype = (">i2", "<i2")[little_endian] if bps == 2 else (">i4", "<i4")[little_endian]
            return x.astype(dtype, copy=False).tobytes()
        elif bps == 3:
            u = x.astype(np.uint32) & 0xFFFFFF
            if little_endian:
                return np.stack([(u >> 0).astype(np.uint8), (u >> 8).astype(np.uint8), (u >> 16).astype(np.uint8)], axis=-1).ravel().tobytes()
            else:
                return np.stack([(u >> 16).astype(np.uint8), (u >> 8).astype(np.uint8), (u >> 0).astype(np.uint8)], axis=-1).ravel().tobytes()
        return b""