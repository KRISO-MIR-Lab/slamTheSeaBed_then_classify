import socket
import numpy as np
import struct
import matplotlib.pyplot as plt

# --- [스크린샷 기반 설정값 수정] ---
ICLISTEN_IP = '169.254.137.19'  # 스크린샷의 Device IP
DATA_PORT = 51678              # 스크린샷의 WAV Data Stream (TCP)
# --------------------------------

BUFFER_SIZE = 4096

def check_connection_and_stream():
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client_socket.settimeout(5) # 5초 타임아웃 설정 (연결 실패 시 무한 대기 방지)

    try:
        print(f"Connecting to {ICLISTEN_IP}:{DATA_PORT}...")
        client_socket.connect((ICLISTEN_IP, DATA_PORT))
        print("✅ Connected successfully!")

        # 데이터 수신 테스트 (패킷 일부만 읽어봄)
        raw_data = client_socket.recv(BUFFER_SIZE)

        if raw_data:
            print(f"Received {len(raw_data)} bytes of data.")
            # 데이터 포맷 확인을 위해 앞부분 10바이트만 16진수로 출력
            print("Hex Header check:", raw_data[:10].hex())

            # (참고) icListen은 24bit 데이터를 보내는 경우가 많습니다.
            # 데이터가 깨져 보인다면 24bit -> 32bit 변환 로직이 필요할 수 있습니다.

        else:
            print("Connected, but no data received.")

    except socket.timeout:
        print("❌ Connection Timed Out. PC와 하이드로폰이 같은 네트워크 대역인지 확인하세요.")
    except ConnectionRefusedError:
        print("❌ Connection Refused. 포트 번호가 맞는지, 장비가 켜져있는지 확인하세요.")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        client_socket.close()

if __name__ == "__main__":
    check_connection_and_stream()