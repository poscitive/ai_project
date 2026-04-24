from __future__ import annotations
"""ESP32-S3-WROOM-1 → 서버 WebSocket 오디오 입력.

ESP32가 I2S 마이크로 받은 PCM을 WebSocket 바이너리 프레임으로 흘려보내면,
서버가 BUFFER_SEC만큼 모아 Yamnet 탐지기에 넘기고 결과를 돌려준다.

프로토콜
--------
URL
    ws://<server>:<port>/ws/audio

클라이언트 → 서버
    - 바이너리 프레임(권장): 16kHz / 16-bit signed little-endian / mono PCM 연속 스트림.
      한 프레임 안의 샘플 수는 자유. 서버가 알아서 누적 후 윈도우로 잘라낸다.
    - 텍스트 프레임(선택): {"type": "config", "sample_rate": 16000} — 현재는 로그용.
    - 텍스트 프레임 {"type": "reset"} 을 보내면 서버 버퍼를 비운다.

서버 → 클라이언트 (모두 JSON)
    {"type": "ready", "sample_rate": 16000, "buffer_sec": 1.92}
        — 접속 직후 1회
    {"type": "silence", "rms": 0.0012}
        — 윈도우가 조용해서 스킵한 경우
    {"type": "detection", "is_anomaly": true, "max_sim": 0.87,
     "rms": 0.04, "frames": 3, "threshold": 0.80}
    {"type": "error", "message": "..."}

ESP32 펌웨어 쪽 메모
-----------------
- 48kHz로 샘플링해서 서버에서 16kHz로 다시 샘플링하는 것보단, ESP32에서
  16kHz로 샘플링(혹은 decimate)해서 보내는 편이 대역폭/지연이 훨씬 낫다.
- int16 little-endian 이 기본 가정이다. 다른 포맷을 쓰려면 config 메시지에
  {"format": "int16" | "float32"} 를 같이 보내도록 확장하면 된다.
"""

"""ESP32-S3-WROOM-1 → 서버 WebSocket 오디오 입력 (Dual Centroid 버전).

ESP32가 I2S 마이크로 받은 PCM을 WebSocket으로 쏘면,
서버가 1.92초 단위로 모아서 Dual Centroid 엔진으로 Break/Release를 경합 판별.
"""

import asyncio
import json
import logging
import os
from typing import Optional

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import tensorflow_hub as hub
from sklearn.metrics.pairwise import cosine_similarity

router = APIRouter()
log = logging.getLogger(__name__)

# ── 설정 ────────────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
BUFFER_SEC = 0.96                       # 1회 분석 윈도우 길이
BUFFER_SAMPLES = int(SAMPLE_RATE * BUFFER_SEC)
BUFFER_BYTES_INT16 = BUFFER_SAMPLES * 2  # int16 기준
MIN_RMS = 0.003                          # 이보다 조용하면 AI 연산 스킵


# ── 🧠 Dual Centroid AI 엔진 (새로 탑재) ────────────────────────────────
class DualYamnetDetector:
    def __init__(self):
        log.info("DualYamnetDetector (경합 엔진) 초기화 중...")
        
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.abspath(os.path.join(current_dir, "../../model/yamnet"))
        
        centroid_path = os.path.join(model_dir, "anomaly_centroid.npy")
        config_path = os.path.join(model_dir, "anomaly_config.json")

        if not os.path.exists(centroid_path):
            raise FileNotFoundError(f"Centroid 파일이 없습니다: {centroid_path}")

        # 1. 2개의 Centroid 로드
        centroids_dict = np.load(centroid_path, allow_pickle=True).item()
        self.break_centroid = centroids_dict["break"]
        self.release_centroid = centroids_dict["release"]

        # 2. 2개의 Threshold 설정 로드
        with open(config_path) as f:
            config = json.load(f)
        self.th_break = config["threshold_break"]
        self.th_release = config["threshold_release"]
        self.frame_len = int(config.get("frame_sec", 0.96) * SAMPLE_RATE)
        self.hop_len = int(config.get("hop_sec", 0.48) * SAMPLE_RATE)
        self.min_frame_rms = config.get("min_frame_rms", 0.01)

        # 3. 구글 YAMNet 로드
        self.model = hub.load("https://tfhub.dev/google/yamnet/1")
        log.info(f"AI 엔진 준비 완료 (💥 Break 커트라인: {self.th_break:.2f} | 〰️ Release 커트라인: {self.th_release:.2f})")

    def peak_normalize(self, wav, target=0.95):
        peak = float(np.max(np.abs(wav)))
        return wav if peak < 1e-6 else wav * (target / peak)

    def predict(self, pcm):
        wav = self.peak_normalize(pcm)

        if len(wav) < self.frame_len:
            wav = np.pad(wav, (0, self.frame_len - len(wav)))
        frames = []
        for start in range(0, len(wav) - self.frame_len + 1, self.hop_len):
            chunk = wav[start:start + self.frame_len]
            if np.sqrt(np.mean(chunk ** 2)) >= self.min_frame_rms:
                frames.append(chunk)
        if not frames:
            frames = [wav[:self.frame_len]]

        # 채점 진행
        sims_break, sims_release = [], []
        for frame in frames:
            _, embeddings, _ = self.model(frame.astype(np.float32))
            emb = embeddings.numpy()[0]
            s_b = float(cosine_similarity(emb.reshape(1, -1), self.break_centroid.reshape(1, -1))[0][0])
            s_r = float(cosine_similarity(emb.reshape(1, -1), self.release_centroid.reshape(1, -1))[0][0])
            sims_break.append(s_b)
            sims_release.append(s_r)

        max_b = max(sims_break) if sims_break else 0.0
        max_r = max(sims_release) if sims_release else 0.0

        # 핵심 판별 로직 (Competition)
        status = "NORMAL"
        if max_b >= self.th_break and max_r >= self.th_release:
            status = "BREAK" if max_b > max_r else "RELEASE"
        elif max_b >= self.th_break:
            status = "BREAK"
        elif max_r >= self.th_release:
            status = "RELEASE"

        return max_b, max_r, status, len(frames)


# ── 싱글톤 엔진 관리 ─────────────────────────────────────────────────────
_detector: Optional[DualYamnetDetector] = None
_detector_lock = asyncio.Lock()

async def get_detector() -> DualYamnetDetector:
    """Yamnet 모델을 딱 한 번만 로드하고 이후엔 재사용한다."""
    global _detector
    if _detector is not None:
        return _detector
    async with _detector_lock:
        if _detector is None:
            _detector = await asyncio.to_thread(DualYamnetDetector)
    return _detector


# ── WebSocket 엔드포인트 ────────────────────────────────────────────────
@router.websocket("/ws/audio")
async def audio_ws(ws: WebSocket):
    await ws.accept()
    client = f"{ws.client.host}:{ws.client.port}" if ws.client else "?"
    log.info("📡 ESP32 WS 접속 성공: %s", client)

    try:
        detector = await get_detector()
    except Exception as e:
        log.exception("Detector 로드 실패")
        await ws.send_json({"type": "error", "message": f"detector load failed: {e}"})
        await ws.close()
        return

    await ws.send_json({
        "type": "ready",
        "sample_rate": SAMPLE_RATE,
        "buffer_sec": BUFFER_SEC,
        "th_break": detector.th_break,
        "th_release": detector.th_release,
    })

    buf = bytearray()
    try:
        while True:
            msg = await ws.receive()

            if msg["type"] == "websocket.disconnect":
                break

            if (text := msg.get("text")) is not None:
                await _handle_text(ws, text, buf)
                continue

            data = msg.get("bytes")
            if not data:
                continue

            buf.extend(data)
            while len(buf) >= BUFFER_BYTES_INT16:
                window = bytes(buf[:BUFFER_BYTES_INT16])
                del buf[:BUFFER_BYTES_INT16]
                await _process_window(ws, window, detector)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.exception("WS 처리 중 오류")
        try:
            await ws.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
    finally:
        log.info("🔌 ESP32 WS 연결 종료: %s", client)


async def _handle_text(ws: WebSocket, text: str, buf: bytearray) -> None:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return

    kind = payload.get("type")
    if kind == "reset":
        buf.clear()
    elif kind == "config":
        log.info("ESP32 config: %s", payload)


async def _process_window(ws: WebSocket, pcm_bytes: bytes, detector: DualYamnetDetector) -> None:
    pcm = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(pcm ** 2)))

    # 조용할 때 연산은 건너뛰지만, 타임라인을 맞추기 위해 '빈 로그'는 출력
    if rms < MIN_RMS:
        # 터미널 창에 시각적 구분을 위해 회색 원(⚪)으로 정적 상태임을 출력
        print(f"⚪ [정적/무음] B점수: 0.000 | R점수: 0.000", flush=True)

        await ws.send_json({
            "type": "silence", 
            "status": "NORMAL",
            "max_break": 0.0,
            "max_release": 0.0,
            "rms": rms
        })
        return

    # 엔진 돌리기
    max_b, max_r, status, n_frames = await asyncio.to_thread(detector.predict, pcm)

    # 서버 터미널 이쁘게 출력
    if status == "BREAK":
        print(f"🚨 [BREAK 경보] B점수: {max_b:.3f} | R점수: {max_r:.3f}", flush=True)
    elif status == "RELEASE":
        print(f"⚠️ [RELEASE 감지] B점수: {max_b:.3f} | R점수: {max_r:.3f}", flush=True)
    else:
        print(f"🟢 [정상 소음] B점수: {max_b:.3f} | R점수: {max_r:.3f}", flush=True)

    # ESP32로 결과 (JSON) 돌려주기
    await ws.send_json({
        "type": "detection",
        "status": status,
        "max_break": max_b,
        "max_release": max_r,
        "rms": rms,
        "frames": n_frames
    })

if __name__ == "__main__":
    import uvicorn
    from fastapi import FastAPI

    # FastAPI 앱을 만들고 우리가 짠 라우터(웹소켓)를 붙여줍니다.
    app = FastAPI()
    app.include_router(router)

    # 1122번 방(포트) 문을 열고 외부(0.0.0.0)의 접속을 기다립니다.
    print("🚀 [서버 시작] 1122번 포트에서 ESP32의 전화를 기다립니다...")
    uvicorn.run(app, host="0.0.0.0", port=1122)