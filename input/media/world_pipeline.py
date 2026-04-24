"""엔드-투-엔드 파이프라인: 프레임 → YOLO → 발 픽셀 → 월드 좌표 → JSON.

사용자가 정의한 5단계 흐름을 한 스크립트로 엮은 것:
  1. 캘리브레이션 자동 체크 (없으면 RTSP에서 스냅샷 캡처 + calibrate 호출)
  2. ArUco id + 실측거리 + 스냅샷 → H 행렬 (기존 calibrate_homography.py 재사용)
  3. YOLO 탐지 → bbox 밑면 중점 (= 발 픽셀) 계산
  4. 발 픽셀을 H 행렬로 월드 좌표 변환
  5. cam1/cam2 관측을 하나의 JSON 페이로드로 직렬화

모드:
  # 단일 이미지 (테스트)
  python input/media/world_pipeline.py --cam cam1 --image calibration/test_cam1.jpg

  # 라이브 RTSP (실전)
  python input/media/world_pipeline.py --live
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# RTSP 전송을 TCP로 강제 (macOS + UDP 조합에서 cam 연결 실패/bus error 빈발).
# camera.py의 setdefault보다 먼저 설정해야 함.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp|fflags;nobuffer|analyzeduration;0|probesize;32"
)

import cv2
from dotenv import load_dotenv

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)
# project root — server.safety 등을 위해
sys.path.insert(0, os.path.abspath(os.path.join(_THIS_DIR, "..", "..")))

from ultralytics import YOLO  # noqa: E402

from calibrate_homography import run_calibration  # noqa: E402
from world_mapper import pixel_to_world  # noqa: E402
from server.safety.tracking_state import TrackingState  # noqa: E402

# 충돌 예측 모델 (없으면 alerts 비활성화)
try:
    from server.safety.collision_matrix import get_predictor  # noqa: E402
    _collision_predictor = get_predictor()
    print("[init] 충돌 예측 모델 로드 완료")
except Exception as e:
    _collision_predictor = None
    print(f"[init] 충돌 예측 모델 비활성화: {e}")

ALERT_THRESHOLD = 0.5


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")
CALIBRATION_DIR = PROJECT_ROOT / "calibration"


# ── 모델 로드 (모듈 로드 시 1회) ────────────────────────────────────────
pose_model = YOLO("yolo11n-pose.pt")

# 커스텀 모델 (현재: forklift + box_1 + box_2 탐지)
custom_model = None
custom_model_names: dict[int, str] = {}
_best_path = os.getenv("BEST_MODEL_PATH", "")
if _best_path and not os.path.isabs(_best_path):
    _best_path = str(PROJECT_ROOT / _best_path)
if _best_path and os.path.exists(_best_path):
    custom_model = YOLO(_best_path)
    custom_model_names = custom_model.names
    print(f"[init] 커스텀 모델 로드: {_best_path}")
    print(f"[init] 클래스: {custom_model_names}")
else:
    print("[init] 커스텀 모델 경로 없음 — person 감지만 수행")


# 프레임 간 위치 이력 → velocity 계산 (프로세스당 1개)
_tracking_state = TrackingState(stale_threshold_sec=1.0)


def _compute_velocity(cam_id: str, type_name: str, track_id, world_x: float, world_y: float, ts: float):
    """TrackingState 조회 후 velocity/speed dict (또는 None 채운 dict) 반환."""
    if track_id is None:
        return {"velocity": None, "speed": None}
    key = f"{cam_id}_{type_name}_{track_id}"
    vel = _tracking_state.update(key, world_x, world_y, ts)
    if vel is None:
        return {"velocity": None, "speed": None}
    vx, vy = vel
    return {
        "velocity": {"vx": round(vx, 3), "vy": round(vy, 3)},
        "speed": round((vx ** 2 + vy ** 2) ** 0.5, 3),
    }


# ── Step 3~4: YOLO + 발 픽셀 + 월드 변환 ────────────────────────────────
def extract_detections_with_world(frame, cam_id: str) -> list[dict]:
    """프레임 → YOLO → 발 픽셀 추출 → pixel_to_world → detection 리스트."""
    detections = []

    # (a) 사람 포즈 트래킹
    #  - 기본: YOLO-pose의 양 발목(15, 16) 중점을 "발 픽셀"로 사용
    #    → 카메라 각도에 무관하게 물리적 발 위치가 찍힘 (bbox는 각도따라 중심 이동함)
    #  - 발목 감지 실패 시 bbox 하단 중앙으로 폴백
    LEFT_ANKLE, RIGHT_ANKLE = 15, 16
    KPT_CONF_THRESHOLD = 0.3

    pose_results = pose_model.track(
        frame, conf=0.25, persist=True, verbose=False, classes=[0]
    )
    if pose_results[0].boxes is not None:
        boxes = pose_results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        ids_t = boxes.id
        ids_arr = (
            ids_t.cpu().numpy().astype(int).tolist()
            if ids_t is not None else [None] * len(xyxy)
        )

        kpts_xy = None
        kpts_conf = None
        if pose_results[0].keypoints is not None:
            kpts_xy = pose_results[0].keypoints.xy.cpu().numpy()       # (N, 17, 2)
            if pose_results[0].keypoints.conf is not None:
                kpts_conf = pose_results[0].keypoints.conf.cpu().numpy()  # (N, 17)

        now = time.time()
        for i, (box, tid) in enumerate(zip(xyxy, ids_arr)):
            x1, _y1, x2, y2 = [float(v) for v in box]

            # 발목 키포인트 선호 (양발 중점 → 한쪽 → bbox 하단 중앙 순)
            foot_x, foot_y = None, None
            if kpts_xy is not None and i < len(kpts_xy):
                la = kpts_xy[i, LEFT_ANKLE]
                ra = kpts_xy[i, RIGHT_ANKLE]
                la_ok = la[0] > 0 and la[1] > 0 and (
                    kpts_conf is None or kpts_conf[i, LEFT_ANKLE] >= KPT_CONF_THRESHOLD
                )
                ra_ok = ra[0] > 0 and ra[1] > 0 and (
                    kpts_conf is None or kpts_conf[i, RIGHT_ANKLE] >= KPT_CONF_THRESHOLD
                )
                if la_ok and ra_ok:
                    foot_x = (la[0] + ra[0]) / 2
                    foot_y = (la[1] + ra[1]) / 2
                elif la_ok:
                    foot_x, foot_y = float(la[0]), float(la[1])
                elif ra_ok:
                    foot_x, foot_y = float(ra[0]), float(ra[1])

            if foot_x is None:
                foot_x = (x1 + x2) / 2
                foot_y = y2

            wx, wy = pixel_to_world(foot_x, foot_y, cam_id)
            vel = _compute_velocity(cam_id, "worker", tid, wx, wy, now)
            detections.append({
                "type": "worker",
                "track_id": tid,
                "foot_px": [float(foot_x), float(foot_y)],
                "world": {"x": round(wx, 3), "y": round(wy, 3)},
                **vel,
            })

    # (b) 커스텀 모델 감지 (forklift, box_1, box_2 등)
    #     track() 로 ID 할당받아 프레임 간 velocity 추적 가능하게 함.
    if custom_model is not None:
        now = time.time()
        results = custom_model.track(frame, conf=0.5, persist=True, verbose=False)
        r0 = results[0]
        if r0.boxes is not None:
            ids_cm = r0.boxes.id
            ids_cm_arr = (
                ids_cm.cpu().numpy().astype(int).tolist()
                if ids_cm is not None else [None] * len(r0.boxes)
            )
            for box, tid in zip(r0.boxes, ids_cm_arr):
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                cls_id = int(box.cls[0])
                cls_name = custom_model_names.get(cls_id, f"cls_{cls_id}")
                foot_x = (x1 + x2) / 2
                foot_y = (y1 + y2) / 2
                wx, wy = pixel_to_world(foot_x, foot_y, cam_id)
                vel = _compute_velocity(cam_id, cls_name, tid, wx, wy, now)
                detections.append({
                    "type": cls_name,
                    "track_id": tid,
                    "foot_px": [float(foot_x), float(foot_y)],
                    "world": {"x": round(wx, 3), "y": round(wy, 3)},
                    **vel,
                })

    return detections


def draw_annotated(frame, detections: list[dict], at_risk: set | None = None):
    """발 점 + 타입/월드좌표 라벨. at_risk 에 속한 index 는 빨간 큰 링으로 하이라이트."""
    at_risk = at_risk or set()
    out = frame.copy()
    colors = {
        "worker": (0, 255, 255),   # 노랑 (BGR)
        "forklift": (0, 0, 255),   # 빨강
        "box_1": (0, 200, 0),      # 초록
        "box_2": (255, 0, 200),    # 자주
    }
    for idx, d in enumerate(detections):
        fx, fy = [int(v) for v in d["foot_px"]]
        c = colors.get(d["type"], (200, 200, 200))
        # 위험 객체: 펄싱 느낌의 빨간 링
        if idx in at_risk:
            cv2.circle(out, (fx, fy), 26, (0, 0, 255), 3)
            cv2.circle(out, (fx, fy), 32, (0, 0, 255), 1)
        cv2.circle(out, (fx, fy), 10, (0, 0, 255), -1)
        cv2.circle(out, (fx, fy), 14, (255, 255, 255), 2)
        wx, wy = d["world"]["x"], d["world"]["y"]
        risk_mark = " ⚠" if idx in at_risk else ""
        label = f'{d["type"]}{risk_mark} ({wx:.2f}, {wy:.2f})m'
        cv2.putText(out, label, (fx + 16, fy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(out, label, (fx + 16, fy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
    return out


# ── Step 1~2: 캘리브레이션 자동 확보 ────────────────────────────────────
def _capture_rtsp_snapshot(cam_id: str, rtsp_url: str, interactive: bool = True) -> Path:
    """RTSP에서 1프레임 캡처하여 calibration/test_{cam_id}.jpg 저장.

    스레드 기반 VideoStream 대신 cv2.VideoCapture를 직접 사용.
    macOS + FFmpeg에서 스레드 VideoStream 재생성 시 Bus error가 자주 나서
    원샷 캡처는 단순 경로로 처리.

    interactive=False 이면 Enter 대기 없이 즉시 캡처 (서버 자동 기동용).
    """
    import gc
    snap = CALIBRATION_DIR / f"test_{cam_id}.jpg"
    print(f"[{cam_id}] 캘리브레이션 스냅샷 없음")
    if interactive:
        input(f"  → {cam_id} 시야에 ArUco 마커 4개를 모두 배치하고 Enter: ")
    else:
        print(f"  → 3초 뒤 자동 캡처 (ArUco 마커 4개가 시야에 있어야 함)")
        time.sleep(3)

    # TCP 강제 (UDP는 macOS + FFmpeg에서 bus error 빈발)
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        "rtsp_transport;tcp|fflags;nobuffer|analyzeduration;0|probesize;32"
    )
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000)
    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    frame = None
    for _ in range(40):  # 최대 ~4초 워밍업
        ret, f = cap.read()
        if ret and f is not None:
            frame = f
            break
        time.sleep(0.1)
    cap.release()
    del cap
    gc.collect()
    time.sleep(0.5)  # FFmpeg 리소스 정리 시간

    if frame is None:
        raise RuntimeError(f"[{cam_id}] RTSP 프레임 캡처 실패: {rtsp_url}")

    CALIBRATION_DIR.mkdir(exist_ok=True)
    cv2.imwrite(str(snap), frame)
    print(f"  ✓ 캡처: {snap}")
    return snap


def ensure_calibration(cam_id: str, rtsp_url: str | None = None) -> None:
    """캘리브레이션 JSON이 없으면 스냅샷 확보 → calibrate_homography.py 실행."""
    H_path = CALIBRATION_DIR / f"{cam_id}_homography.json"
    if H_path.exists():
        print(f"[{cam_id}] ✓ 캘리브레이션 존재 ({H_path.name})")
        return

    snap = CALIBRATION_DIR / f"test_{cam_id}.jpg"
    if not snap.exists():
        if rtsp_url is None:
            raise FileNotFoundError(
                f"{snap} 없음. 다음 중 하나로 해결:\n"
                f"  · --live 모드로 RTSP에서 자동 캡처\n"
                f"  · calibration/ 에 직접 이미지 저장 후 재실행"
            )
        _capture_rtsp_snapshot(cam_id, rtsp_url)

    print(f"[{cam_id}] 캘리브레이션 실행...")
    run_calibration(cam_id, snap)


# ── 모드 1: 단일 이미지 테스트 ──────────────────────────────────────────
def run_image(cam_id: str, image_path: Path) -> dict:
    ensure_calibration(cam_id)
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"이미지 로드 실패: {image_path}")

    detections = extract_detections_with_world(frame, cam_id)
    payload = {
        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
        "source": image_path.name,
        cam_id: detections,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    # annotated 이미지 저장
    annotated = draw_annotated(frame, detections)
    out_path = CALIBRATION_DIR / f"{cam_id}_detected.jpg"
    cv2.imwrite(str(out_path), annotated)
    print(f"\n✓ annotated: {out_path}")
    return payload


# ── 모드 2: 라이브 RTSP ─────────────────────────────────────────────────
def run_live(show: bool = True, interactive: bool = True) -> None:
    from camera import VideoStream

    rtsp_1 = os.getenv("CAMERA_RTSP_URL_1")
    rtsp_2 = os.getenv("CAMERA_RTSP_URL_2")
    if not rtsp_1 or not rtsp_2:
        raise RuntimeError(".env의 CAMERA_RTSP_URL_1, CAMERA_RTSP_URL_2 필요")

    # Phase 1: 두 카메라 스냅샷을 연속으로 먼저 확보
    # (캠1 캘리브레이션 후 캠2 캡처 시 FFmpeg 상태 오염 → bus error 방지)
    snap1 = CALIBRATION_DIR / "test_cam1.jpg"
    snap2 = CALIBRATION_DIR / "test_cam2.jpg"
    h1 = CALIBRATION_DIR / "cam1_homography.json"
    h2 = CALIBRATION_DIR / "cam2_homography.json"

    if not h1.exists() and not snap1.exists():
        _capture_rtsp_snapshot("cam1", rtsp_1, interactive=interactive)
    if not h2.exists() and not snap2.exists():
        _capture_rtsp_snapshot("cam2", rtsp_2, interactive=interactive)

    # Phase 2: 이미지 파일만으로 캘리브레이션 (RTSP 미사용)
    if not h1.exists():
        print(f"[cam1] 캘리브레이션 실행...")
        run_calibration("cam1", snap1)
    else:
        print(f"[cam1] ✓ 캘리브레이션 존재 ({h1.name})")

    if not h2.exists():
        print(f"[cam2] 캘리브레이션 실행...")
        run_calibration("cam2", snap2)
    else:
        print(f"[cam2] ✓ 캘리브레이션 존재 ({h2.name})")

    # Phase 3: 라이브 스트림 시작
    print("\n[live] 카메라 스트림 시작 중...")
    cam1 = VideoStream(rtsp_1).start()
    cam2 = VideoStream(rtsp_2).start()

    # 첫 프레임 도착까지 최대 25초 재시도 (카메라 이전 세션 만료 대기)
    def wait_for_frame(cam, name: str, max_wait: float = 25.0) -> bool:
        start = time.time()
        while time.time() - start < max_wait:
            ret, frame = cam.read()
            if ret and frame is not None:
                print(f"  [{name}] ✓ 프레임 수신 ({int(time.time() - start)}s)")
                return True
            time.sleep(0.5)
        print(f"  [{name}] ✗ {int(max_wait)}s 내 프레임 없음")
        return False

    ok1 = wait_for_frame(cam1, "cam1")
    ok2 = wait_for_frame(cam2, "cam2")

    if not ok2:
        print(
            "\n  ⚠ cam2 프레임 수신 실패. 가능 원인:\n"
            "    1) 카메라에 이전 RTSP 세션이 60초 이상 남아있음 — 시간을 두고 재시도\n"
            "    2) 카메라 전원/네트워크 이상 — 물리 재부팅 권장\n"
            "    3) stream2 URL 오류 — ffplay로 직접 테스트 (아래 안내 참조)\n"
        )
    print("[live] 파이프라인 진입 (ESC 종료)...")

    try:
        while True:
            ret1, f1 = cam1.read()
            ret2, f2 = cam2.read()

            d1 = extract_detections_with_world(f1, "cam1") if ret1 and f1 is not None else []
            d2 = extract_detections_with_world(f2, "cam2") if ret2 and f2 is not None else []

            # ─── 오디오 퓨전: 임시 비활성화 ─────────────────────────────
            # 모델은 17피처로 학습돼 audio_anomaly 슬롯을 요구함.
            # 지금은 0.0 placeholder 주입 (모델이 "오디오 조용함"으로 해석).
            # 재활성화:
            #   from model.yamnet import YamnetDetector
            #   current_audio_anomaly = yamnet.get_latest_score()
            current_audio_anomaly = 0.0  # DISABLED
            # ────────────────────────────────────────────────────────────
            if _collision_predictor is not None:
                alerts_1 = _collision_predictor.predict_alerts(
                    d1, ALERT_THRESHOLD, audio_anomaly=current_audio_anomaly
                )
                alerts_2 = _collision_predictor.predict_alerts(
                    d2, ALERT_THRESHOLD, audio_anomaly=current_audio_anomaly
                )
            else:
                alerts_1, alerts_2 = [], []

            payload = {
                "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                "cam1": d1,
                "cam2": d2,
                "alerts_cam1": alerts_1,
                "alerts_cam2": alerts_2,
            }
            print(json.dumps(payload, ensure_ascii=False))

            if show:
                at_risk_1 = {a["i"] for a in alerts_1} | {a["j"] for a in alerts_1}
                at_risk_2 = {a["i"] for a in alerts_2} | {a["j"] for a in alerts_2}
                if ret1 and f1 is not None:
                    cv2.imshow(
                        "cam1",
                        cv2.resize(draw_annotated(f1, d1, at_risk=at_risk_1), (800, 600)),
                    )
                if ret2 and f2 is not None:
                    cv2.imshow(
                        "cam2",
                        cv2.resize(draw_annotated(f2, d2, at_risk=at_risk_2), (800, 600)),
                    )
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        cam1.stop()
        cam2.stop()
        cv2.destroyAllWindows()


# ── CLI ────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--cam", help="cam1 | cam2 (이미지 모드)")
    parser.add_argument("--image", help="처리할 이미지 경로 (이미지 모드)")
    parser.add_argument("--live", action="store_true", help="RTSP 라이브 모드")
    parser.add_argument("--no-show", action="store_true", help="라이브 창 숨김")
    parser.add_argument("--no-prompt", action="store_true",
                        help="Enter 대기 없이 자동 캡처 (서버 자동 기동용)")
    args = parser.parse_args()

    if args.live:
        run_live(show=not args.no_show, interactive=not args.no_prompt)
    elif args.cam and args.image:
        run_image(args.cam, Path(args.image))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
