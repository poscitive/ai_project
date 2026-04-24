"""테스트용 API: 사진 업로드 → YOLO pose → 발 좌표 + 바라보는 방향(N/S/E/W).

절대 좌표 변환은 이 단계에선 제외하고, 사람별로:
  · 발 픽셀 좌표 (양발목 중점 or 폴백)
  · 바라보는 방향 (N | S | E | W) 만 반환.

방향 규약 (카메라/이미지 기준, 월드 아님):
  · S: 얼굴이 카메라를 향함 (정면) — 얼굴 키포인트 높음
  · N: 등이 카메라를 향함 (후면) — 얼굴 키포인트 낮음, 귀 대칭
  · E: 사람 왼쪽 옆모습이 카메라 쪽 (= 이미지 오른쪽으로 향함)
  · W: 사람 오른쪽 옆모습이 카메라 쪽 (= 이미지 왼쪽으로 향함)

엔드포인트:
  POST /test/detect-direction
     form-data: file=<image>
"""

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from ultralytics import YOLO

from input.media.pose_facing import infer_facing


router = APIRouter(prefix="/test", tags=["test"])

# COCO 17-keypoint 인덱스 (발목만 이 모듈에서 사용)
LEFT_ANKLE, RIGHT_ANKLE = 15, 16
KPT_CONF = 0.3


# 지연 로드 (프로세스당 1회)
_pose_model: YOLO | None = None


def _get_pose_model() -> YOLO:
    global _pose_model
    if _pose_model is None:
        _pose_model = YOLO("yolo11n-pose.pt")
    return _pose_model


def extract_foot_px(kpts_xy: np.ndarray, kpts_conf: np.ndarray) -> tuple[float, float] | None:
    """양발목 중점 반환. 한 쪽만 보이면 그 쪽, 둘 다 없으면 None."""
    la = kpts_xy[LEFT_ANKLE]
    ra = kpts_xy[RIGHT_ANKLE]
    la_ok = float(kpts_conf[LEFT_ANKLE]) >= KPT_CONF and la[0] > 0 and la[1] > 0
    ra_ok = float(kpts_conf[RIGHT_ANKLE]) >= KPT_CONF and ra[0] > 0 and ra[1] > 0
    if la_ok and ra_ok:
        return (float((la[0] + ra[0]) / 2), float((la[1] + ra[1]) / 2))
    if la_ok:
        return (float(la[0]), float(la[1]))
    if ra_ok:
        return (float(ra[0]), float(ra[1]))
    return None


# ── 엔드포인트 ─────────────────────────────────────────────────────────
@router.post("/detect-direction")
async def detect_direction(file: UploadFile = File(...)):
    """업로드된 이미지에서 사람별 발 픽셀 + 바라보는 방향 반환."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="빈 파일")

    nparr = np.frombuffer(raw, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="이미지 디코드 실패 (JPG/PNG 확인)")

    h, w = image.shape[:2]
    model = _get_pose_model()
    results = model(image, conf=0.25, verbose=False, classes=[0])

    detections = []
    r0 = results[0]
    if r0.keypoints is not None and r0.boxes is not None:
        kpts_xy_all = r0.keypoints.xy.cpu().numpy()          # (N, 17, 2)
        kpts_conf_all = (
            r0.keypoints.conf.cpu().numpy()                  # (N, 17)
            if r0.keypoints.conf is not None
            else np.ones_like(kpts_xy_all[..., 0])
        )
        boxes_xyxy = r0.boxes.xyxy.cpu().numpy()             # (N, 4)

        for i in range(len(kpts_xy_all)):
            kx = kpts_xy_all[i]
            kc = kpts_conf_all[i]
            x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]

            foot_px = extract_foot_px(kx, kc)
            if foot_px is None:
                foot_px = ((x1 + x2) / 2, y2)
                foot_source = "bbox_bottom"
            else:
                foot_source = "ankles"

            facing = infer_facing(kc)

            detections.append({
                "person_idx": i,
                "bbox_px": [x1, y1, x2, y2],
                "foot_px": list(foot_px),
                "foot_source": foot_source,
                "facing": facing,
            })

    return {
        "image_size": {"w": int(w), "h": int(h)},
        "num_persons": len(detections),
        "detections": detections,
    }
