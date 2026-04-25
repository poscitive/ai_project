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


# ── ArUco 검출 디버그 ─────────────────────────────────────────────────
# 흔한 미검출 원인:
#   1) 사전(dictionary) 불일치 — 인쇄한 마커가 DICT_5X5_50 가 아닌 경우
#   2) 마커가 너무 작음 / 너무 멀리 있음 (이미지에서 한 변 < 30px)
#   3) 조명 부족 / 강한 그림자 / 저각도 → 코너 블러
#   4) JPEG 압축으로 코너 흐려짐
#   5) 마커가 휘어짐/구겨짐
#
# 이 엔드포인트는 여러 사전을 차례대로 시도해서 "어떤 사전이 가장 많이 잡는지"
# 알려준다. 결과 이미지도 calibration/aruco_debug.jpg 로 저장.

from fastapi.responses import FileResponse
from pathlib import Path as _Path

PROJECT_ROOT = _Path(__file__).resolve().parent.parent
ARUCO_DEBUG_PATH = PROJECT_ROOT / "calibration" / "aruco_debug.jpg"

# 자주 쓰이는 사전 후보들
ARUCO_DICT_CANDIDATES = {
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    "DICT_7X7_50": cv2.aruco.DICT_7X7_50,
    "DICT_APRILTAG_36h11": cv2.aruco.DICT_APRILTAG_36h11,
}


def _detect_with_dict(image: np.ndarray, dict_id: int) -> list[dict]:
    """주어진 사전으로 마커 검출 → [{id, center, corners}] 리스트."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(image)
    out = []
    if ids is None:
        return out
    for c, mid in zip(corners, ids.flatten()):
        pts = c[0]  # (4, 2)
        center = pts.mean(axis=0)
        out.append({
            "id": int(mid),
            "center_px": [float(center[0]), float(center[1])],
            "corners_px": [[float(p[0]), float(p[1])] for p in pts],
        })
    return out


@router.post("/detect-aruco")
async def detect_aruco(file: UploadFile = File(...)):
    """업로드 이미지에서 모든 사전으로 ArUco 검출 시도.

    응답:
      - per_dict: 각 사전별 검출 결과 요약 (개수, ID 리스트)
      - best_dict: 가장 많이 잡힌 사전
      - detections: best_dict 의 상세 (id, center_px, corners_px)
      - debug_image: 어노테이션된 이미지 저장 경로
      - tips: 검출 실패 시 점검 사항
    """
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="빈 파일")

    nparr = np.frombuffer(raw, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="이미지 디코드 실패")

    h, w = image.shape[:2]

    per_dict = {}
    for name, did in ARUCO_DICT_CANDIDATES.items():
        dets = _detect_with_dict(image, did)
        per_dict[name] = {
            "count": len(dets),
            "ids": sorted([d["id"] for d in dets]),
        }

    # 가장 많이 잡힌 사전 선택
    best_name = max(per_dict, key=lambda n: per_dict[n]["count"])
    best_count = per_dict[best_name]["count"]
    best_dets = _detect_with_dict(image, ARUCO_DICT_CANDIDATES[best_name])

    # 어노테이션 이미지 저장
    annotated = image.copy()
    if best_count > 0:
        aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_CANDIDATES[best_name])
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners, ids, _ = detector.detectMarkers(annotated)
        cv2.aruco.drawDetectedMarkers(annotated, corners, ids)
        # ID 라벨 크게
        scale = annotated.shape[0] / 1000.0
        font_scale = max(1.5, 2.5 * scale)
        thickness = max(3, int(6 * scale))
        for c, mid in zip(corners, ids.flatten()):
            cx, cy = c[0].mean(axis=0).astype(int)
            text = f"ID {int(mid)}"
            cv2.putText(annotated, text, (cx - 60, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 4)
            cv2.putText(annotated, text, (cx - 60, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 255), thickness)

    ARUCO_DEBUG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ARUCO_DEBUG_PATH), annotated)

    tips = []
    if best_count == 0:
        tips = [
            "마커가 너무 작거나 멀리 있는지 확인 (한 변 30px 이상 권장)",
            "조명 충분한지 + 강한 그림자/반사 없는지 확인",
            "마커가 평평한지 (구겨짐/말림 없음)",
            "흑백 대비가 선명한지 (인쇄 품질)",
            "위 사전 후보 외 다른 사전(DICT_ARUCO_ORIGINAL 등)일 수 있음",
        ]
    elif best_count < 4:
        tips = [
            f"{best_count}개만 검출 — 호모그래피 최소 4개 필요",
            "가려진 마커 있는지 확인",
            "카메라 시야 범위 안에 모든 마커가 들어와있는지 확인",
        ]

    return {
        "image_size": {"w": int(w), "h": int(h)},
        "best_dict": best_name,
        "best_count": best_count,
        "per_dict": per_dict,
        "detections": best_dets,
        "debug_image_path": str(ARUCO_DEBUG_PATH),
        "tips": tips,
    }


@router.post("/detect-aruco/visual")
async def detect_aruco_visual(file: UploadFile = File(...)):
    """동일하지만 어노테이션된 이미지 자체를 응답으로 반환 (PNG)."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="빈 파일")
    nparr = np.frombuffer(raw, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="이미지 디코드 실패")

    # 모든 사전 시도하고 가장 많이 잡힌 것으로 그림
    best_name = None
    best_count = -1
    for name, did in ARUCO_DICT_CANDIDATES.items():
        dets = _detect_with_dict(image, did)
        if len(dets) > best_count:
            best_count = len(dets)
            best_name = name

    annotated = image.copy()
    if best_count > 0:
        aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_CANDIDATES[best_name])
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners, ids, _ = detector.detectMarkers(annotated)
        cv2.aruco.drawDetectedMarkers(annotated, corners, ids)
        scale = annotated.shape[0] / 1000.0
        font_scale = max(1.5, 2.5 * scale)
        thickness = max(3, int(6 * scale))
        for c, mid in zip(corners, ids.flatten()):
            cx, cy = c[0].mean(axis=0).astype(int)
            text = f"ID {int(mid)} ({best_name})"
            cv2.putText(annotated, text, (cx - 60, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 4)
            cv2.putText(annotated, text, (cx - 60, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 255), thickness)

    ARUCO_DEBUG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ARUCO_DEBUG_PATH), annotated)
    return FileResponse(str(ARUCO_DEBUG_PATH), media_type="image/jpeg")
