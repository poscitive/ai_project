"""사람 포즈 키포인트 → 바라보는 방향(N/S/E/W) 추론.

두 가지 방향 규약을 제공:

  infer_facing(kpts_conf)             — 카메라/이미지 기준 (단일 프레임만 있을 때)
  infer_facing_world(kpts_xy, kpts_conf, cam_id)
                                      — 월드 좌표 기준 (캘리브레이션 있는 실전용)

월드 기준 방향 규약 (map 관례):
  · +x 축(오른쪽, 짧은 변) = E
  · +y 축(위쪽, 긴 변)    = N
  · -x = W, -y = S
"""

import math
from typing import Literal, Optional

import numpy as np


# COCO 17-keypoint 인덱스
NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR = 0, 1, 2, 3, 4
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6

Direction = Literal["N", "S", "E", "W"]

SHOULDER_CONF_MIN = 0.3
FACE_CONF_FRONT = 0.3   # 이거 이상이면 얼굴 보이는 것 = 정면 기준
EAR_DIFF_PROFILE = 0.4


def infer_facing(kpts_conf: np.ndarray) -> Direction:
    """[이미지 기준] 얼굴/귀 visibility 로 바라보는 방향 추론 (N/S/E/W).

    캘리브레이션 없는 상황/단일 프레임 테스트용.
      1. 한쪽 귀만 또렷이 보임 → 옆모습 (E/W)
      2. 얼굴(코+양눈) 평균 conf 높음 → 정면 (S)
      3. 얼굴 거의 안 보임 → 후면 (N)
    """
    lear = float(kpts_conf[LEFT_EAR])
    rear = float(kpts_conf[RIGHT_EAR])
    ear_diff = lear - rear

    if abs(ear_diff) > EAR_DIFF_PROFILE:
        return "W" if ear_diff > 0 else "E"

    face_conf = float(
        (kpts_conf[NOSE] + kpts_conf[LEFT_EYE] + kpts_conf[RIGHT_EYE]) / 3.0
    )
    if face_conf >= 0.5:
        return "S"
    return "N"


def _heading_to_compass(heading_rad: float) -> Direction:
    """월드 heading(라디안, +x축 기준) → N/S/E/W 4분할.

    +x = E, +y = N 규약.
       rel ∈ [-π/4, π/4)       → E
       rel ∈ [π/4, 3π/4)       → N
       rel ∈ [3π/4, π] ∪ [-π, -3π/4) → W
       rel ∈ [-3π/4, -π/4)     → S
    """
    q = math.pi / 4
    if -q <= heading_rad < q:
        return "E"
    if q <= heading_rad < 3 * q:
        return "N"
    if heading_rad >= 3 * q or heading_rad < -3 * q:
        return "W"
    return "S"


def infer_facing_world(
    kpts_xy: np.ndarray,
    kpts_conf: np.ndarray,
    cam_id: str,
    pixel_to_world_fn,
) -> Optional[Direction]:
    """[월드 기준] 양 어깨를 월드 평면에 투영해 facing heading 을 구하고 N/S/E/W 반환.

    어깨 검출 실패, 캘리브레이션 부재 등 불가능한 상황은 None.

    Args:
        kpts_xy: (17, 2) 픽셀 좌표
        kpts_conf: (17,) 키포인트 신뢰도
        cam_id: 'cam1' | 'cam2'
        pixel_to_world_fn: (px, py, cam_id) → (world_x, world_y) 콜러블
                           (순환 import 방지 목적으로 주입)

    알고리즘:
      1. 양 어깨 conf ≥ SHOULDER_CONF_MIN 확인
      2. 어깨 픽셀 2개를 바닥 평면에 투영 (호모그래피) — 엘리베이션 오차는 있지만
         두 점의 "방향각"은 근사적으로 월드 어깨선 각도를 반영
      3. 어깨선 L→R 벡터를 90° CCW 회전 → facing 벡터 (정면 가정)
      4. 얼굴 keypoints conf 낮으면 등쪽 → facing 반전
      5. atan2(fy, fx) → _heading_to_compass
    """
    if float(kpts_conf[LEFT_SHOULDER]) < SHOULDER_CONF_MIN:
        return None
    if float(kpts_conf[RIGHT_SHOULDER]) < SHOULDER_CONF_MIN:
        return None

    ls_px = kpts_xy[LEFT_SHOULDER]
    rs_px = kpts_xy[RIGHT_SHOULDER]
    try:
        ls_wx, ls_wy = pixel_to_world_fn(float(ls_px[0]), float(ls_px[1]), cam_id)
        rs_wx, rs_wy = pixel_to_world_fn(float(rs_px[0]), float(rs_px[1]), cam_id)
    except Exception:
        return None

    # L→R 어깨 벡터
    sdx = rs_wx - ls_wx
    sdy = rs_wy - ls_wy
    if abs(sdx) < 1e-4 and abs(sdy) < 1e-4:
        return None  # 어깨 두 점이 거의 겹침 (노이즈)

    # 90° CCW: (x, y) → (-y, x)  => facing = (sx=-sdy, sy=sdx)
    fx = -sdy
    fy = sdx

    # 얼굴 보이면 정면 그대로, 안 보이면(등 쪽) 180° 반전
    face_conf = float(
        (kpts_conf[NOSE] + kpts_conf[LEFT_EYE] + kpts_conf[RIGHT_EYE]) / 3.0
    )
    if face_conf < FACE_CONF_FRONT:
        fx = -fx
        fy = -fy

    heading = math.atan2(fy, fx)
    return _heading_to_compass(heading)
