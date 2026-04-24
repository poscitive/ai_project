"""작업자 기준 위협 방향 계산.

월드 좌표계의 (작업자 위치, 작업자 heading, 위협 위치) → 작업자 신체 기준
front/back/left/right 중 하나를 반환한다.

좌표계/각도 규약
  · 월드 좌표계: x축 = calibration/world_markers.json 의 x축
                 y축 = calibration/world_markers.json 의 y축
                 (작업자/위협 모두 이 좌표계의 (x, y) m 단위)
  · heading: 라디안. 작업자가 바라보는 방향의 월드 각도.
              math.atan2(vy, vx) 와 동일한 규약
              (x축 양의 방향 = 0, y축 양의 방향 = +π/2, 반시계가 양수)
  · left/right 정의: 수학적 관습(CCW=양수) 기준.
              x축 양의 방향을 보고 있을 때 → y축 양의 방향 = 왼쪽.
              실제 웨어러블의 좌우 매핑이 반대이면 결과를 swap 하면 됨.

방향 구간 (작업자 heading 기준 상대각 rel)
  ┌─────────────────────────────┐
  │   rel ∈ [-π/4, +π/4)    →  front │
  │   rel ∈ [+π/4, +3π/4)   →  left  │
  │   rel ∈ [+3π/4, +π] ∪        │
  │        [-π, -3π/4)     →  back  │
  │   rel ∈ [-3π/4, -π/4)  →  right │
  └─────────────────────────────┘
"""

from __future__ import annotations

import math
from typing import Literal, Optional

Direction = Literal["front", "back", "left", "right"]


def compute_direction(
    worker_pos: tuple[float, float],
    worker_heading_rad: float,
    threat_pos: tuple[float, float],
) -> Direction:
    """작업자 기준 위협의 방향(front/back/left/right) 반환.

    Args:
        worker_pos: 작업자 월드 좌표 (x, y) [m]
        worker_heading_rad: 작업자가 바라보는 방향 (월드 기준 라디안)
        threat_pos: 위협 월드 좌표 (x, y) [m]

    Returns:
        "front" | "back" | "left" | "right"
    """
    dx = threat_pos[0] - worker_pos[0]
    dy = threat_pos[1] - worker_pos[1]

    # 월드 기준 위협 bearing → 작업자 heading 기준 상대각
    bearing_world = math.atan2(dy, dx)
    rel = bearing_world - worker_heading_rad
    # [-π, π] 정규화
    rel = (rel + math.pi) % (2 * math.pi) - math.pi

    q = math.pi / 4
    if -q <= rel < q:
        return "front"
    if q <= rel < 3 * q:
        return "left"
    if rel >= 3 * q or rel < -3 * q:
        return "back"
    return "right"


def heading_from_velocity(
    vx: float,
    vy: float,
    min_speed: float = 0.2,
) -> Optional[float]:
    """속도 벡터에서 heading 추정.

    작업자가 충분히 움직일 때만 의미 있음 (너무 느리면 노이즈).

    Args:
        vx, vy: 월드 속도 [m/s]
        min_speed: 이 미만이면 None 반환 (정지 상태로 간주)

    Returns:
        heading 라디안 또는 None (정지/너무 느림)
    """
    speed = math.hypot(vx, vy)
    if speed < min_speed:
        return None
    return math.atan2(vy, vx)


# ── 빠른 수동 검증 ─────────────────────────────────────────────────────
if __name__ == "__main__":
    # 작업자가 (0, 0)에서 동쪽(+x)을 보고 있다고 가정 (heading = 0)
    W, H = (0.0, 0.0), 0.0

    cases = [
        ((1.0,  0.0), "front"),   # 바로 앞
        ((0.0,  1.0), "left"),    # 왼쪽(북쪽)
        ((-1.0, 0.0), "back"),    # 뒤쪽(서쪽)
        ((0.0, -1.0), "right"),   # 오른쪽(남쪽)
        ((1.0,  0.5), "front"),   # 전방 약간 왼쪽
        ((0.5,  1.0), "left"),    # 왼쪽에 가까운 전방
        ((-0.5, 1.0), "left"),    # 후방 왼쪽 근처 → 좌
        ((-1.0, -0.3), "back"),   # 후방
    ]
    for threat, expected in cases:
        got = compute_direction(W, H, threat)
        mark = "✓" if got == expected else "✗"
        print(f"  {mark} threat={threat}  expected={expected}  got={got}")

    # heading_from_velocity 스모크
    assert heading_from_velocity(0, 0) is None
    assert abs(heading_from_velocity(1, 0) - 0.0) < 1e-9
    assert abs(heading_from_velocity(0, 1) - math.pi / 2) < 1e-9
    print("\nheading_from_velocity OK")
