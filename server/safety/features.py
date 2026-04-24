"""페어 피처 추출.

탐지된 객체 2개(A, B)의 {world, velocity, type} 정보 → 16차원 피처 벡터.
MLP 의 고정 입력 크기를 만든다.

피처 16개 (FEATURE_NAMES 참조):
  기하:       distance, bearing_a_to_b, rel_speed, closing_speed
  TTC:        tca_sec, min_dist_at_tca
  규모:       speed_a, speed_b
  방향 정렬:   heading_a_to_b_cos, heading_b_to_a_cos
  타입:       (worker|forklift|box) × {A, B} = 6개 one-hot

velocity 가 None 이면 (0, 0) 으로 간주 (첫 프레임 등).
"""

from __future__ import annotations

import math

import numpy as np


FEATURE_NAMES: list[str] = [
    "distance",
    "bearing_a_to_b",
    "rel_speed",
    "closing_speed",
    "tca_sec",
    "min_dist_at_tca",
    "speed_a",
    "speed_b",
    "heading_a_to_b_cos",
    "heading_b_to_a_cos",
    "is_worker_a",
    "is_forklift_a",
    "is_box_a",
    "is_worker_b",
    "is_forklift_b",
    "is_box_b",
    "audio_anomaly",        # 프레임 오디오 이상치 확률 [0, 1] — 전역 컨텍스트
]
N_FEATURES = len(FEATURE_NAMES)

TCA_CLIP_SEC = 10.0  # TTC 가 이보다 멀면 의미 없음 → 상한
EPS = 1e-6


def _xy(obj: dict) -> tuple[float, float]:
    w = obj["world"]
    return float(w["x"]), float(w["y"])


def _vel(obj: dict) -> tuple[float, float]:
    v = obj.get("velocity")
    if v is None:
        return 0.0, 0.0
    return float(v["vx"]), float(v["vy"])


def _type_flags(obj_type: str) -> tuple[float, float, float]:
    """(is_worker, is_forklift, is_box). box_1/box_2 는 box 로 통합."""
    return (
        1.0 if obj_type == "worker" else 0.0,
        1.0 if obj_type == "forklift" else 0.0,
        1.0 if obj_type.startswith("box") else 0.0,
    )


def compute_pair_features(a: dict, b: dict, audio_anomaly: float = 0.0) -> np.ndarray:
    """페어 (A, B) + 프레임 오디오 이상치 → shape (17,) float32 벡터.

    a, b 형식:
        {"type": str, "world": {"x": float, "y": float},
         "velocity": {"vx": float, "vy": float} | None}

    audio_anomaly: 0.0~1.0 — YAMNet 등 오디오 이상치 검출 모델 출력
                   프레임 전체에 대한 단일 값 (한 페어 전용이 아님).
    """
    ax, ay = _xy(a)
    bx, by = _xy(b)
    dx, dy = bx - ax, by - ay
    distance = math.hypot(dx, dy)
    bearing_ab = math.atan2(dy, dx) if distance > EPS else 0.0

    vax, vay = _vel(a)
    vbx, vby = _vel(b)
    # 상대 속도 (B 기준 A 에서 본): ΔV = V_b - V_a
    vrx, vry = vbx - vax, vby - vay
    rel_speed = math.hypot(vrx, vry)

    # closing_speed = -d|ΔP|/dt = -(ΔP · ΔV) / |ΔP|
    # 양수 = 접근 중, 음수 = 멀어지는 중
    closing_speed = -(dx * vrx + dy * vry) / distance if distance > EPS else 0.0

    # TTC (time to closest approach)
    # tca = -(ΔP · ΔV) / |ΔV|²
    rel_sq = vrx * vrx + vry * vry
    if rel_sq > EPS:
        tca = -(dx * vrx + dy * vry) / rel_sq
        tca = max(0.0, min(TCA_CLIP_SEC, tca))
        mdx = dx + vrx * tca
        mdy = dy + vry * tca
        min_dist_at_tca = math.hypot(mdx, mdy)
    else:
        tca = TCA_CLIP_SEC
        min_dist_at_tca = distance

    speed_a = math.hypot(vax, vay)
    speed_b = math.hypot(vbx, vby)

    # heading 정렬 (객체 이동 방향이 상대 쪽을 향하는 정도, cos)
    if speed_a > EPS:
        heading_a = math.atan2(vay, vax)
        heading_a_to_b_cos = math.cos(heading_a - bearing_ab)
    else:
        heading_a_to_b_cos = 0.0
    if speed_b > EPS:
        heading_b = math.atan2(vby, vbx)
        bearing_ba = bearing_ab + math.pi  # B→A bearing
        heading_b_to_a_cos = math.cos(heading_b - bearing_ba)
    else:
        heading_b_to_a_cos = 0.0

    is_w_a, is_f_a, is_b_a = _type_flags(a["type"])
    is_w_b, is_f_b, is_b_b = _type_flags(b["type"])

    return np.array(
        [
            distance,
            bearing_ab,
            rel_speed,
            closing_speed,
            tca,
            min_dist_at_tca,
            speed_a,
            speed_b,
            heading_a_to_b_cos,
            heading_b_to_a_cos,
            is_w_a, is_f_a, is_b_a,
            is_w_b, is_f_b, is_b_b,
            float(audio_anomaly),
        ],
        dtype=np.float32,
    )


def extract_all_pair_features(
    detections: list[dict],
    audio_anomaly: float = 0.0,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """한 프레임의 모든 페어 조합 피처 일괄 추출.

    audio_anomaly 는 프레임 전역값이므로 모든 페어에 동일하게 주입.

    Returns:
        (X, pairs):
            X: shape (n_pairs, 17) float32 — MLP 에 바로 투입 가능
            pairs: [(i, j), ...] — detections 리스트의 원본 인덱스 페어
    """
    n = len(detections)
    feats: list[np.ndarray] = []
    pairs: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            feats.append(compute_pair_features(detections[i], detections[j], audio_anomaly))
            pairs.append((i, j))
    if not feats:
        return np.empty((0, N_FEATURES), dtype=np.float32), []
    return np.stack(feats), pairs


# ── 수동 검증 ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    def obj(type_, x, y, vx=0.0, vy=0.0):
        return {
            "type": type_,
            "world": {"x": x, "y": y},
            "velocity": {"vx": vx, "vy": vy},
        }

    # 케이스 1: 정지 작업자 + 정지 지게차, 거리 2m
    a = obj("worker", 0, 0)
    b = obj("forklift", 2, 0)
    f = compute_pair_features(a, b)
    print(f"[정지] dist={f[0]:.2f} closing={f[3]:.2f} tca={f[4]:.2f} min_d={f[5]:.2f}")
    assert abs(f[0] - 2.0) < 1e-3

    # 케이스 2: 지게차가 동쪽으로 1 m/s 로 이동 중 (작업자 쪽으로 가까워짐)
    a = obj("worker", 5, 0)
    b = obj("forklift", 0, 0, vx=1.0, vy=0.0)
    f = compute_pair_features(a, b)
    # distance=5, closing=+1 (접근중), tca=5, min_dist=0
    print(f"[접근] dist={f[0]:.2f} closing={f[3]:.2f} tca={f[4]:.2f} min_d={f[5]:.2f}")
    assert abs(f[3] - 1.0) < 1e-3  # 접근 속도 +1
    assert abs(f[4] - 5.0) < 1e-3  # 5초 뒤 최근접
    assert abs(f[5] - 0.0) < 1e-3  # 같은 지점 도달

    # 케이스 3: 지게차가 서쪽으로 이동 (멀어짐)
    a = obj("worker", 5, 0)
    b = obj("forklift", 0, 0, vx=-1.0, vy=0.0)
    f = compute_pair_features(a, b)
    print(f"[멀어짐] closing={f[3]:.2f} tca={f[4]:.2f}")
    assert f[3] < 0  # closing speed 음수

    # 케이스 4: 지게차가 작업자 옆을 1m 차이로 스쳐지나감
    a = obj("worker", 0, 1)  # 1m 북쪽에 있음
    b = obj("forklift", -5, 0, vx=1.0, vy=0.0)  # 동쪽으로 이동
    f = compute_pair_features(a, b)
    print(f"[스침] tca={f[4]:.2f} min_d={f[5]:.2f}")
    # tca = 5초 뒤 min_dist = 1m (북쪽-남쪽 거리)
    assert abs(f[4] - 5.0) < 1e-3
    assert abs(f[5] - 1.0) < 1e-2

    # 케이스 5: 페어 추출기 — 3개 객체 → 3페어 (N*(N-1)/2)
    dets = [obj("worker", 0, 0), obj("forklift", 2, 0, vx=-1, vy=0), obj("box_1", 1, 1)]
    X, pairs = extract_all_pair_features(dets)
    print(f"\n[페어 추출기] shape={X.shape}, pairs={pairs}")
    assert X.shape == (3, N_FEATURES)
    assert pairs == [(0, 1), (0, 2), (1, 2)]

    print("\n✓ 모든 케이스 통과")
