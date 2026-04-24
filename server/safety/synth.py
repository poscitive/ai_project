"""합성(가상) 학습 데이터 생성기.

각 샘플 = 한 프레임에 2개 객체 스냅샷 (관측 시점 t=0).
라벨 = 2초간 전방 시뮬레이션 시 두 객체 거리가 COLLISION_RADIUS 이하로
       떨어졌는가 (1/0).

관찰(피처)은 t=0 의 위치+속도만 사용, 시뮬레이션은 약간의 속도 노이즈를
넣어 "완벽 예측 불가능한 미래"를 흉내 냄.
→ 이 차이가 MLP 가 배우는 여지 (순수 TCA 공식보다 유연한 예측).

사용:
    python server/safety/synth.py --n 100000 --out server/safety/synth_data.npz
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import compute_pair_features  # noqa: E402


# ── 시뮬레이션 설정 ────────────────────────────────────────────────────
# 월드 좌표 = 그리드 단위 (1 unit = 20cm 물리). 기존 meter 기반 상수 × 5.
SCENE_HALF = 20.0         # [-20, +20] units (= ±4m) → 40×40 units
MAX_PAIR_DIST = 30.0      # 6m = 30 units
HORIZON_SEC = 2.0         # 시간 스케일 무관
COLLISION_RADIUS = 5.0    # 1m = 5 units
SIM_DT = 0.05             # 시간 스케일 무관
VEL_NOISE_STD = 0.5       # 0.1 m/s = 0.5 units/s

# 오디오 이상치(audio_anomaly) 분포 — 라벨과 상관은 있지만 완전하진 않게.
# danger 상황이어도 간혹 조용(silent danger), 안전 상황이어도 간혹 시끄러움(noisy normal).
# Beta(α, β) 평균 = α/(α+β).
#   danger:  Beta(3, 1.2) → 평균 ≈ 0.71, 고가 집중
#   safe:    Beta(1.2, 3) → 평균 ≈ 0.29, 저가 집중
# 10% 샘플은 "신호 전환"(silent danger / noisy normal) 로 노이즈 주입 → 모델이 절대 맹신 못하게.
AUDIO_FLIP_RATE = 0.10

# 타입별 속도 (최소, 최대) units/s — 1 unit = 20cm 기준 (meter 값 × 5).
#   worker  0~7.5 units/s = 0~1.5 m/s
#   forklift 0~15 units/s = 0~3.0 m/s
#   box    0~1.5 units/s = 0~0.3 m/s
SPEED_RANGES = {
    "worker": (0.0, 7.5),
    "forklift": (0.0, 15.0),
    "box_1": (0.0, 1.5),
    "box_2": (0.0, 1.5),
}
TYPE_NAMES = list(SPEED_RANGES.keys())


# ── 객체 생성 ──────────────────────────────────────────────────────────
def random_obj(type_name: str) -> dict:
    """임의의 위치/속도로 객체 생성."""
    x = random.uniform(-SCENE_HALF, SCENE_HALF)
    y = random.uniform(-SCENE_HALF, SCENE_HALF)
    smin, smax = SPEED_RANGES[type_name]
    speed = random.uniform(smin, smax)
    angle = random.uniform(-math.pi, math.pi)
    return {
        "type": type_name,
        "world": {"x": x, "y": y},
        "velocity": {"vx": speed * math.cos(angle), "vy": speed * math.sin(angle)},
    }


# ── 전방 시뮬레이션 ───────────────────────────────────────────────────
def simulate_min_distance(
    a: dict, b: dict,
    horizon: float = HORIZON_SEC,
    dt: float = SIM_DT,
    noise_std: float = VEL_NOISE_STD,
) -> float:
    """t=0 상태에서 `horizon` 초간 전진시켜 최소 거리 반환.

    매 스텝 속도에 N(0, noise_std²) 을 더해 현실성 부여.
    (완전 선형이면 라벨 = TCA 공식이라 모델이 동어반복만 배움)
    """
    ax, ay = a["world"]["x"], a["world"]["y"]
    bx, by = b["world"]["x"], b["world"]["y"]
    avx, avy = a["velocity"]["vx"], a["velocity"]["vy"]
    bvx, bvy = b["velocity"]["vx"], b["velocity"]["vy"]

    min_d = math.hypot(ax - bx, ay - by)  # t=0 포함
    t = 0.0
    while t < horizon:
        if noise_std > 0:
            avx += random.gauss(0, noise_std) * dt
            avy += random.gauss(0, noise_std) * dt
            bvx += random.gauss(0, noise_std) * dt
            bvy += random.gauss(0, noise_std) * dt
        ax += avx * dt
        ay += avy * dt
        bx += bvx * dt
        by += bvy * dt
        d = math.hypot(ax - bx, ay - by)
        if d < min_d:
            min_d = d
        t += dt
    return min_d


# ── 단일 샘플 ──────────────────────────────────────────────────────────
def _sample_audio_anomaly(label: int) -> float:
    """라벨과 상관있지만 완전하지 않은 audio_anomaly 값.

    · 기본: danger → Beta(3, 1.2), safe → Beta(1.2, 3)
    · AUDIO_FLIP_RATE 확률로 분포 뒤바꿈 (silent danger / noisy normal)
    """
    flip = random.random() < AUDIO_FLIP_RATE
    effective = (1 - label) if flip else label
    if effective == 1:
        return float(np.random.beta(3.0, 1.2))
    else:
        return float(np.random.beta(1.2, 3.0))


def generate_sample(rng_types=None):
    """한 샘플 (X, y, (type_a, type_b)) 생성.

    흐름:
      1. 랜덤 궤적 생성
      2. 시뮬레이션 → 라벨 결정 (충돌/안전)
      3. 라벨에 상관된 audio_anomaly 샘플링
      4. 피처 추출 시 audio 주입
    """
    type_a = random.choice(rng_types or TYPE_NAMES)
    type_b = random.choice(rng_types or TYPE_NAMES)

    a = random_obj(type_a)
    for _ in range(10):  # 최대 10번 리샘플
        b = random_obj(type_b)
        dx = a["world"]["x"] - b["world"]["x"]
        dy = a["world"]["y"] - b["world"]["y"]
        if math.hypot(dx, dy) <= MAX_PAIR_DIST:
            break

    # 라벨 먼저 (시뮬레이션)
    min_d = simulate_min_distance(a, b)
    y = 1 if min_d < COLLISION_RADIUS else 0

    # 오디오 신호 (라벨 기반)
    audio = _sample_audio_anomaly(y)

    X = compute_pair_features(a, b, audio_anomaly=audio)
    return X, y, (type_a, type_b)


# ── 데이터셋 ───────────────────────────────────────────────────────────
def generate_dataset(n_samples: int, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

    from features import N_FEATURES
    X_arr = np.empty((n_samples, N_FEATURES), dtype=np.float32)
    y_arr = np.empty(n_samples, dtype=np.int64)
    metas: list[tuple[str, str]] = []

    report_every = max(1, n_samples // 10)
    for i in range(n_samples):
        X, y, meta = generate_sample()
        X_arr[i] = X
        y_arr[i] = y
        metas.append(meta)
        if (i + 1) % report_every == 0:
            pos = int((y_arr[:i + 1] == 1).sum())
            print(f"  {i + 1:>6}/{n_samples}  pos={pos}  neg={i + 1 - pos}")

    return X_arr, y_arr, metas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100_000, help="생성할 샘플 수")
    parser.add_argument(
        "--out", type=str,
        default="server/safety/synth_data.npz",
        help="저장 경로",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"[synth] 생성 시작 — n={args.n}, horizon={HORIZON_SEC}s, "
          f"collision_radius={COLLISION_RADIUS}m")
    X, y, metas = generate_dataset(args.n, args.seed)

    pos = int((y == 1).sum())
    neg = args.n - pos
    print(f"\n[synth] 완료:")
    print(f"  X.shape={X.shape}, y.shape={y.shape}")
    print(f"  pos(충돌)={pos} ({100*pos/args.n:.1f}%)")
    print(f"  neg(안전)={neg} ({100*neg/args.n:.1f}%)")

    # 페어 타입 분포 리포트
    from collections import Counter
    pair_types = Counter(tuple(sorted(m)) for m in metas)
    print("\n[synth] 페어 타입 분포 (상위 10):")
    for (ta, tb), cnt in pair_types.most_common(10):
        print(f"  {ta:10s} × {tb:10s}: {cnt}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, X=X, y=y)
    print(f"\n✓ 저장: {out_path}  ({out_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
