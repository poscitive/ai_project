"""학습된 CollisionMLP 로 프레임 JSON → N×N 충돌 확률 행렬 생성.

사용:
    from server.safety.collision_matrix import get_predictor

    preds = get_predictor()
    matrix = preds.predict_matrix(detections)     # shape (N, N)
    alerts = preds.predict_alerts(detections, threshold=0.5)

detections 형식 (world_pipeline 출력 cam1 or cam2 배열):
    [
      {"type": "worker", "track_id": 1,
       "world": {"x": 0.43, "y": 0.87},
       "velocity": {"vx": 0.2, "vy": 0.1}},  # None 도 허용
      ...
    ]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import N_FEATURES, extract_all_pair_features  # noqa: E402
from model import CollisionMLP  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models/collision_mlp.pt"


class CollisionPredictor:
    """학습 모델 + 정규화 통계 래퍼."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, device: str = "cpu"):
        if not model_path.exists():
            raise FileNotFoundError(
                f"모델 없음: {model_path}. "
                f"먼저 server/safety/train.py 로 학습하세요."
            )
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        self.device = torch.device(device)
        self.mean = np.asarray(ckpt["mean"], dtype=np.float32)
        self.std = np.asarray(ckpt["std"], dtype=np.float32)
        n_feat = ckpt.get("n_features", N_FEATURES)
        self.model = CollisionMLP(n_features=n_feat)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def _predict_probs(self, X: np.ndarray) -> np.ndarray:
        """피처 행렬 (n_pairs, 16) → 확률 배열 (n_pairs,)."""
        if X.size == 0:
            return np.empty(0, dtype=np.float32)
        X_norm = (X - self.mean) / self.std
        xt = torch.from_numpy(X_norm.astype(np.float32)).to(self.device)
        probs = self.model.predict_proba(xt).cpu().numpy()
        return probs.astype(np.float32)

    def predict_matrix(
        self,
        detections: list[dict],
        audio_anomaly: float = 0.0,
    ) -> np.ndarray:
        """N×N 대칭 충돌 확률 행렬. 자기 자신(대각선)은 0.

        worker↔worker 페어는 정책상 제외 (0 으로 마스킹).
        audio_anomaly: 프레임 전역 오디오 이상치 확률 (YAMNet 등의 출력).

        1개 이하 객체면 0 행렬 반환.
        """
        n = len(detections)
        matrix = np.zeros((n, n), dtype=np.float32)
        if n < 2:
            return matrix
        X, pairs = extract_all_pair_features(detections, audio_anomaly=audio_anomaly)
        probs = self._predict_probs(X)
        for (i, j), p in zip(pairs, probs):
            if detections[i]["type"] == "worker" and detections[j]["type"] == "worker":
                # worker-worker 는 분석 대상 아님 (같은 사람 묶기는 의미 없음)
                continue
            matrix[i, j] = p
            matrix[j, i] = p
        return matrix

    def predict_alerts(
        self,
        detections: list[dict],
        threshold: float = 0.5,
        audio_anomaly: float = 0.0,
    ) -> list[dict]:
        """threshold 이상의 페어만 내림차순 반환 (worker-worker 제외).

        각 항목: {"i", "j", "prob", "type_a", "type_b",
                  "track_id_a", "track_id_b"}
        """
        matrix = self.predict_matrix(detections, audio_anomaly=audio_anomaly)
        n = len(detections)
        alerts = []
        for i in range(n):
            for j in range(i + 1, n):
                p = float(matrix[i, j])
                if p >= threshold:
                    alerts.append({
                        "i": i,
                        "j": j,
                        "prob": round(p, 3),
                        "type_a": detections[i]["type"],
                        "type_b": detections[j]["type"],
                        "track_id_a": detections[i].get("track_id"),
                        "track_id_b": detections[j].get("track_id"),
                    })
        alerts.sort(key=lambda a: -a["prob"])
        return alerts

    def per_entity_max_risk(
        self,
        detections: list[dict],
        audio_anomaly: float = 0.0,
    ) -> list[dict]:
        """각 객체별 최대 위험도 + 상대 객체 반환.

        각 항목: {"index", "type", "track_id", "max_risk", "source_index"}
        """
        matrix = self.predict_matrix(detections, audio_anomaly=audio_anomaly)
        n = len(detections)
        out = []
        for i in range(n):
            if n < 2:
                out.append({
                    "index": i,
                    "type": detections[i]["type"],
                    "track_id": detections[i].get("track_id"),
                    "max_risk": 0.0,
                    "source_index": None,
                })
                continue
            row = matrix[i].copy()
            row[i] = -1  # 자기 자신 제외
            j = int(np.argmax(row))
            out.append({
                "index": i,
                "type": detections[i]["type"],
                "track_id": detections[i].get("track_id"),
                "max_risk": round(float(row[j]), 3),
                "source_index": j,
            })
        return out


# 프로세스당 싱글턴 (모델은 무겁지 않아도 재로딩은 비용)
_instance: Optional[CollisionPredictor] = None


def get_predictor(model_path: Path = DEFAULT_MODEL_PATH) -> CollisionPredictor:
    global _instance
    if _instance is None:
        _instance = CollisionPredictor(model_path)
    return _instance


# ── 수동 검증 ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = get_predictor()

    # 케이스 1: 작업자 + 지게차가 서로 접근 (충돌 임박)
    dets = [
        {"type": "worker", "track_id": 1,
         "world": {"x": 0.0, "y": 0.0},
         "velocity": {"vx": 0.3, "vy": 0.0}},
        {"type": "forklift", "track_id": 2,
         "world": {"x": 3.0, "y": 0.0},
         "velocity": {"vx": -1.5, "vy": 0.0}},
    ]
    print("\n[접근 — 오디오 조용 audio=0.1]")
    print(f"  matrix:\n{p.predict_matrix(dets, audio_anomaly=0.1)}")
    print(f"  alerts: {p.predict_alerts(dets, 0.3, audio_anomaly=0.1)}")
    print("\n[접근 — 오디오 이상 audio=0.9]")
    print(f"  matrix:\n{p.predict_matrix(dets, audio_anomaly=0.9)}")
    print(f"  alerts: {p.predict_alerts(dets, 0.3, audio_anomaly=0.9)}")

    # 케이스: worker-worker 가까이 (정책상 제외 확인)
    dets_ww = [
        {"type": "worker", "track_id": 1,
         "world": {"x": 0.0, "y": 0.0},
         "velocity": {"vx": 0.5, "vy": 0.0}},
        {"type": "worker", "track_id": 3,
         "world": {"x": 1.0, "y": 0.0},
         "velocity": {"vx": -0.5, "vy": 0.0}},
    ]
    print("\n[worker ↔ worker 접근 — 정책상 배제돼야 함]")
    print(f"  matrix:\n{p.predict_matrix(dets_ww, 0.5)}")
    print(f"  alerts: {p.predict_alerts(dets_ww, 0.3, audio_anomaly=0.5)}")

    # 케이스 2: 멀리 떨어져 정지
    dets = [
        {"type": "worker", "track_id": 1,
         "world": {"x": 0.0, "y": 0.0}, "velocity": None},
        {"type": "forklift", "track_id": 2,
         "world": {"x": 5.0, "y": 5.0}, "velocity": None},
    ]
    M = p.predict_matrix(dets)
    print("\n[멀리 + 정지]")
    print(f"  matrix:\n{M}")
    print(f"  alerts: {p.predict_alerts(dets, threshold=0.3)}")

    # 케이스 3: 3명 혼재 — 1명은 위험, 나머지는 안전
    dets = [
        {"type": "worker", "track_id": 1,
         "world": {"x": 0.0, "y": 0.0},
         "velocity": {"vx": 0.0, "vy": 0.0}},           # 정지
        {"type": "forklift", "track_id": 2,
         "world": {"x": 1.5, "y": 0.0},
         "velocity": {"vx": -1.0, "vy": 0.0}},          # 작업자 쪽 접근
        {"type": "box_1", "track_id": 3,
         "world": {"x": 4.0, "y": 3.0},
         "velocity": None},                              # 멀리 있는 박스
    ]
    print("\n[3명 혼재]")
    print(f"  matrix:\n{p.predict_matrix(dets).round(3)}")
    print(f"  alerts: {p.predict_alerts(dets, 0.3)}")
    print(f"  per-entity risk:")
    for r in p.per_entity_max_risk(dets):
        print(f"    {r}")
