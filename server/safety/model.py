"""페어 충돌 확률 예측용 MLP.

입력: 페어 피처 (n_features=16) — features.py 에서 생성
출력: 로짓 1개 (sigmoid 후 [0, 1] 확률)

구조: 16 → 64 → 32 → 1
  · BatchNorm + ReLU + Dropout(0.2) 로 과적합 억제
  · 파라미터 ~3,200 개 (매우 가벼움, CPU 추론도 즉시)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CollisionMLP(nn.Module):
    def __init__(self, n_features: int = 17, hidden: tuple[int, int] = (64, 32), dropout: float = 0.2):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(n_features, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(h2, 1),  # 로짓 반환 (BCEWithLogitsLoss 와 호환)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)   # (B,) 로짓

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """[0, 1] 확률. eval() 후 호출 권장."""
        return torch.sigmoid(self.forward(x))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = CollisionMLP()
    x = torch.randn(4, 17)
    print(f"params: {count_params(m)}")
    print(f"logits: {m(x)}")
    m.eval()
    print(f"proba : {m.predict_proba(x)}")
