"""CollisionMLP 학습 스크립트.

입력:
    server/safety/synth_data.npz   — synth.py 로 생성한 (X, y)

출력:
    models/collision_mlp.pt         — 학습된 state_dict + 정규화 통계
    server/safety/train_history.png — loss/metric 그래프

사용:
    python server/safety/train.py
    python server/safety/train.py --epochs 50 --batch 512 --lr 1e-3

특징:
  · 8:2 train/val 분할
  · 피처 스케일: mean/std 정규화 (저장하여 추론 시 동일 적용)
  · 클래스 불균형: pos_weight = neg/pos 자동 계산
  · Early stopping: val loss 기준 patience=5
  · 성능 지표: accuracy, precision, recall, F1, ROC-AUC
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import CollisionMLP, count_params  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "server/safety/synth_data.npz"
MODEL_OUT = PROJECT_ROOT / "models/collision_mlp.pt"
PLOT_OUT = PROJECT_ROOT / "server/safety/train_history.png"


# ── 데이터 로드 + 전처리 ──────────────────────────────────────────────
def load_data(data_path: Path):
    data = np.load(data_path)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.float32)
    return X, y


def compute_normalization(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)  # zero variance 보호
    return mean, std


# ── 평가 ──────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, device, criterion) -> dict:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_y, all_p = [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += loss.item() * yb.numel()
        total_n += yb.numel()
        probs = torch.sigmoid(logits).cpu().numpy()
        all_y.append(yb.cpu().numpy())
        all_p.append(probs)
    y_true = np.concatenate(all_y)
    y_prob = np.concatenate(all_p)
    y_pred = (y_prob >= 0.5).astype(np.int32)
    return {
        "loss": total_loss / total_n,
        "acc": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan"),
    }


def fmt_metrics(m: dict) -> str:
    return (
        f"loss={m['loss']:.4f} acc={m['acc']:.3f} "
        f"P={m['precision']:.3f} R={m['recall']:.3f} "
        f"F1={m['f1']:.3f} AUC={m['auc']:.3f}"
    )


# ── 학습 ──────────────────────────────────────────────────────────────
def train(args):
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"[train] device: {device}")

    X, y = load_data(Path(args.data))
    print(f"[train] dataset: X={X.shape}, pos={int(y.sum())}, neg={int((y==0).sum())}")

    # 분할
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=args.val_ratio, random_state=args.seed, stratify=y
    )

    # 정규화 (train 기준 계산 후 val 에도 동일 적용)
    mean, std = compute_normalization(X_tr)
    X_tr = (X_tr - mean) / std
    X_val = (X_val - mean) / std

    # DataLoader
    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    # 모델 / 손실 / 옵티마이저
    model = CollisionMLP(n_features=X.shape[1], dropout=args.dropout).to(device)
    print(f"[train] params: {count_params(model)}")

    pos_weight = (y_tr == 0).sum() / max(1, (y_tr == 1).sum())
    pos_weight = torch.tensor([pos_weight], dtype=torch.float32, device=device)
    print(f"[train] pos_weight: {pos_weight.item():.2f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    history = {"train_loss": [], "val_loss": [], "val_f1": [], "val_auc": []}
    best_val_loss = float("inf")
    best_state = None
    patience_left = args.patience

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_loss, tot_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item() * yb.numel()
            tot_n += yb.numel()
        train_loss = tot_loss / tot_n

        val_metrics = evaluate(model, val_loader, device, criterion)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_auc"].append(val_metrics["auc"])

        print(f"[epoch {epoch:3d}] train_loss={train_loss:.4f}  val {fmt_metrics(val_metrics)}")

        # early stopping + best 저장
        if val_metrics["loss"] < best_val_loss - 1e-4:
            best_val_loss = val_metrics["loss"]
            best_state = {
                "model_state": model.state_dict(),
                "n_features": X.shape[1],
                "mean": mean,
                "std": std,
                "val_metrics": val_metrics,
                "epoch": epoch,
            }
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[train] early stop at epoch {epoch}")
                break

    # 저장
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, MODEL_OUT)
    print(f"\n[train] ✓ 저장: {MODEL_OUT}")
    print(f"[train] best epoch={best_state['epoch']}  val {fmt_metrics(best_state['val_metrics'])}")

    # 학습 곡선 그래프
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(history["train_loss"], label="train")
        axes[0].plot(history["val_loss"], label="val")
        axes[0].set_title("BCE loss"); axes[0].legend(); axes[0].grid(alpha=0.3)
        axes[1].plot(history["val_f1"], label="F1")
        axes[1].plot(history["val_auc"], label="AUC")
        axes[1].set_title("val metrics"); axes[1].legend(); axes[1].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOT_OUT, dpi=110)
        print(f"[train] ✓ 그래프: {PLOT_OUT}")
    except Exception as e:
        print(f"[train] 그래프 skip: {e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default=str(DATA_PATH))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
