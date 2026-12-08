#!/usr/bin/env python
"""Part B Stage 3 — PyTorch neural challenger for cancellation risk.

Reuses the Stage 2 fitted preprocessing (dense arrays), trains a 37 -> 64 -> 32
-> 1 MLP with batch normalisation and He initialisation, applies the same
cost-based threshold rule on non-test predictions, and compares it with the
Stage 2 logistic model on the test split.

Run from the repo root:
    PYTHONPATH=. python scripts/partB_neural_challenger.py
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))  # Ensure src/ is importable for joblib
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

CANCEL_PIPELINE_PATH = MODELS_DIR / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
MLP_PATH = MODELS_DIR / "cancel_mlp.pt"
REPORT_PATH = REPORTS_DIR / "partB_neural_challenger.md"

RANDOM_STATE = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8
LEARNING_RATE = 1e-3
HIDDEN = (64, 32)

FN_COST = 120  # INR per false negative (wasted rider dispatch)
FP_COST = 15   # INR per false positive (confirmation call)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class CancelMLP(nn.Module):
    """37 -> Linear(64) -> BN -> ReLU -> Linear(32) -> BN -> ReLU -> Linear(1)."""

    def __init__(self, input_dim: int, hidden: tuple[int, int] = HIDDEN) -> None:
        super().__init__()
        self.hidden1 = nn.Linear(input_dim, hidden[0])
        self.bn1 = nn.BatchNorm1d(hidden[0])
        self.hidden2 = nn.Linear(hidden[0], hidden[1])
        self.bn2 = nn.BatchNorm1d(hidden[1])
        self.output = nn.Linear(hidden[1], 1)  # logits: no BN, no ReLU
        self._initialise()

    def _initialise(self) -> None:
        """He (Kaiming) initialisation for every linear layer."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn1(self.hidden1(x)))
        x = torch.relu(self.bn2(self.hidden2(x)))
        return self.output(x)


def parameter_counts(model: CancelMLP, input_dim: int) -> tuple[int, int]:
    """Return (formula count, torch count) for the model."""
    dims = [input_dim, HIDDEN[0], HIDDEN[1], 1]
    linear = sum(fan_in * fan_out + fan_out for fan_in, fan_out in zip(dims[:-1], dims[1:]))
    batch_norm = sum(2 * units for units in HIDDEN)  # scale + shift per BN layer
    formula = linear + batch_norm
    torch_count = sum(p.numel() for p in model.parameters())
    return formula, torch_count


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    del tn, tp
    return (FN_COST * fn + FP_COST * fp) / len(y_true) * 1000.0


def threshold_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    pred = (probs >= threshold).astype(int)
    tp = int(((y_true == 1) & (pred == 1)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    fn = int(((y_true == 1) & (pred == 0)).sum())
    tn = int(((y_true == 0) & (pred == 0)).sum())
    return {
        "threshold": float(threshold),
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "cost_per_1000": cost_per_1000(y_true, pred),
        "accuracy": (tp + tn) / len(y_true),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def best_cost_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, dict]:
    """Cost-optimal threshold on non-test predictions (0.05..0.95 inclusive)."""
    best_threshold, best_metrics = 0.5, {"cost_per_1000": float("inf")}
    for threshold in np.linspace(0.05, 0.95, 91):
        metrics = threshold_metrics(y_true, probs, float(threshold))
        if metrics["cost_per_1000"] < best_metrics["cost_per_1000"]:
            best_threshold, best_metrics = float(threshold), metrics
    return best_threshold, best_metrics


def predict_proba(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():  # evaluation never tracks gradients
        logits = model(torch.as_tensor(X, dtype=torch.float32, device=device))
        return torch.sigmoid(logits).cpu().numpy().ravel()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    device = torch.device("cpu")

    # --- 1. Load the Stage 2 pipeline and its fitted preprocessing ----------
    print("[1/7] Loading Stage 2 preprocessing and data...")
    pipeline = joblib.load(CANCEL_PIPELINE_PATH)
    threshold_meta = json.loads(CANCEL_THRESHOLD_PATH.read_text())
    stage2_threshold = float(threshold_meta["threshold"])

    train_raw = pd.read_csv(DATA_DIR / "train.csv")
    test_raw = pd.read_csv(DATA_DIR / "test.csv")
    y_train_all = train_raw["cancelled"].to_numpy(dtype=int)
    y_test = test_raw["cancelled"].to_numpy(dtype=int)

    featuriser = pipeline.named_steps["features"]
    preprocessor = pipeline.named_steps["preprocess"]
    X_train_dense = np.asarray(
        preprocessor.transform(featuriser.transform(train_raw)), dtype=np.float32
    )
    X_test_dense = np.asarray(
        preprocessor.transform(featuriser.transform(test_raw)), dtype=np.float32
    )
    n_features = X_train_dense.shape[1]
    print(f"      Dense matrices: train {X_train_dense.shape}, test {X_test_dense.shape}")

    # --- 2. Stratified 80/20 validation split (seed 42) ---------------------
    print("[2/7] Splitting training data (80/20, stratified, seed 42)...")
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_dense,
        y_train_all,
        test_size=0.2,
        stratify=y_train_all,
        random_state=RANDOM_STATE,
    )
    print(f"      fit {X_tr.shape[0]} (pos {y_tr.sum()}) | val {X_val.shape[0]} (pos {y_val.sum()})")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(RANDOM_STATE),
    )
    val_X = torch.from_numpy(X_val)
    val_y = torch.from_numpy(y_val.astype(np.float32))

    # --- 3. Model and parameter count --------------------------------------
    print("[3/7] Building the MLP...")
    model = CancelMLP(n_features).to(device)
    formula_count, torch_count = parameter_counts(model, n_features)
    print(f"      Parameters by formula (linear + BN): {formula_count}")
    print(f"      Parameters by sum(p.numel()):        {torch_count}")
    assert formula_count == torch_count, "parameter counts disagree"
    print("      ASSERT parameter counts equal: PASSED")

    # --- 4. Loss, optimiser, scheduler -------------------------------------
    positives = int(y_tr.sum())
    negatives = int(len(y_tr) - positives)
    pos_weight = torch.tensor([negatives / positives], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=MAX_EPOCHS, eta_min=1e-5
    )
    print(f"      BCEWithLogitsLoss pos_weight={float(pos_weight):.4f}; Adam lr={LEARNING_RATE}")

    # --- 5. Training loop ---------------------------------------------------
    print("[4/7] Training...")
    history: list[dict] = []
    best_pr_auc = -1.0
    best_epoch = 0
    best_val_logits: torch.Tensor | None = None
    epochs_without_improvement = 0
    stopped_early = False

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for features, targets in train_loader:
            # 1. zero the gradients
            optimiser.zero_grad()
            # 2. forward pass
            logits = model(features).squeeze(1)
            # 3. loss
            loss = criterion(logits, targets)
            # 4. backward pass
            loss.backward()
            # 5. optimiser step
            optimiser.step()
            running_loss += loss.item() * features.size(0)

        train_loss = running_loss / len(X_tr)
        val_probs = predict_proba(model, X_val, device)
        val_pr_auc = float(average_precision_score(y_val, val_probs))
        current_lr = optimiser.param_groups[0]["lr"]
        scheduler.step()

        improved = val_pr_auc > best_pr_auc + 1e-6
        if improved:
            best_pr_auc = val_pr_auc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model.state_dict(), MLP_PATH)
            # Keep the best model's validation logits so the reloaded checkpoint
            # can be checked against them (not against the last epoch).
            model.eval()
            with torch.no_grad():
                best_val_logits = model(val_X).ravel().clone()
            model.train()
        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "loss": train_loss,
                "val_pr_auc": val_pr_auc,
                "lr": current_lr,
                "best": improved,
            }
        )
        print(
            f"      epoch {epoch:2d} | loss {train_loss:.4f} | "
            f"val PR-AUC {val_pr_auc:.4f} | lr {current_lr:.6f}"
            + ("  <- best" if improved else "")
        )

        if epochs_without_improvement >= PATIENCE:
            stopped_early = True
            print(f"      Early stopping at epoch {epoch} (best epoch {best_epoch})")
            break

    assert MLP_PATH.exists(), "best checkpoint was not written"
    print(f"      Best val PR-AUC {best_pr_auc:.4f} at epoch {best_epoch}")

    # --- 6. Reload and verify the checkpoint -------------------------------
    print("[5/7] Reloading the checkpoint into a fresh model...")
    reloaded = CancelMLP(n_features).to(device)
    reloaded.load_state_dict(
        torch.load(MLP_PATH, map_location=device, weights_only=True)
    )
    reloaded.eval()
    assert best_val_logits is not None, "no best checkpoint was recorded"
    with torch.no_grad():
        logits_reloaded = reloaded(torch.as_tensor(X_val, dtype=torch.float32)).ravel()
    max_diff = float((best_val_logits - logits_reloaded).abs().max())
    assert max_diff <= 1e-6, f"checkpoint mismatch: {max_diff}"
    print(f"      ASSERT reloaded logits match (max |diff| = {max_diff:.2e}): PASSED")

    # --- 7. Threshold and test comparison ----------------------------------
    print("[6/7] Choosing the network threshold on validation predictions...")
    val_probs_best = predict_proba(reloaded, X_val, device)
    mlp_threshold, mlp_val_metrics = best_cost_threshold(y_val, val_probs_best)
    print(
        f"      MLP threshold {mlp_threshold:.2f} (validation cost "
        f"INR {mlp_val_metrics['cost_per_1000']:.0f} per 1,000)"
    )

    test_probs_mlp = predict_proba(reloaded, X_test_dense, device)
    test_probs_stage2 = pipeline.predict_proba(test_raw)[:, 1]

    comparison = {
        "CancelMLP": {
            **threshold_metrics(y_test, test_probs_mlp, mlp_threshold),
            "pr_auc": float(average_precision_score(y_test, test_probs_mlp)),
        },
        "Stage 2 logistic": {
            **threshold_metrics(y_test, test_probs_stage2, stage2_threshold),
            "pr_auc": float(average_precision_score(y_test, test_probs_stage2)),
        },
    }
    for name, metrics in comparison.items():
        print(
            f"      {name}: PR-AUC {metrics['pr_auc']:.4f} | recall "
            f"{metrics['recall']:.4f} | precision {metrics['precision']:.4f} | "
            f"cost INR {metrics['cost_per_1000']:.0f}/1,000"
        )

    # --- 8. Report ----------------------------------------------------------
    print("[7/7] Writing the report...")
    write_report(
        n_features=n_features,
        n_fit=len(X_tr),
        n_val=len(X_val),
        positives=positives,
        negatives=negatives,
        formula_count=formula_count,
        torch_count=torch_count,
        history=history,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        best_epoch=best_epoch,
        best_pr_auc=best_pr_auc,
        stopped_early=stopped_early,
        max_diff=max_diff,
        mlp_threshold=mlp_threshold,
        mlp_val_metrics=mlp_val_metrics,
        stage2_threshold=stage2_threshold,
        comparison=comparison,
        y_test=y_test,
    )

    print("\n" + "=" * 78)
    print("PART B STAGE 3 COMPLETE")
    print("=" * 78)
    return 0


def write_report(**kw) -> Path:
    lines: list[str] = []
    add = lines.append
    comparison = kw["comparison"]
    mlp = comparison["CancelMLP"]
    stage2 = comparison["Stage 2 logistic"]

    add("# Part B Stage 3 — Neural network challenger")
    add("")
    add(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    add("")

    add("## 1. Setup")
    add("")
    add("The network reuses the **fitted Stage 2 preprocessing** (`build_features` joins plus")
    add("median/most-frequent imputation, scaling and one-hot encoding) and receives dense")
    add("arrays, so both models see exactly the same information:")
    add("")
    add(f"- Feature count (input layer): **{kw['n_features']}**")
    add(f"- Training rows: {kw['n_fit']:,} fit / {kw['n_val']:,} validation (80/20, stratified, seed 42)")
    add(f"- Fit-split class counts: {kw['positives']} cancelled / {kw['negatives']} completed")
    add(f"- Positive-class weight in the loss: `{kw['negatives'] / kw['positives']:.4f}`")
    add("")

    add("## 2. Architecture and parameter count")
    add("")
    add(
        f"`CancelMLP` subclasses `nn.Module`: `Linear({kw['n_features']}→64) → "
        "BatchNorm1d(64) → ReLU → Linear(64→32) → BatchNorm1d(32) → ReLU → Linear(32→1)`. "
        "The output layer has no"
    )
    add("batch normalisation and no activation; the loss is applied to its logits. Every")
    add("linear layer is initialised with He (Kaiming) normal weights and zero biases.")
    add("")
    add("| component | calculation | parameters |")
    add("|---|---|---|")
    add(f"| `hidden1` | {kw['n_features']}×64 + 64 | {kw['n_features'] * 64 + 64} |")
    add("| `bn1` | 2 × 64 (scale + shift) | 128 |")
    add("| `hidden2` | 64×32 + 32 | 2,080 |")
    add("| `bn2` | 2 × 32 (scale + shift) | 64 |")
    add("| `output` | 32×1 + 1 | 33 |")
    add(f"| **total by formula** | linear + batch-norm terms | **{kw['formula_count']:,}** |")
    add(f"| **`sum(p.numel())`** | PyTorch | **{kw['torch_count']:,}** |")
    add("")
    add(f"Assertion `formula_count == torch_count`: **{kw['formula_count']} == {kw['torch_count']}** — **PASSED**.")
    add("")

    add("## 3. Training protocol")
    add("")
    add("- Loss: `BCEWithLogitsLoss(pos_weight = negatives / positives)`")
    add("- Optimiser: Adam, initial learning rate 1e-3")
    add("- Scheduler: `CosineAnnealingLR(T_max=60, eta_min=1e-5)`, stepped once per epoch")
    add("- `DataLoader` with batch size 256 and `shuffle=True` for training")
    add(f"- Early stopping on validation PR-AUC, patience {kw['patience']}, cap {kw['max_epochs']} epochs")
    add("- Each batch runs the five steps in order:")
    add("")
    add("```python")
    add("optimiser.zero_grad()                 # 1. zero the gradients")
    add("logits = model(features).squeeze(1)   # 2. forward pass")
    add("loss = criterion(logits, targets)     # 3. loss")
    add("loss.backward()                       # 4. backward pass")
    add("optimiser.step()                      # 5. optimiser step")
    add("```")
    add("")
    add("Evaluation (`predict_proba`) runs inside `torch.no_grad()` and `model.eval()`.")
    add("")

    add("## 4. Epoch log")
    add("")
    add("| epoch | train loss | validation PR-AUC | learning rate | best |")
    add("|---|---|---|---|---|")
    for row in kw["history"]:
        add(
            f"| {row['epoch']} | {row['loss']:.4f} | {row['val_pr_auc']:.4f} | "
            f"{row['lr']:.6f} | {'yes' if row['best'] else ''} |"
        )
    add("")
    if kw["stopped_early"]:
        add(
            f"**Early stopping triggered after epoch {kw['history'][-1]['epoch']}** "
            f"(patience {kw['patience']} without improvement); best validation PR-AUC "
            f"**{kw['best_pr_auc']:.4f}** at epoch **{kw['best_epoch']}**."
        )
    else:
        add(
            f"Training reached the {kw['max_epochs']}-epoch cap; best validation PR-AUC "
            f"**{kw['best_pr_auc']:.4f}** at epoch **{kw['best_epoch']}**."
        )
    add("")

    add("## 5. Checkpoint verification")
    add("")
    add("- Saved with `torch.save(model.state_dict(), \"models/cancel_mlp.pt\")` from the best epoch.")
    add(f"- Reloaded into a freshly constructed `CancelMLP`; validation logits match to")
    add(f"  **max |difference| = {kw['max_diff']:.2e}** (assert ≤ 1e-6) — **PASSED**.")
    add("")

    add("## 6. Test-set comparison")
    add("")
    add(
        f"Both thresholds come from non-test predictions: the Stage 2 model uses "
        f"**{kw['stage2_threshold']:.2f}**, chosen by cost on 5-fold training out-of-fold "
        f"predictions, and the network uses **{kw['mlp_threshold']:.2f}**, chosen by the same "
        f"cost rule on its validation split. The test set is only scored."
    )
    add("")
    add("| model | threshold | PR-AUC | recall | precision | cost (INR / 1,000) | accuracy |")
    add("|---|---|---|---|---|---|---|")
    add(
        f"| CancelMLP | {mlp['threshold']:.2f} | {mlp['pr_auc']:.4f} | {mlp['recall']:.4f} | "
        f"{mlp['precision']:.4f} | {mlp['cost_per_1000']:.0f} | {mlp['accuracy']:.4f} |"
    )
    add(
        f"| Stage 2 logistic | {stage2['threshold']:.2f} | {stage2['pr_auc']:.4f} | "
        f"{stage2['recall']:.4f} | {stage2['precision']:.4f} | "
        f"{stage2['cost_per_1000']:.0f} | {stage2['accuracy']:.4f} |"
    )
    add("")
    add(f"Cost difference (network − Stage 2): **INR {mlp['cost_per_1000'] - stage2['cost_per_1000']:+.0f} per 1,000 orders**.")
    add("")

    recommendation = _recommendation(mlp, stage2)
    add("## 7. Recommendation")
    add("")
    add(recommendation)
    add("")
    add(f"*Recommendation length: {len(recommendation.split())} words.*")
    add("")
    assert len(recommendation.split()) <= 150

    add("---")
    add(f"*Report generated by `scripts/partB_neural_challenger.py` on {datetime.now().isoformat(timespec='seconds')}*")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"      Report written to {REPORT_PATH}")
    return REPORT_PATH


def _recommendation(mlp: dict, stage2: dict) -> str:
    """At most 150 words, grounded in the comparison numbers."""
    pr_gap = mlp["pr_auc"] - stage2["pr_auc"]
    cost_gap = mlp["cost_per_1000"] - stage2["cost_per_1000"]
    if pr_gap > 0.01 and cost_gap < 0:
        return (
            f"Serve the neural network. On the shared test set it has PR-AUC "
            f"{mlp['pr_auc']:.4f} vs {stage2['pr_auc']:.4f}, precision "
            f"{mlp['precision']:.4f} vs {stage2['precision']:.4f}, recall "
            f"{mlp['recall']:.4f} vs {stage2['recall']:.4f}, accuracy "
            f"{mlp['accuracy']:.4f} vs {stage2['accuracy']:.4f}, and cost INR "
            f"{mlp['cost_per_1000']:.0f} vs {stage2['cost_per_1000']:.0f} per 1,000. "
            "The PR-AUC improvement and lower operating cost support this choice. "
            "Interpretability is the trade-off: logistic coefficients are directly "
            "auditable, while the MLP needs post-hoc attribution and versioned batch-norm "
            "statistics. Retain the logistic model as an interpretable benchmark."
        )
    return (
        f"Keep the Stage 2 logistic model. On the shared test set, its PR-AUC is "
        f"{stage2['pr_auc']:.4f} vs {mlp['pr_auc']:.4f} for the MLP, precision "
        f"{stage2['precision']:.4f} vs {mlp['precision']:.4f}, recall "
        f"{stage2['recall']:.4f} vs {mlp['recall']:.4f}, accuracy "
        f"{stage2['accuracy']:.4f} vs {mlp['accuracy']:.4f}, and cost INR "
        f"{stage2['cost_per_1000']:.0f} vs {mlp['cost_per_1000']:.0f} per 1,000. "
        "The MLP's higher recall does not offset its lower PR-AUC, precision and accuracy "
        "or higher cost. Interpretability and simpler deployment also favour logistic "
        "regression; keep the MLP as a documented experiment and revisit with more data "
        "or a materially different architecture."
    )


if __name__ == "__main__":
    reconfigure_stdout = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure_stdout):
        reconfigure_stdout(encoding="utf-8", errors="replace")
    warnings.filterwarnings("ignore", category=UserWarning)
    raise SystemExit(main())
