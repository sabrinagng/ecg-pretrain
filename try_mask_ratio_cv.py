# try_mask_ratio_cv.py
"""
Run k=5 cross-validation across different mask ratios (0.1 .. 0.9) on wECG_dataset_npy.
This script reuses the exact training logic as in train.py: same dataset construction,
same model builder, optimizer, and evaluation procedure. The only difference is we
change mask_ratio per run and perform k-fold splitting on the same dataset.

Saves results to results/<timestamp>_mask_ratio_cv.json.
"""
import argparse
import json
import os
from pathlib import Path
from time import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torch.optim as optim
from tqdm import tqdm
import re
import subprocess
import sys
from typing import Tuple

from model import build_model_for_dataset
from preprocessor import WECGWindowedDataset


def parse_args():
    p = argparse.ArgumentParser(description="Mask ratio k=5 cross-validation (reusing train.py logic)")
    # Keep only arguments that exist in train.py or are necessary for CV and results
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--window_size", type=int, default=1024)
    p.add_argument("--step_size", type=int, default=512)
    p.add_argument("--patch_size", type=int, default=64)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--wecg_root", type=str, default="/root/autodl-tmp/wECG_dataset_npy/")
    p.add_argument("--wecg_use_reference", action="store_true",
                   help="Use reference_12_lead (12-ch). Omit for wrist (2-ch)")
    p.add_argument("--wecg_variants", type=str, default="LA_V3,LA_V5,LA_A,LA_A_self")
    p.add_argument("--results_dir", type=str, default="results")
    # Mask ratios to try
    p.add_argument("--mask_ratios", type=str, default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
                   help="Comma-separated mask ratios to evaluate")
    # Optional: tuning epochs to keep HT light-weight
    p.add_argument("--tune_epochs", type=int, default=5,
                   help="Epochs for quick hyperparameter tuning per mask ratio (uses train.py subprocess)")
    p.add_argument("--tune_trials", type=int, default=10,
                   help="Number of Optuna trials per mask ratio for tuning")
    p.add_argument("--optuna_sampler", type=str, default="tpe", choices=["tpe", "random"],
                   help="Optuna sampler type for tuning")
    p.add_argument("--tune_seed", type=int, default=42)
    return p.parse_args()


def build_datasets(args):
    # Same dataset construction as train.py
    include_variants = tuple([v.strip() for v in args.wecg_variants.split(",") if v.strip()])
    ds = WECGWindowedDataset(
        npy_dir=args.wecg_root,
        use_reference=args.wecg_use_reference,
        window_size=args.window_size,
        step_size=args.step_size,
        include_variants=include_variants,
    )
    indices = np.arange(len(ds))
    return ds, indices


def kfold_indices(indices, k=5, seed=42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(indices)
    folds = np.array_split(perm, k)
    splits = []
    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        splits.append((train_idx, test_idx))
    return splits


# ---- Minimal HT (hyperparameter tuning) helpers, inspired by tune_optuna.py ----
BEST_LOSS_RE = re.compile(r"^\[DONE\] Best wECG recon loss:\s*([0-9.]+)")
LAST_TEST_RE = re.compile(r"test_recon_loss\(wECG\)=([0-9.]+)")


def build_train_cmd(args, mask_ratio: float, lr: float) -> Tuple[str, ...]:
    """Build a command tuple to call train.py with provided args and overrides."""
    cmd = [
        sys.executable, str(Path(__file__).with_name("train.py")),
        "--device", args.device,
        "--epochs", str(args.tune_epochs),  # light-weight tune epochs
        "--batch_size", str(args.batch_size),
        "--lr", str(lr),
        "--window_size", str(args.window_size),
        "--step_size", str(args.step_size),
        "--patch_size", str(args.patch_size),
        "--mask_ratio", str(mask_ratio),
        "--wecg_root", args.wecg_root,
        "--wecg_variants", args.wecg_variants,
    ]
    if args.wecg_use_reference:
        cmd.append("--wecg_use_reference")
    return tuple(cmd)


def run_train_and_parse_loss(cmd: Tuple[str, ...]) -> float:
    """Run train.py and parse best loss from stdout; fallback to last eval loss."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stdout = proc.stdout
    stderr = proc.stderr
    if proc.returncode != 0:
        print("[train.py STDERR]", stderr, file=sys.stderr)
        print("[train.py STDOUT]", stdout, file=sys.stderr)
        raise RuntimeError(f"train.py failed with code {proc.returncode}")

    best = None
    for line in stdout.splitlines():
        m = BEST_LOSS_RE.search(line)
        if m:
            best = float(m.group(1))
            break
    if best is None:
        for line in reversed(stdout.splitlines()):
            m = LAST_TEST_RE.search(line)
            if m:
                best = float(m.group(1))
                break
    if best is None:
        print("[WARN] Could not parse best loss from stdout.\n" + stdout, file=sys.stderr)
        raise RuntimeError("Failed to parse best loss from train.py output")
    return best


def ensure_optuna_installed():
    try:
        import optuna  # noqa: F401
    except Exception:
        print("[ERROR] optuna is not installed. Install with: pip install optuna", file=sys.stderr)
        raise


def tune_lr_for_mask_ratio(args, mask_ratio: float) -> Tuple[float, float]:
    """
    Minimal Optuna-based tuning per mask ratio.
    Keeps the same training pipeline by calling train.py as a subprocess.
    Tunes only the learning rate (log-uniform) for simplicity and faithfulness to train.py.

    Returns (best_lr, best_loss).
    """
    ensure_optuna_installed()
    import optuna

    if args.optuna_sampler == "tpe":
        sampler = optuna.samplers.TPESampler(seed=args.tune_seed)
    else:
        sampler = optuna.samplers.RandomSampler(seed=args.tune_seed)

    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial: "optuna.trial.Trial") -> float:
        lr = trial.suggest_float("lr", 3e-5, 5e-4, log=True)
        cmd = build_train_cmd(args, mask_ratio=mask_ratio, lr=lr)
        try:
            loss = run_train_and_parse_loss(cmd)
        except Exception as e:
            trial.set_user_attr("error", str(e))
            return 1e9
        return loss

    for _ in range(args.tune_trials):
        study.optimize(objective, n_trials=1)

    best_lr = study.best_trial.params["lr"]
    best_loss = study.best_value
    print(f"[HT] mask_ratio={mask_ratio} -> best_lr={best_lr:.3e} (loss={best_loss:.6f})")
    return float(best_lr), float(best_loss)


def train_one(model, train_loader, optimizer, device, epochs):
    # Training loop mirrors train.py logic
    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        n_batches = 0
        pbar = tqdm(train_loader, desc=f"train [epoch {epoch}]", leave=False)
        for batch in pbar:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss, _, _ = model(batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")
    return running_loss / max(1, n_batches)


def eval_one(model, test_loader, device):
    # Evaluation mirrors train.py test loop
    model.eval()
    test_loss_sum = 0.0
    test_batches = 0
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            loss, _, _ = model(batch)
            test_loss_sum += loss.item()
            test_batches += 1
    return test_loss_sum / max(1, test_batches)


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.results_dir, exist_ok=True)

    ds, indices = build_datasets(args)
    print(f"[INFO] Dataset windows: {len(ds)} | reference={args.wecg_use_reference}")

    splits = kfold_indices(indices, k=5, seed=42)
    in_channels = 12 if args.wecg_use_reference else 2

    # Parse mask ratios from CLI and ensure float list
    mask_ratios = [float(x) for x in args.mask_ratios.split(",") if x.strip()]
    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "wecg_use_reference": args.wecg_use_reference,
        "window_size": args.window_size,
        "step_size": args.step_size,
        "patch_size": args.patch_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "folds": 5,
        "mask_ratios": [],
    }

    for mr in mask_ratios:
        print(f"\n[RUN] mask_ratio={mr}")
        # Optuna HT per mask ratio: tune LR using train.py for a few epochs
        tuned_lr, tuned_loss = tune_lr_for_mask_ratio(args, mr)
        fold_metrics = []
        for fold_i, (train_idx, test_idx) in enumerate(splits, start=1):
            train_loader = DataLoader(Subset(ds, train_idx.tolist()), batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
            test_loader = DataLoader(Subset(ds, test_idx.tolist()), batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

            # Model builder identical to train.py, only mask_ratio differs per run
            model = build_model_for_dataset(
                window_size=args.window_size,
                in_channels=in_channels,
                patch_size=args.patch_size,
                embed_dim=128,
                depth=6,
                num_heads=8,
                mlp_ratio=4.0,
                decoder_embed_dim=64,
                decoder_depth=4,
                decoder_num_heads=4,
                mask_ratio=mr,
            ).to(device)

            # Optimizer same as train.py
            optimizer = optim.AdamW(model.parameters(), lr=tuned_lr, weight_decay=1e-4)

            _ = train_one(model, train_loader, optimizer, device, epochs=args.epochs)
            test_loss = eval_one(model, test_loader, device)
            print(f"[fold {fold_i}] test_loss={test_loss:.6f}")
            fold_metrics.append(test_loss)

        avg_test = float(np.mean(fold_metrics))
        std_test = float(np.std(fold_metrics))
        print(f"[RESULT] mask_ratio={mr} | avg_test={avg_test:.6f} ± {std_test:.6f}")
        results["mask_ratios"].append({
            "mask_ratio": mr,
            "tuned_lr": tuned_lr,
            "tuned_loss": tuned_loss,
            "fold_test_losses": fold_metrics,
            "avg_test_loss": avg_test,
            "std_test_loss": std_test,
        })

    out_path = Path(args.results_dir) / f"{int(time())}_mask_ratio_cv.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[DONE] Saved results to {out_path}")


if __name__ == "__main__":
    main()
