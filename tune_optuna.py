#!/usr/bin/env python3
"""
Hyperparameter tuning for ECG MAE using Optuna.

This script launches train.py as a subprocess with sampled hyperparameters,
parses the best validation loss from stdout, and records the best trial.

Example runs:
  # 10 quick trials on 12-channel reference, 1024-sample windows
  python tune_optuna.py \
    --wecg_root /root/autodl-tmp/wECG_dataset_npy \
    --wecg_use_reference \
    --trials 10 --epochs 5 --device cuda \
    --window_size 1024 \
    --wecg_variants LA_V3,LA_V5,LA_A,LA_A_self

Outputs:
  - Prints best value and params to stdout
  - Writes tuning_best.json with a summary of best trial and context
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any, Tuple
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optuna tuner for ECG MAE (calls train.py)")
    # Dataset/config
    p.add_argument("--wecg_root", type=str, default="/root/autodl-tmp/wECG_dataset_npy/",
                   help="Directory containing wECG dataset_*_{variant}.npy files")
    p.add_argument("--wecg_use_reference", action="store_true",
                   help="Use 12-ch reference_12_lead (omit for 2-ch wECG)")
    p.add_argument("--wecg_variants", type=str, default="LA_V3,LA_V5,LA_A,LA_A_self",
                   help="Comma-separated variants to include")
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"],
                   help="Device passed to train.py")

    # Study settings
    p.add_argument("--trials", type=int, default=30,
                   help="Number of tuning trials")
    p.add_argument("--epochs", type=int, default=10,
                   help="Epochs per trial (keep small for tuning)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--window_size", type=int, default=1024,
                   help="Fix window size during tuning for comparability")
    p.add_argument("--study_name", type=str, default="ecg_mae_tuning")
    p.add_argument("--storage", type=str, default=None,
                   help="Optuna storage URL (e.g., sqlite:///ecg_mae.db). If None, in-memory.")
    p.add_argument("--seed", type=int, default=42)

    # Search space bounds
    p.add_argument("--min_mask", type=float, default=0.5)
    p.add_argument("--max_mask", type=float, default=0.9)
    p.add_argument("--optuna_sampler", type=str, default="tpe",
                   choices=["tpe", "random"], help="Optuna sampler kind")
    return p.parse_args()


def ensure_optuna_installed():
    try:
        import optuna  # noqa: F401
    except Exception:
        print("[ERROR] optuna is not installed. Install with: pip install optuna", file=sys.stderr)
        sys.exit(1)


def build_cmd(args: argparse.Namespace, hp: Dict[str, Any]) -> Tuple[str, ...]:
    """Build command tuple to run train.py with the sampled hyperparameters."""
    cmd = [
        sys.executable, str(Path(__file__).with_name("train.py")),
        "--device", args.device,
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--lr", str(hp["lr"]),
        "--window_size", str(args.window_size),
        "--step_size", str(hp["step_size"]),
        "--patch_size", str(hp["patch_size"]),
        "--mask_ratio", str(hp["mask_ratio"]),
        "--wecg_root", args.wecg_root,
        "--wecg_variants", args.wecg_variants,
    ]
    if args.wecg_use_reference:
        cmd.append("--wecg_use_reference")
    return tuple(cmd)


BEST_LOSS_RE = re.compile(r"^\[DONE\] Best wECG recon loss:\s*([0-9.]+)")
LAST_TEST_RE = re.compile(r"test_recon_loss\(wECG\)=([0-9.]+)")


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


def main():
    args = parse_args()
    ensure_optuna_installed()
    import optuna

    # Sampler
    if args.optuna_sampler == "tpe":
        sampler = optuna.samplers.TPESampler(seed=args.seed)
    else:
        sampler = optuna.samplers.RandomSampler(seed=args.seed)

    # Storage
    storage = args.storage if args.storage else None
    study = optuna.create_study(
        direction="minimize",
        study_name=args.study_name,
        storage=storage,
        load_if_exists=bool(storage),
        sampler=sampler,
    )

    def objective(trial: "optuna.trial.Trial") -> float:
        # Hyperparameter space
        patch_size = trial.suggest_categorical("patch_size", [16, 32, 64])
        mask_ratio = trial.suggest_float("mask_ratio", args.min_mask, args.max_mask)
        lr = trial.suggest_float("lr", 3e-5, 5e-4, log=True)
        step_frac = trial.suggest_categorical("step_frac", [0.25, 0.5, 0.75, 1.0])

        # Derived
        step_size = int(args.window_size * step_frac)
        step_size = max(1, step_size)

        hp = {
            "patch_size": patch_size,
            "mask_ratio": mask_ratio,
            "lr": lr,
            "step_size": step_size,
        }

        cmd = build_cmd(args, hp)
        try:
            best_loss = run_train_and_parse_loss(cmd)
        except Exception as e:
            # Report a large loss so the trial is effectively discarded
            trial.set_user_attr("error", str(e))
            return 1e9

        # No pruning since we call a subprocess; just report final
        trial.report(best_loss, step=0)
        return best_loss

    print(f"[INFO] Starting study '{args.study_name}' for {args.trials} trials...")
    last_loss = None
    pbar = tqdm(total=args.trials, desc="tuning", unit="trial")
    for _ in range(args.trials):
        study.optimize(objective, n_trials=1)
        last_loss = study.trials[-1].value
        pbar.set_postfix(last_loss=f"{last_loss:.4f}")
        pbar.update(1)
    pbar.close()

    print("[RESULT] Best value:", study.best_value)
    print("[RESULT] Best params:", study.best_trial.params)

    out = {
        "best_value": study.best_value,
        "best_params": study.best_trial.params,
        "wecg_root": args.wecg_root,
        "wecg_use_reference": args.wecg_use_reference,
        "wecg_variants": args.wecg_variants,
        "window_size": args.window_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "device": args.device,
    }
    with open("tuning_best.json", "w") as f:
        json.dump(out, f, indent=2)
    print("[INFO] Saved best trial to tuning_best.json")


if __name__ == "__main__":
    main()
