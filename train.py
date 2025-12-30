# train.py
import argparse
import os
from pathlib import Path
from time import time

import torch
from torch.utils.data import DataLoader
import torch.optim as optim
from tqdm import tqdm  # NEW

from model import ECGMAE, MAEConfig, build_model_for_dataset
from preprocessor import PTBWindowedDataset, WECGWindowedDataset


def summarize_model(model: torch.nn.Module):
    """Print a summary of the network with per-layer parameter counts and shapes where available."""
    def human(n):
        return f"{n:,}"

    total_params = 0
    trainable_params = 0

    print("\n[MODEL SUMMARY]")
    print(model.__class__.__name__)
    print("=" * 60)

    for name, module in model.named_modules():
        # Skip the root module; it will be printed by its children
        if name == "":
            continue
        # Count parameters in this submodule
        params = sum(p.numel() for p in module.parameters(recurse=False))
        trainable = sum(p.numel() for p in module.parameters(recurse=False) if p.requires_grad)
        total_params += params
        trainable_params += trainable

        # Try to display key shapes for common layers
        shape_info = ""
        if isinstance(module, torch.nn.Conv1d):
            w = tuple(module.weight.shape)
            shape_info = f"weight={w}, stride={module.stride}, kernel_size={module.kernel_size}"
        elif isinstance(module, torch.nn.Linear):
            w = tuple(module.weight.shape)
            shape_info = f"weight={w}"
        elif isinstance(module, torch.nn.MultiheadAttention):
            shape_info = f"embed_dim={module.embed_dim}, num_heads={module.num_heads}, batch_first={module.batch_first}"
        elif isinstance(module, torch.nn.LayerNorm):
            shape_info = f"normalized_shape={module.normalized_shape}"
        elif isinstance(module, torch.nn.InstanceNorm1d):
            shape_info = f"num_features={module.num_features}, eps={module.eps}"

        print(f"{name:40s} | {module.__class__.__name__:25s} | params={human(params):>10s} | {shape_info}")

    # Totals
    total_all = sum(p.numel() for p in model.parameters())
    trainable_all = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("-" * 60)
    print(f"Total params (sum of children):   {human(total_params)}")
    print(f"Trainable params (children):      {human(trainable_params)}")
    print(f"Total params (model.parameters):  {human(total_all)}")
    print(f"Trainable params (model):         {human(trainable_all)}")
    print("=" * 60)


def parse_args():
    p = argparse.ArgumentParser(description="Train ECG MAE on wECG .npy datasets (optionally PTB).")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    # CosineAnnealingLR scheduler args
    p.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=["none", "cosine"],
        help="Learning rate scheduler: 'cosine' uses CosineAnnealingLR; 'none' disables scheduling.",
    )
    p.add_argument(
        "--scheduler_tmax",
        type=int,
        default=None,
        help="T_max for CosineAnnealingLR (in epochs). Defaults to --epochs if not set.",
    )
    p.add_argument(
        "--scheduler_eta_min",
        type=float,
        default=1e-6,
        help="Minimum learning rate (eta_min) for CosineAnnealingLR.",
    )
    p.add_argument("--window_size", type=int, default=4096)
    p.add_argument("--step_size", type=int, default=2048)
    p.add_argument("--patch_size", type=int, default=32,
                   help="Patch size (time samples per patch), must divide window_size.")
    p.add_argument("--use_15_leads", action="store_true",
                   help="(PTB only) If set, use all 15 PTB leads instead of first 12.")
    p.add_argument("--mask_ratio", type=float)
    p.add_argument("--out_dir", type=str, default="checkpoints")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--ptb_root",
        type=str,
        default="/root/autodl-tmp/physionet.org/files/ptbdb/1.0.0/",
        help="Root of PTB Diagnostic ECG database (patientXXX folders).",
    )
    p.add_argument(
        "--wecg_root",
        type=str,
        default="/root/autodl-tmp/wECG_dataset_npy/",
        help="Directory containing wECG dataset_*_{variant}.npy files.",
    )
    p.add_argument("--wecg_use_reference", action="store_true",
                   help="Use reference_12_lead (12-ch) instead of wECG (2-ch)")
    p.add_argument("--wecg_variants", type=str, default="LA_V3,LA_V5,LA_A,LA_A_self",
                   help="Comma-separated list of variants to include from wECG .npy (e.g., LA_V3,LA_V5)")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # --- basic consistency check for MAE patching ---
    if args.window_size % args.patch_size != 0:
        raise ValueError(
            f"window_size={args.window_size} must be divisible by "
            f"patch_size={args.patch_size}."
        )

    # --- datasets & loaders ---
    # Primary training dataset: wECG .npy
    include_variants = tuple([v.strip() for v in args.wecg_variants.split(",") if v.strip()])
    wecg_train = WECGWindowedDataset(
        npy_dir=args.wecg_root,
        use_reference=args.wecg_use_reference,
        window_size=args.window_size,
        step_size=args.step_size,
        include_variants=include_variants,
    )

    train_loader = DataLoader(
        wecg_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    # For simplicity, evaluate on the same distribution (or create a second dataset if desired)
    test_loader = DataLoader(
        wecg_train,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # --- model & optimizer ---
    in_channels = 12 if args.wecg_use_reference else 2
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
        mask_ratio=args.mask_ratio,
    ).to(device)
    print(model)
    summarize_model(model)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Optional scheduler
    if args.scheduler == "cosine":
        t_max = args.scheduler_tmax if args.scheduler_tmax is not None else args.epochs
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=t_max, eta_min=args.scheduler_eta_min
        )
        print(f"[INFO] Scheduler: CosineAnnealingLR(T_max={t_max}, eta_min={args.scheduler_eta_min})")
    else:
        scheduler = None

    os.makedirs(args.out_dir, exist_ok=True)
    best_test_loss = float("inf")

    # --- training loop ---
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time()
        running_loss = 0.0
        n_batches = 0

        # TRAINING PROGRESS BAR
        train_pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:03d} [train]",
            leave=False,
        )
        for batch in train_pbar:
            batch = batch.to(device)  # [B, C, L]
            optimizer.zero_grad()
            loss, _, _ = model(batch)
            loss.backward()
            optimizer.step()

            loss_val = loss.item()
            running_loss += loss_val
            n_batches += 1

            # update tqdm postfix
            train_pbar.set_postfix(loss=f"{loss_val:.4f}")

        train_loss = running_loss / max(1, n_batches)
        dt = time() - t0

        # --- evaluation on wECG reconstruction loss ---
        model.eval()
        test_loss_sum = 0.0
        test_batches = 0

        # EVAL PROGRESS BAR
        test_pbar = tqdm(
            test_loader,
            desc=f"Epoch {epoch:03d} [eval]",
            leave=False,
        )
        with torch.no_grad():
            for batch in test_pbar:
                batch = batch.to(device)
                loss, _, _ = model(batch)
                loss_val = loss.item()
                test_loss_sum += loss_val
                test_batches += 1
                test_pbar.set_postfix(loss=f"{loss_val:.4f}")

        test_loss = test_loss_sum / max(1, test_batches)

        # Step scheduler (end of epoch)
        if scheduler is not None:
            scheduler.step()

        # print epoch summary
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_loss:.6f}  "
            f"test_recon_loss(wECG)={test_loss:.6f}  "
            f"lr={current_lr:.6e}  "
            f"time={dt:.1f}s"
        )

        # Save best model (lowest test recon loss)
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            ckpt_path = Path(args.out_dir) / "ecg_mae_best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    **({"scheduler_state": scheduler.state_dict()} if scheduler is not None else {}),
                    "config": {
                        "in_channels": in_channels,
                        "window_size": args.window_size,
                        "patch_size": args.patch_size,
                        "mask_ratio": args.mask_ratio,
                        "max_patches": args.window_size // args.patch_size,
                        "scheduler": args.scheduler,
                        "scheduler_tmax": (args.scheduler_tmax if args.scheduler_tmax is not None else args.epochs),
                        "scheduler_eta_min": args.scheduler_eta_min,
                    },
                    "best_test_loss": best_test_loss,
                },
                ckpt_path,
            )
            print(f"[INFO] Saved new best checkpoint to {ckpt_path}")

    print(f"[DONE] Best wECG recon loss: {best_test_loss:.6f}")


if __name__ == "__main__":
    main()
