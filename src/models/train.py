"""
src/models/train.py

Full 5-Arm Multi-Seed Training & Evaluation Pipeline:
- Target: next-day log returns r_{t+1} = ln(P_{t+1} / P_t)
- Dynamic quarterly A_own_t aligned with 45-day SEC statutory lag
- 5 Ablation Arms:
    1. corr_only     : Head 0..3 = A_global
    2. own_only      : Head 0..3 = A_own_t
    3. temporal_only : Spatial attention bypassed (no cross-stock mixing)
    4. combined      : Head 0 = A_global, Head 1 = A_own_t, Heads 2-3 = unconstrained
    5. unconstrained : Spatial attention with no graph priors (adj_prior=None)
- Multi-seed RMSE / MAE evaluation (overall + VIX stress-regime slicing).
"""

import argparse
import copy
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.parse_13f_multi import align_priors_to_dates
from src.data.price_loader import SP500PricePipeline
from src.data.vix_loader import build_regime_masks
from src.models.dgt import DifferentialGraphTransformer

ARMS = ["corr_only", "own_only", "temporal_only", "combined", "unconstrained"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def forward_arm(
    model: DifferentialGraphTransformer,
    arm: str,
    x: torch.Tensor,
    a_global: torch.Tensor,
    a_own_batch: torch.Tensor,
) -> torch.Tensor:
    if arm == "corr_only":
        return model(x, adj_prior=a_global)
    if arm in ("own_only", "shuffled_own"):
        return model(x, adj_prior=a_own_batch)
    if arm == "temporal_only":
        return model(x, use_spatial=False)
    if arm == "combined":
        return model(x, adj_prior={0: a_global, 1: a_own_batch})
    if arm == "unconstrained":
        return model(x, adj_prior=None)
    raise ValueError(f"Unknown arm: {arm}")


def evaluate_predictions(
    model: DifferentialGraphTransformer,
    arm: str,
    loader: DataLoader,
    priors: torch.Tensor,
    a_global: torch.Tensor,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds_all, targets_all = [], []
    with torch.no_grad():
        for bx, by, bp_idx in loader:
            bx = bx.to(device)
            a_own_batch = priors[bp_idx].to(device)
            out = forward_arm(model, arm, bx, a_global, a_own_batch)
            preds_all.append(out.cpu().numpy())
            targets_all.append(by.numpy())
    return np.concatenate(preds_all, axis=0), np.concatenate(targets_all, axis=0)


def compute_metrics(preds: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    err = preds - targets
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
    }


def compute_rank_ic(preds: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """Computes daily cross-sectional Spearman Rank IC (mean and ICIR) without SciPy."""
    p_rank = pd.DataFrame(preds).rank(axis=1).values
    t_rank = pd.DataFrame(targets).rank(axis=1).values
    p_centered = p_rank - p_rank.mean(axis=1, keepdims=True)
    t_centered = t_rank - t_rank.mean(axis=1, keepdims=True)
    denom = np.sqrt((p_centered ** 2).sum(axis=1) * (t_centered ** 2).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        daily_ic = np.where(denom > 0, (p_centered * t_centered).sum(axis=1) / denom, np.nan)
    daily_ic = daily_ic[~np.isnan(daily_ic)]
    if len(daily_ic) == 0:
        return {"rank_ic_mean": float("nan"), "rank_ic_ir": float("nan")}
    mean_ic = float(np.mean(daily_ic))
    std_ic = float(np.std(daily_ic, ddof=1)) if len(daily_ic) > 1 else 0.0
    return {
        "rank_ic_mean": mean_ic,
        "rank_ic_ir": float(mean_ic / std_ic) if std_ic > 0 else 0.0,
    }


def diebold_mariano_test(
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    targets: np.ndarray,
) -> Dict[str, float]:
    """
    Two-sided Diebold-Mariano test on daily cross-sectional MSE differential
    d_t = MSE(a, t) - MSE(b, t). Negative dm_stat means model A has lower MSE than B.
    """
    mse_a = np.mean((preds_a - targets) ** 2, axis=1)
    mse_b = np.mean((preds_b - targets) ** 2, axis=1)
    d = mse_a - mse_b
    n = len(d)
    if n < 2:
        return {"dm_stat": 0.0, "p_value": 1.0}
    d_mean = float(np.mean(d))
    # Newey-West lag-1 HAC variance for daily forecast errors
    gamma0 = float(np.mean((d - d_mean) ** 2))
    gamma1 = float(np.mean((d[1:] - d_mean) * (d[:-1] - d_mean)))
    var_hac = max(gamma0 + 2.0 * 0.5 * gamma1, 1e-18) / n
    dm_stat = d_mean / math.sqrt(var_hac)
    p_value = float(math.erfc(abs(dm_stat) / math.sqrt(2.0)))
    return {"dm_stat": float(dm_stat), "p_value": p_value}


def run_experiment(
    seeds: List[int],
    epochs: int,
    batch_size: int,
    lr: float,
    stress_threshold: float,
    output_path: str,
    arms: List[str] = ARMS,
    max_train_batches: int = 0,
) -> None:
    device = get_device()
    print(f"Using device: {device}", flush=True)

    pipeline = SP500PricePipeline(
        csv_path="data/sp500.csv",
        window_size=64,
        batch_size=batch_size,
        target_mode="log_return",
    )
    base_loaders = pipeline.build_loaders(shuffle_train=False)
    a_global = pipeline.A_global.to(device)
    num_stocks = len(pipeline.tickers)

    # Align quarterly A_own matrices strictly to window_end_date (t) with 45-day statutory lag
    def wrap_loader(split_name: str, shuffle: bool) -> Tuple[DataLoader, torch.Tensor, np.ndarray]:
        ds = base_loaders[split_name].dataset
        priors, p_idx = align_priors_to_dates(ds.input_end_dates, num_stocks=num_stocks)
        wrapped = TensorDataset(ds.x, ds.y, torch.tensor(p_idx, dtype=torch.long))
        return DataLoader(wrapped, batch_size=batch_size, shuffle=shuffle), priors, ds.dates

    train_loader, train_priors, _ = wrap_loader("train", shuffle=True)
    val_loader, val_priors, _ = wrap_loader("val", shuffle=False)
    test_loader, test_priors, test_dates = wrap_loader("test", shuffle=False)

    def permute_priors(priors: torch.Tensor, seed: int) -> torch.Tensor:
        """Degree-preserving node-label permutation P A P^T for negative-control ablation."""
        rng = torch.Generator().manual_seed(seed + 1000)
        perm = torch.randperm(num_stocks, generator=rng)
        return priors[:, perm, :][:, :, perm]

    regime = build_regime_masks(test_dates, stress_threshold=stress_threshold)
    normal_mask = regime["normal"]
    stress_mask = regime["stress"]

    results: Dict[str, Dict] = {}

    # Compute deterministic Zero-Return Baseline (y_hat = 0)
    zero_targets = test_loader.dataset.tensors[1].numpy()
    zero_preds = np.zeros_like(zero_targets)
    results["zero_return"] = {
        "summary": {
            "overall_rmse_mean": compute_metrics(zero_preds, zero_targets)["rmse"],
            "overall_rmse_std": 0.0,
            "overall_mae_mean": compute_metrics(zero_preds, zero_targets)["mae"],
            "overall_mae_std": 0.0,
            "normal_rmse_mean": compute_metrics(zero_preds[normal_mask], zero_targets[normal_mask])["rmse"] if normal_mask.any() else float("nan"),
            "stress_rmse_mean": compute_metrics(zero_preds[stress_mask], zero_targets[stress_mask])["rmse"] if stress_mask.any() else float("nan"),
            "stress_mae_mean": compute_metrics(zero_preds[stress_mask], zero_targets[stress_mask])["mae"] if stress_mask.any() else float("nan"),
        }
    }

    preds_dir = os.path.join(os.path.dirname(output_path) or "results", "preds")
    os.makedirs(preds_dir, exist_ok=True)
    seed_preds_cache: Dict[str, Dict[int, np.ndarray]] = {}

    for arm in arms:
        seed_metrics = []
        seed_preds_cache[arm] = {}
        print(f"\n=== Training Arm: {arm} ===", flush=True)
        for seed in seeds:
            set_seed(seed)
            cur_train_priors = permute_priors(train_priors, seed) if arm == "shuffled_own" else train_priors
            cur_val_priors = permute_priors(val_priors, seed) if arm == "shuffled_own" else val_priors
            cur_test_priors = permute_priors(test_priors, seed) if arm == "shuffled_own" else test_priors
            model = DifferentialGraphTransformer(
                num_stocks=num_stocks,
                window_size=64,
                embed_dim=64,
                num_heads=4,
                dropout=0.1,
                lambda_init=0.8,
            ).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            criterion = nn.MSELoss()

            best_val_rmse = float("inf")
            best_state = None

            for epoch in range(1, epochs + 1):
                model.train()
                train_loss = 0.0
                n_batches = 0
                for b_idx, (bx, by, bp_idx) in enumerate(train_loader, 1):
                    bx, by = bx.to(device), by.to(device)
                    a_own_batch = cur_train_priors[bp_idx].to(device)
                    optimizer.zero_grad()
                    pred = forward_arm(model, arm, bx, a_global, a_own_batch)
                    loss = criterion(pred, by)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    train_loss += loss.item()
                    n_batches += 1
                    if max_train_batches > 0 and b_idx >= max_train_batches:
                        break

                val_preds, val_targets = evaluate_predictions(
                    model, arm, val_loader, cur_val_priors, a_global, device
                )
                val_rmse = compute_metrics(val_preds, val_targets)["rmse"]
                if val_rmse < best_val_rmse:
                    best_val_rmse = val_rmse
                    best_state = copy.deepcopy(model.state_dict())
                print(
                    f"  [seed={seed}] epoch {epoch}/{epochs} | "
                    f"train_mse={train_loss / max(n_batches, 1):.6f} | val_rmse={val_rmse:.6f}",
                    flush=True,
                )

            if best_state is not None:
                model.load_state_dict(best_state)

            test_preds, test_targets = evaluate_predictions(
                model, arm, test_loader, cur_test_priors, a_global, device
            )
            seed_preds_cache[arm][seed] = test_preds
            np.savez_compressed(
                os.path.join(preds_dir, f"{arm}_seed{seed}.npz"),
                preds=test_preds,
                targets=test_targets,
                dates=test_dates,
            )
            overall = compute_metrics(test_preds, test_targets)
            rank_ic = compute_rank_ic(test_preds, test_targets)
            dm_zero = diebold_mariano_test(test_preds, zero_preds, test_targets)
            dm_corr = (
                diebold_mariano_test(test_preds, seed_preds_cache["corr_only"][seed], test_targets)
                if "corr_only" in seed_preds_cache and seed in seed_preds_cache["corr_only"]
                else None
            )
            normal_m = compute_metrics(test_preds[normal_mask], test_targets[normal_mask]) if normal_mask.any() else {"rmse": float("nan"), "mae": float("nan")}
            stress_m = compute_metrics(test_preds[stress_mask], test_targets[stress_mask]) if stress_mask.any() else {"rmse": float("nan"), "mae": float("nan")}

            print(
                f"  [seed={seed}] val_rmse={best_val_rmse:.6f} | "
                f"test_rmse={overall['rmse']:.6f}, test_mae={overall['mae']:.6f} | "
                f"stress_rmse={stress_m['rmse']:.6f} | rank_ic={rank_ic['rank_ic_mean']:.4f}",
                flush=True,
            )
            seed_metrics.append(
                {
                    "seed": seed,
                    "val_rmse": best_val_rmse,
                    "overall": overall,
                    "normal": normal_m,
                    "stress": stress_m,
                    "rank_ic": rank_ic,
                    "dm_vs_zero": dm_zero,
                    "dm_vs_corr": dm_corr,
                }
            )

        def agg(split_key: str, metric: str) -> Tuple[float, float]:
            vals = [m[split_key][metric] for m in seed_metrics]
            return float(np.mean(vals)), float(np.std(vals))

        results[arm] = {
            "per_seed": seed_metrics,
            "summary": {
                "overall_rmse_mean": agg("overall", "rmse")[0],
                "overall_rmse_std": agg("overall", "rmse")[1],
                "overall_mae_mean": agg("overall", "mae")[0],
                "overall_mae_std": agg("overall", "mae")[1],
                "normal_rmse_mean": agg("normal", "rmse")[0],
                "stress_rmse_mean": agg("stress", "rmse")[0],
                "stress_mae_mean": agg("stress", "mae")[0],
                "rank_ic_mean": float(np.mean([m["rank_ic"]["rank_ic_mean"] for m in seed_metrics])),
                "rank_ic_ir_mean": float(np.mean([m["rank_ic"]["rank_ic_ir"] for m in seed_metrics])),
            },
        }
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print(f"\nSaved full 5-arm multi-seed results -> {output_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DGT across 5 ablation arms")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--stress-threshold", type=float, default=20.0)
    parser.add_argument("--arms", type=str, nargs="+", default=ARMS)
    parser.add_argument("--max-train-batches", type=int, default=0, help="Optional batch cap per epoch for smoke tests (0 = full).")
    parser.add_argument("--output", type=str, default="results/ablation_results.json")
    args = parser.parse_args()

    run_experiment(
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        stress_threshold=args.stress_threshold,
        output_path=args.output,
        arms=args.arms,
        max_train_batches=args.max_train_batches,
    )
