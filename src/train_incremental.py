from __future__ import annotations

import argparse
from pathlib import Path
import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from src.data_utils import load_prepared_data, select_archetypes_kmeans, split_indices, to_tensors
from src.model import DistanceMeasurementModel, NN


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Parametric Archetype Model with incremental training data sizes.")
    parser.add_argument("--data", required=True, help="Path to the user's CSV database")
    parser.add_argument("--feature-columns", required=True, help="Comma-separated feature columns to use")
    parser.add_argument("--target-column", required=True, help="Target column name")
    parser.add_argument("--method", default="closest", choices=["all", "closest", "topk", "radius", "nn"], help="Archetype aggregation method")
    parser.add_argument("--archetype-count", type=int, default=5, help="Number of archetypes to select with k-means")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Fraction of rows held out for testing")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for splitting and archetype selection")
    parser.add_argument("--train-size-step", type=int, default=5, help="Step size for incremental training data (start from this size)")
    parser.add_argument("--max-train-size", type=int, default=None, help="Maximum training size (default: all available)")
    parser.add_argument("--num-epochs", type=int, default=20000)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--radius", type=float, default=None)
    parser.add_argument("--encoding", default="latin1")
    return parser.parse_args()


def train_one_size(
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    x_a: torch.Tensor,
    y_a: torch.Tensor,
    x_b_test: torch.Tensor,
    y_b_test: torch.Tensor,
    n_train: int,
    method: str = "closest",
    topk: int | None = None,
    radius: float | None = None,
    num_epochs: int = 20000,
    learning_rate: float = 0.001,
) -> dict:
    """Train for a specific training data size."""
    d_in = x_b.shape[1]
    model = NN(d_in) if method == "nn" else DistanceMeasurementModel(d_in, method, topk=topk, radius=radius)
    mse = nn.MSELoss()
    l1 = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    x_tr, y_tr = x_b[:n_train], y_b[:n_train]
    best_mse, best_l1, best_pred, best_w_norm = None, float("inf"), None, None
    losses, losses_test = [], []

    pbar = tqdm(range(num_epochs), total=num_epochs, desc=f"epochs (n_train={n_train})", leave=False)
    for epoch in pbar:
        model.train()
        y_b_pred = model(x_tr, x_a, y_a)
        loss = mse(y_b_pred, y_tr)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            y_b_pred_test = model(x_b_test, x_a, y_a)
            loss_test = mse(y_b_pred_test, y_b_test)
            loss_test_l1 = l1(y_b_pred_test, y_b_test)
            if loss_test_l1 < best_l1:
                best_l1 = loss_test_l1
                best_mse = loss_test
                best_pred = y_b_pred_test
                best_w_norm = model.w_norm

        if epoch % 1000 == 0:
            losses.append(loss.item())
            losses_test.append(loss_test.item())

        if epoch % 5000 == 0:
            pbar.set_postfix_str(f"Loss: {loss.item():.4f}, Test Loss: {loss_test.item():.4f}, Test L1: {loss_test_l1.item():.4f}")

    return {
        "n_train": n_train,
        "best_pred": best_pred,
        "best_mse": best_mse,
        "best_l1": best_l1,
        "best_w_norm": best_w_norm,
        "losses": losses,
        "losses_test": losses_test,
    }


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    today = datetime.date.today().strftime("%y%m%d")

    args = parse_args()

    prepared = load_prepared_data(
        data_path=args.data,
        feature_columns=args.feature_columns,
        target_column=args.target_column,
        encoding=args.encoding,
    )

    train_indices, test_indices = split_indices(len(prepared.raw), test_fraction=args.test_fraction, random_state=args.random_state)
    train_features = prepared.features.iloc[train_indices].copy()
    train_targets = prepared.target.iloc[train_indices].copy()
    test_features = prepared.features.iloc[test_indices].copy()
    test_targets = prepared.target.iloc[test_indices].copy()

    archetype_indices, x_a_df, y_a_df = select_archetypes_kmeans(
        train_features,
        train_targets,
        n_archetypes=args.archetype_count,
        random_state=args.random_state,
    )

    x_b_df = train_features.drop(index=train_features.index[archetype_indices]).copy()
    y_b_df = train_targets.drop(index=train_targets.index[archetype_indices]).copy()

    x_b = to_tensors(x_b_df)
    y_b = to_tensors(y_b_df)
    x_a = to_tensors(x_a_df)
    y_a = to_tensors(y_a_df)
    x_b_test = to_tensors(test_features)
    y_b_test = to_tensors(test_targets)

    max_train_size = args.max_train_size if args.max_train_size is not None else len(x_b)
    train_sizes = list(range(args.train_size_step, min(max_train_size, len(x_b)) + 1, args.train_size_step))
    if train_sizes[-1] != len(x_b):
        train_sizes.append(len(x_b))

    print(f"Training with incremental sizes: {train_sizes}")
    results = []

    for n_train in tqdm(train_sizes, desc="Training sizes"):
        result = train_one_size(
            x_b,
            y_b,
            x_a,
            y_a,
            x_b_test,
            y_b_test,
            n_train=n_train,
            method=args.method,
            topk=args.topk,
            radius=args.radius,
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
        )
        results.append(result)
        print(f"n_train={n_train}: best_mse={result['best_mse'].item():.4f}, best_l1={result['best_l1'].item():.4f}")

    summary_df = pd.DataFrame(
        {
            "n_train": [r["n_train"] for r in results],
            "best_mse": [float(r["best_mse"].item()) for r in results],
            "best_l1": [float(r["best_l1"].item()) for r in results],
        }
    )
    summary_path = RESULTS_DIR / f"incremental_summary_{args.method}_{today}.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
