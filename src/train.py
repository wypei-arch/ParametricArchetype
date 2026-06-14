from __future__ import annotations

import argparse
from pathlib import Path
import datetime

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from src.data_utils import load_prepared_data, select_archetypes_kmeans, split_indices, to_tensors
from src.model import DistanceMeasurementModel, NN


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Parametric Archetype Model on a user database.")
    parser.add_argument("--data", required=True, help="Path to the user's CSV database")
    parser.add_argument("--feature-columns", required=True, help="Comma-separated feature columns to use")
    parser.add_argument("--target-column", required=True, help="Target column name")
    parser.add_argument("--method", default="closest", choices=["all", "closest", "topk", "radius", "nn"], help="Archetype aggregation method")
    parser.add_argument("--archetype-count", type=int, default=5, help="Number of archetypes to select with k-means")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Fraction of rows held out for testing")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for splitting and archetype selection")
    parser.add_argument("--n-train", type=int, default=None, help="Number of training rows used after the split")
    parser.add_argument("--num-epochs", type=int, default=20000)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--radius", type=float, default=None)
    parser.add_argument("--encoding", default="latin1")
    return parser.parse_args()


def train_one_setting(x_b, y_b, x_a, y_a, x_b_test, y_b_test, method="closest", topk=None, radius=None, num_epochs=20000, learning_rate=0.001):
    d_in = x_b.shape[1]
    model = NN(d_in) if method == "nn" else DistanceMeasurementModel(d_in, method, topk=topk, radius=radius)
    mse = nn.MSELoss()
    l1 = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_mse, best_l1, best_pred, best_w_norm = None, float("inf"), None, None

    for epoch in range(num_epochs):
        model.train()
        y_b_pred = model(x_b, x_a, y_a)
        loss = mse(y_b_pred, y_b)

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

        if epoch % 5000 == 0:
            print(f"Epoch [{epoch}/{num_epochs}], Loss: {loss.item():.4f}, Test Loss: {loss_test.item():.4f}, Test L1: {loss_test_l1.item():.4f}")

    return {
        "best_pred": best_pred,
        "best_mse": best_mse,
        "best_l1": best_l1,
        "best_w_norm": best_w_norm,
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

    if args.n_train is not None:
        x_b_df = x_b_df.iloc[: args.n_train].copy()
        y_b_df = y_b_df.iloc[: args.n_train].copy()

    x_b = to_tensors(x_b_df)
    y_b = to_tensors(y_b_df)
    x_a = to_tensors(x_a_df)
    y_a = to_tensors(y_a_df)
    x_b_test = to_tensors(test_features)
    y_b_test = to_tensors(test_targets)

    result = train_one_setting(
        x_b,
        y_b,
        x_a,
        y_a,
        x_b_test,
        y_b_test,
        method=args.method,
        topk=args.topk,
        radius=args.radius,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
    )

    print("best_mse:", result["best_mse"])
    print("best_l1:", result["best_l1"])

    if result["best_w_norm"] is not None:
        weight_path = RESULTS_DIR / f"best_weight_{args.method}_{today}.csv"
        pd.DataFrame(result["best_w_norm"].cpu().numpy()).to_csv(weight_path, index=False)

    summary_path = RESULTS_DIR / f"run_summary_{args.method}_{today}.csv"
    pd.DataFrame(
        {
            "method": [args.method],
            "archetype_count": [args.archetype_count],
            "test_fraction": [args.test_fraction],
            "best_mse": [float(result["best_mse"].item()) if result["best_mse"] is not None else None],
            "best_l1": [float(result["best_l1"].item()) if result["best_l1"] is not None else None],
        }
    ).to_csv(summary_path, index=False)


if __name__ == "__main__":
    main()
