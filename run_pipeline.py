"""One-command pipeline to generate data, build DuckDB warehouse, and train ML models."""

from __future__ import annotations

import argparse

from src.data.generate_data import generate_netflix_dataset
from src.data.warehouse import build_warehouse
from src.ml.pipeline import run_ml_pipeline


def main(n_customers: int = 5000, seed: int = 42) -> None:
    print(f"[1/3] Generating synthetic Netflix dataset ({n_customers:,} subscribers)...")
    tables = generate_netflix_dataset(n_customers=n_customers, seed=seed)
    for name, df in tables.items():
        print(f"      - {name}: {len(df):,} rows")

    print("[2/3] Building DuckDB analytical warehouse & SQL marts...")
    db_path = build_warehouse()
    print(f"      - Warehouse ready at {db_path}")

    print("[3/3] Training Churn, Segmentation, and CLV models + scoring portfolio...")
    metrics = run_ml_pipeline()
    print(f"      - Winning Churn Model: {metrics['best_churn_model']}")
    for row in metrics["churn_leaderboard"]:
        print(
            f"        * {row['model']}: ROC-AUC={row['roc_auc']:.4f}, "
            f"PR-AUC={row['pr_auc']:.4f}, F1={row['f1_score']:.4f}"
        )
    print(f"      - Segmentation Silhouette Score: {metrics['segmentation']['silhouette_score']:.4f}")
    print(f"      - Portfolio Avg Expected LTV: ${metrics['clv']['avg_expected_ltv']:,.2f}")
    print("Pipeline complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Netflix Customer Intelligence data, warehouse, and ML models.")
    parser.add_argument("--n-customers", type=int, default=5000, help="Number of synthetic subscribers to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    main(n_customers=args.n_customers, seed=args.seed)
