"""
Generate demo CSV: skewed annual income (loan / finance narrative), missing values, categorical fields.
Run: python scripts/generate_sample_csv.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample_loan_demo.csv"


def main():
    rng = np.random.default_rng(42)
    n = 220
    # Mostly moderate incomes; one extreme outlier story + long right tail
    base = rng.lognormal(mean=10.8, sigma=0.35, size=n)
    annual_income = np.round(base, 0)
    annual_income[0] = 10_000_000  # deliberate outlier (paper-style)
    flip = rng.random(n) < 0.12
    annual_income[flip] = np.nan

    df = pd.DataFrame(
        {
            "applicant_id": np.arange(1, n + 1),
            "annual_income": annual_income,
            "credit_score": np.clip(rng.normal(720, 45, n).round().astype(int), 300, 850),
            "employment_sector": rng.choice(
                ["Technology", "Healthcare", "Retail", "Public", "Manufacturing"], n, p=[0.28, 0.22, 0.2, 0.18, 0.12]
            ),
            "years_employed": rng.integers(0, 35, size=n),
            "loan_default": rng.choice([0, 1], n, p=[0.82, 0.18]),
        }
    )
    # Sparse missing on categorical for mode imputation demo
    miss_cat = rng.choice(n, size=8, replace=False)
    df.loc[miss_cat, "employment_sector"] = np.nan

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(df)} rows)")


if __name__ == "__main__":
    main()
