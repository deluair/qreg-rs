#!/usr/bin/env python3
"""Deterministic data generator for qreg-rs parity, scale, and real-data checks.

Generates (fixed seed = 42):
  1. benchmarks/data/parity.csv  (N = 2,000, p = 10, G = 50 clusters, binary group = union)
  2. benchmarks/data/scale.csv   (N = 50,000, p = 10, G = 50 clusters, binary group = union)
  3. benchmarks/data/real_cdc_places_acs.csv (optional, if $REAL_DATA_DIR/cdc_places_acs_real.csv
     exists; clean complete-case numeric slice of CDC PLACES / U.S. Census ACS 2017-2021 tracts)

CSV schema matches crates/qreg-cli auto-detection 100%:
  log_wage,intercept,education,experience,experience_sq,tenure,union,female,married,metro,fulltime,cluster,group
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
BETA_LOC = np.array(
    [
        1.35,    # intercept
        0.095,   # education
        0.032,   # experience
        -0.055,  # experience_sq (experience^2 / 100)
        0.014,   # tenure
        0.14,    # union
        -0.16,   # female
        0.08,    # married
        0.12,    # metro
        0.24,    # fulltime
    ],
    dtype=np.float64,
)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def generate_mincer_panel(
    n_obs: int,
    n_clusters: int = 50,
    seed: int = SEED,
    cluster_sd: float = 0.08,
    noise_sd: float = 0.28,
) -> pd.DataFrame:
    """Generate a deterministic CPS-style Mincer log-wage panel.

    Location-scale clustered DGP:
        log_wage = X @ BETA_LOC + sigma(X) * (eta_g + nu_ig)
    with education widening dispersion, union compressing dispersion, cluster shocks eta_g,
    and skewed heavy-tailed Student-t(6) + log-normal mixture innovations nu_ig.
    """
    if n_obs <= 10:
        raise ValueError(f"n_obs must be > 10, got {n_obs}")
    if n_clusters < 2:
        raise ValueError(f"n_clusters must be >= 2, got {n_clusters}")

    rng = np.random.default_rng(seed)

    cluster_eta = cluster_sd * rng.standard_normal(n_clusters)
    cluster_union_shift = 0.35 * rng.standard_normal(n_clusters)

    cluster = np.arange(n_obs, dtype=np.int64) % n_clusters

    education = np.clip(13.6 + 2.6 * rng.standard_normal(n_obs), 8.0, 20.0)
    experience = np.clip(
        18.0 + 11.0 * rng.standard_normal(n_obs) - 0.35 * (education - 13.6),
        0.0,
        45.0,
    )
    experience_sq = (experience * experience) / 100.0

    tenure_frac = rng.beta(1.8, 3.2, size=n_obs)
    tenure = np.clip(experience * tenure_frac, 0.0, experience)

    female = (rng.random(n_obs) < 0.47).astype(np.int64)
    married_logit = -0.3 + 0.045 * experience + 0.05 * (education - 12.0)
    married = (rng.random(n_obs) < sigmoid(married_logit)).astype(np.int64)

    metro_logit = 0.55 + 0.14 * (education - 12.0)
    metro = (rng.random(n_obs) < sigmoid(metro_logit)).astype(np.int64)

    fulltime_logit = 1.4 - 0.55 * female + 0.03 * experience + 0.08 * (education - 12.0)
    fulltime = (rng.random(n_obs) < sigmoid(fulltime_logit)).astype(np.int64)

    union_logit = (
        -1.65
        + 0.055 * tenure
        + 0.015 * experience
        - 0.04 * (education - 12.0)
        + 0.25 * metro
        + 0.45 * fulltime
        - 0.20 * female
        + cluster_union_shift[cluster]
    )
    union = (rng.random(n_obs) < sigmoid(union_logit)).astype(np.int64)

    intercept = np.ones(n_obs, dtype=np.int64)
    x_mat = np.column_stack(
        [
            intercept.astype(np.float64),
            education,
            experience,
            experience_sq,
            tenure,
            union.astype(np.float64),
            female.astype(np.float64),
            married.astype(np.float64),
            metro.astype(np.float64),
            fulltime.astype(np.float64),
        ]
    )

    loc = x_mat @ BETA_LOC
    scale_mult = np.maximum(
        1.0
        + 0.045 * (education - 12.0)
        - 0.24 * union.astype(np.float64)
        + 0.004 * experience,
        0.20,
    )
    sigma = noise_sd * scale_mult

    # t(6) variance = 6/4 = 1.5; centered log-normal exp(0.35*Z) - exp(0.5*0.35^2)
    inv_sd_t6 = np.sqrt(4.0 / 6.0)
    exp_mean = np.exp(0.5 * 0.35 * 0.35)
    t6 = rng.standard_t(6.0, size=n_obs) * inv_sd_t6
    logn_skew = np.exp(0.35 * rng.standard_normal(n_obs)) - exp_mean
    nu = 0.80 * t6 + 0.45 * logn_skew

    log_wage = loc + scale_mult * cluster_eta[cluster] + sigma * nu

    return pd.DataFrame(
        {
            "log_wage": log_wage,
            "intercept": intercept,
            "education": education,
            "experience": experience,
            "experience_sq": experience_sq,
            "tenure": tenure,
            "union": union,
            "female": female,
            "married": married,
            "metro": metro,
            "fulltime": fulltime,
            "cluster": cluster,
            "group": union,
        }
    )


def write_dataframe_csv(df: pd.DataFrame, path: Path) -> None:
    """Write DataFrame with full IEEE-754 precision for floats and clean integers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.12f")


def build_real_cdc_places_slice(real_data_dir: Path, out_path: Path) -> dict[str, Any] | None:
    """Extract a complete-case numeric tract slice from CDC PLACES / ACS 2017-2021 CSV."""
    src_path = real_data_dir / "cdc_places_acs_real.csv"
    if not src_path.is_file():
        return None

    raw = pd.read_csv(src_path)
    required = {
        "tract_fips",
        "state_abbr",
        "county_fips",
        "total_population",
        "measure_id",
        "data_value",
    }
    if not required.issubset(raw.columns):
        return None

    piv = (
        raw.pivot_table(
            index=["tract_fips", "state_abbr", "county_fips", "total_population"],
            columns="measure_id",
            values="data_value",
            aggfunc="mean",
        )
        .dropna()
        .reset_index()
        .sort_values("tract_fips")
        .reset_index(drop=True)
    )

    measure_cols = ["NOHSDP", "UNEMP", "HCOST", "CROWD", "SNGPNT", "AGE65", "BROAD"]
    if not {"POV150", "REMNRTY", *measure_cols}.issubset(piv.columns):
        return None

    median_remnrty = float(piv["REMNRTY"].median())
    high_minority = (piv["REMNRTY"] >= median_remnrty).astype(np.int64)

    # Map county_fips to contiguous integer cluster ids 0..G-1 sorted deterministically
    unique_counties = sorted(piv["county_fips"].unique().tolist())
    county_to_id = {c: idx for idx, c in enumerate(unique_counties)}
    cluster_ids = piv["county_fips"].map(county_to_id).astype(np.int64)

    out_df = pd.DataFrame(
        {
            "pov150": piv["POV150"].astype(np.float64),
            "intercept": np.ones(len(piv), dtype=np.int64),
            "nohsdp": piv["NOHSDP"].astype(np.float64),
            "unemp": piv["UNEMP"].astype(np.float64),
            "hcost": piv["HCOST"].astype(np.float64),
            "crowd": piv["CROWD"].astype(np.float64),
            "sngpnt": piv["SNGPNT"].astype(np.float64),
            "age65": piv["AGE65"].astype(np.float64),
            "broad": piv["BROAD"].astype(np.float64),
            "log_pop": np.log(piv["total_population"].astype(np.float64)),
            "high_minority": high_minority,
            "cluster": cluster_ids,
            "group": high_minority,
        }
    )
    write_dataframe_csv(out_df, out_path)
    return {
        "source_file": str(src_path),
        "raw_rows": len(raw),
        "complete_tracts": len(out_df),
        "n_params": 10,
        "n_clusters": len(unique_counties),
        "states": sorted(piv["state_abbr"].unique().tolist()),
        "state_counts": {k: int(v) for k, v in piv["state_abbr"].value_counts().sort_index().items()},
        "median_remnrty_split": median_remnrty,
        "group0_count": int((high_minority == 0).sum()),
        "group1_count": int((high_minority == 1).sum()),
        "output": str(out_path),
        "bytes": int(out_path.stat().st_size),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic qreg-rs benchmark datasets.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Output directory for generated CSV files (default: benchmarks/data)",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Fixed RNG seed (default: 42)")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    parity_df = generate_mincer_panel(n_obs=2_000, n_clusters=50, seed=args.seed)
    parity_path = out_dir / "parity.csv"
    write_dataframe_csv(parity_df, parity_path)

    scale_df = generate_mincer_panel(n_obs=50_000, n_clusters=50, seed=args.seed)
    scale_path = out_dir / "scale.csv"
    write_dataframe_csv(scale_df, scale_path)

    summary: dict[str, Any] = {
        "seed": args.seed,
        "parity": {
            "path": str(parity_path),
            "n_obs": len(parity_df),
            "n_params": 10,
            "n_clusters": int(parity_df["cluster"].nunique()),
            "group0_count": int((parity_df["group"] == 0).sum()),
            "group1_count": int((parity_df["group"] == 1).sum()),
            "bytes": int(parity_path.stat().st_size),
        },
        "scale": {
            "path": str(scale_path),
            "n_obs": len(scale_df),
            "n_params": 10,
            "n_clusters": int(scale_df["cluster"].nunique()),
            "group0_count": int((scale_df["group"] == 0).sum()),
            "group1_count": int((scale_df["group"] == 1).sum()),
            "bytes": int(scale_path.stat().st_size),
        },
    }

    real_data_dir_env = os.environ.get("REAL_DATA_DIR")
    if real_data_dir_env:
        real_dir = Path(real_data_dir_env)
        acs_pums = real_dir / "acs_pums_wages.csv"
        summary["acs_pums_wages_present"] = acs_pums.is_file()
        real_meta = build_real_cdc_places_slice(real_dir, out_dir / "real_cdc_places_acs.csv")
        if real_meta is not None:
            summary["real_cdc_places_acs"] = real_meta
    else:
        summary["acs_pums_wages_present"] = False

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
