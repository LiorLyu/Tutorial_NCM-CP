#!/usr/bin/env python3
"""Standard / Split Conformal Prediction on a frozen GNN surrogate.


Method:
  1. Invert frozen GNN log10(Id) -> linear Id.
  2. Conformity scores on final_calib:  s_i = |I_i - Î_i|
  3. Finite-sample conformal quantile
       q = s_(k),  k = ceil((n+1)(1-α)),  α = 0.1
  4. Prediction interval on any point:
       [max(Î - q, 0), Î + q]

Default assets in this directory:
  - gnn_pack.pt
  - split_config_local_n_iv.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ALPHA = 0.1


def conformal_q(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """Split-conformal quantile: k = ceil((n+1)(1-α))."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        return 0.0
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    return float(s[min(k, n) - 1])


def log10_to_id(log10_id: np.ndarray | torch.Tensor) -> np.ndarray:
    x = np.asarray(log10_id, dtype=np.float64)
    return np.power(10.0, x)


def subset_idx(config_ids: Sequence[str], keys: Sequence[str]) -> np.ndarray:
    want = set(map(str, keys))
    cid = np.asarray([str(x) for x in config_ids])
    return np.where(np.isin(cid, list(want)))[0]


def intervals(i_pred: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Constant-width absolute-residual Split CP intervals on linear Id."""
    lo = np.maximum(i_pred - q, 0.0)
    hi = i_pred + q
    return lo, hi


def summarize(
    i_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> Dict[str, float]:
    cover = (i_true >= lo) & (i_true <= hi)
    width = hi - lo
    return {
        "n": int(i_true.size),
        "coverage": float(np.mean(cover)),
        "mean_width": float(np.mean(width)),
        "median_width": float(np.median(width)),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Standard (absolute-residual) Split CP on frozen GNN pack"
    )
    p.add_argument("--pack", type=Path, default=HERE / "gnn_pack.pt")
    p.add_argument(
        "--split",
        type=Path,
        default=HERE / "split_config_local_n_iv.json",
        help="Config split with final_calib / test (same as paper residual fig)",
    )
    p.add_argument("--alpha", type=float, default=ALPHA)
    p.add_argument("--out", type=Path, default=HERE / "standard_cp_metrics.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    pack = torch.load(args.pack, map_location="cpu", weights_only=False)
    loc = json.loads(args.split.read_text())

    ca = subset_idx(pack["config_id"], loc["final_calib"])
    te = subset_idx(pack["config_id"], loc["test"])

    i_hat = log10_to_id(pack["yhat"])
    i_true = log10_to_id(pack["y"])

    scores_ca = np.abs(i_true[ca] - i_hat[ca])
    q = conformal_q(scores_ca, args.alpha)

    lo_te, hi_te = intervals(i_hat[te], q)
    metrics_te = summarize(i_true[te], lo_te, hi_te)
    lo_ca, hi_ca = intervals(i_hat[ca], q)
    metrics_ca = summarize(i_true[ca], lo_ca, hi_ca)

    out = {
        "method": "Standard Split CP (absolute residual on linear Id)",
        "alpha": float(args.alpha),
        "conformal_q": q,
        "n_calib": int(ca.size),
        "n_test": int(te.size),
        "calib": metrics_ca,
        "test": metrics_te,
        "pack": str(args.pack.resolve()),
        "split": str(args.split.resolve()),
        "note": (
            "Matches Split CP q in "
            "paper_figs/cger_residual_normalization "
            "(absolute residual; constant interval width)."
        ),
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
