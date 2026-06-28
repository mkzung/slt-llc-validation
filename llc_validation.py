"""Validate devinterp's local-learning-coefficient (LLC) estimator against
analytically known learning coefficients on monomial (quasi-homogeneous) singularities.

Singular Learning Theory (Watanabe) gives the learning coefficient - the real
log canonical threshold, lambda - in closed form for monomial (quasi-homogeneous)
losses. For

    K(w) = 0.5 * sum_i w_i ** p_i        (each p_i a positive even integer)

minimized at w = 0, the coefficient is

    lambda = sum_i 1 / p_i

so a regular (non-degenerate) d-parameter quadratic has lambda = d / 2, and each
quartic direction contributes 1/4 instead of 1/2 (a more degenerate minimum).

This script estimates lambda with devinterp's `LLCEstimator` (localized SGLD)
on these toys and compares the estimate to the exact value - a calibration check
on the estimator over cases where the ground truth is known. LLC estimation is
notoriously sensitive (devinterp's own docs call it "more of an art than a
science"), so the point is to see how closely, and how reliably, the estimator
tracks the analytic coefficient.

Run:
    python llc_validation.py            # full sweep (3 seeds) -> results.json
    python llc_validation.py --quick    # fast smoke (fewer chains/draws)
"""
from __future__ import annotations

import argparse
import json
import statistics
import warnings

import torch
from torch.utils.data import DataLoader, TensorDataset

from devinterp.slt.sampler import LLCEstimator, sample
from devinterp.optim import SGLD
from devinterp.utils import default_nbeta

# devinterp emits convergence / usage hints; we set burn-in > draws and report the
# calibration explicitly, so these are expected guidance rather than silenced bugs.
warnings.filterwarnings("ignore")

N = 1000  # "dataset" size; sets the SGLD inverse temperature nbeta = n / log(n)


class MonomialLoss(torch.nn.Module):
    """Loss surface K(w) = 0.5 * sum_i w_i ** p_i, minimized at w = 0."""

    def __init__(self, powers: list[int]):
        super().__init__()
        self.powers = list(powers)
        self.w = torch.nn.Parameter(torch.zeros(len(powers)))

    def forward(self, _x: torch.Tensor | None = None) -> torch.Tensor:
        return 0.5 * sum(self.w[i] ** self.powers[i] for i in range(len(self.powers)))


def lambda_theory(powers: list[int]) -> float:
    """Analytic learning coefficient for K(w) = 0.5 * sum_i w_i ** p_i."""
    return sum(1.0 / p for p in powers)


def _evaluate(model: torch.nn.Module, _batch: torch.Tensor) -> dict[str, torch.Tensor]:
    # The loss is data-independent (a pure function of the weights), so the batch is
    # ignored; the dataset only fixes n (hence the SGLD temperature).
    return {"loss": model()}


def estimate_llc(
    powers: list[int],
    seed: int,
    *,
    lr: float = 1e-3,
    localization: float = 1.0,
    num_chains: int = 8,
    num_draws: int = 300,
    num_burnin_steps: int = 500,
) -> float:
    """Estimate the learning coefficient of K(w) = 0.5 * sum w_i^{p_i} via devinterp."""
    torch.manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.zeros(N, 1), torch.zeros(N, 1)), batch_size=N)
    nbeta = float(default_nbeta(loader))
    model = MonomialLoss(powers)  # initialised at the minimum w0 = 0
    llc = LLCEstimator(
        num_chains=num_chains, num_draws=num_draws,
        init_loss=torch.tensor(0.0), nbeta=nbeta,  # L_n(w0) = 0
    )
    sample(
        model, loader, callbacks=[llc], evaluate=_evaluate, sampling_method=SGLD,
        optimizer_kwargs={"lr": lr, "localization": localization, "nbeta": nbeta},
        num_draws=num_draws, num_chains=num_chains, num_burnin_steps=num_burnin_steps,
        seed=seed, device="cpu", verbose=False,
    )
    return float(llc.get_results()["llc/mean"])


CASES: list[tuple[str, list[int]]] = [
    ("regular d=1", [2]),
    ("regular d=2", [2, 2]),
    ("regular d=3", [2, 2, 2]),
    ("regular d=5", [2, 2, 2, 2, 2]),
    ("quartic 1D", [4]),
    ("mixed w1^4+w2^2", [4, 2]),
]
SEEDS = [0, 1, 2]


def main() -> None:
    ap = argparse.ArgumentParser(description="LLC validation on monomial-loss toys")
    ap.add_argument("--quick", action="store_true",
                    help="fast smoke: 4 chains, 100 draws, 150 burn-in")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()
    kw = dict(num_chains=4, num_draws=100, num_burnin_steps=150) if args.quick else {}

    rows = []
    print(f"{'case':18} {'lambda_theory':>13} {'llc_estimate':>22} {'rel_err':>8}")
    for name, powers in CASES:
        vals = [estimate_llc(powers, s, **kw) for s in SEEDS]
        mu, sd = statistics.mean(vals), statistics.pstdev(vals)
        th = lambda_theory(powers)
        rel = (mu - th) / th
        rows.append(dict(case=name, powers=powers, lambda_theory=th,
                         llc_mean=mu, llc_sd=sd, rel_err=rel, seeds=SEEDS, vals=vals))
        print(f"{name:18} {th:13.3f} {mu:12.3f} +/- {sd:5.3f} {rel:>+8.1%}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
