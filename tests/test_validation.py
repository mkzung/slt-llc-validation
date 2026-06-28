import math

from llc_validation import MonomialLoss, estimate_llc, lambda_theory


def test_lambda_theory():
    # K(w) = 0.5 * sum_i w_i^{p_i}  ->  lambda = sum_i 1 / p_i
    assert lambda_theory([2]) == 0.5
    assert lambda_theory([2, 2]) == 1.0
    assert lambda_theory([2, 2, 2]) == 1.5
    assert lambda_theory([4]) == 0.25
    assert lambda_theory([4, 2]) == 0.75


def test_model_minimised_at_zero():
    m = MonomialLoss([2, 4])
    assert float(m()) == 0.0  # parameters initialise at the minimum w0 = 0


def test_estimator_recovers_regular_1d():
    # Regular 1-D model has lambda = 0.5; a quick localized-SGLD estimate should
    # land in the right ballpark (LLC estimation is noisy, so the bound is loose).
    v = estimate_llc([2], seed=0, num_chains=4, num_draws=100, num_burnin_steps=150)
    assert math.isfinite(v) and 0.3 < v < 0.8
