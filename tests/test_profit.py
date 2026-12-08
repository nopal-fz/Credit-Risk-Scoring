import numpy as np
import pytest

from credit_scoring.profit import best_cutoff, breakeven_pd, evaluate_cutoff, realized_profit


def test_realized_profit_by_hand():
    y = np.array([0, 1, 0])
    credit = np.array([100.0, 200.0, 50.0])
    np.testing.assert_allclose(realized_profit(y, credit, margin=0.1, lgd=0.5), [10, -100, 5])


def test_best_cutoff_stops_before_losses():
    # sorted by PD: good, good, bad (big loss), good
    y = np.array([0, 0, 1, 0])
    pd_hat = np.array([0.01, 0.02, 0.30, 0.40])
    credit = np.full(4, 100.0)
    cut = best_cutoff(y, pd_hat, credit, margin=0.1, lgd=0.5)
    assert cut == 0.02
    ev = evaluate_cutoff(y, pd_hat, credit, cut, 0.1, 0.5)
    assert ev["approval_rate"] == 0.5 and ev["profit"] == 20.0
    assert ev["profit_approve_all"] == -20.0


def test_breakeven():
    assert breakeven_pd(0.15, 0.60) == pytest.approx(0.2)
