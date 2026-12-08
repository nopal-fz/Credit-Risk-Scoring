import numpy as np
import pandas as pd

from credit_scoring.scorecard import Scorecard, pd_to_score, points_scaling
from credit_scoring.woe import MISSING, OTHER, WoEBinner


def _toy(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(-2 + 1.5 * x))))
    cat = np.where(rng.random(n) < 0.5, "A", "B")
    X = pd.DataFrame({"x": x, "cat": cat, "noise": rng.normal(size=n)})
    X.loc[X.sample(frac=0.1, random_state=0).index, "x"] = np.nan
    return X, y


def test_woe_direction_and_iv():
    X, y = _toy()
    b = WoEBinner(n_bins=10).fit(X, y)
    table = pd.DataFrame(b.bins["x"].table)
    numeric = table[table["bin"] != MISSING]
    # higher x -> more defaults -> lower WoE; bins come out in data order, so sort by bad rate
    numeric = numeric.sort_values("bad_rate")
    assert numeric["woe"].is_monotonic_decreasing
    iv = b.iv_table().set_index("feature")["iv"]
    assert iv["x"] > 0.3 and iv["noise"] < 0.05


def test_missing_and_unseen_values():
    X, y = _toy()
    b = WoEBinner().fit(X, y)
    assert MISSING in b.bins["x"].woe
    new = pd.DataFrame({"x": [np.nan, 0.0], "cat": ["Z", None], "noise": [0.0, 0.0]})
    w = b.transform(new)
    assert w.loc[0, "x"] == b.bins["x"].woe[MISSING]
    assert w.loc[0, "cat"] == b.bins["cat"].woe.get(OTHER, 0.0)  # unseen level -> OTHER / neutral


def test_scorecard_points_add_up_to_score():
    X, y = _toy()
    sc = Scorecard(max_features=3, iv_min=0.0).fit(X, y)
    pts = sc.points_table()
    # rebuild the score for a few rows from the points table and compare
    sample = X.head(50)
    woe = sc.binner.transform(sample, sc.features)
    total = np.zeros(len(sample))
    for f in sc.features:
        lookup = pts[pts.feature == f].set_index("woe")["points"]
        total += woe[f].map(lambda w: lookup.iloc[np.argmin(np.abs(lookup.index - w))]).to_numpy()
    assert np.max(np.abs(total - sc.score(sample))) <= len(sc.features)  # rounding: <= 0.5 per feature


def test_score_scaling_anchor():
    factor, offset = points_scaling(20, 600, 50)
    assert abs(pd_to_score(1 / 51, 20, 600, 50) - 600) < 1e-6      # odds 50:1 -> 600
    assert abs(pd_to_score(1 / 101, 20, 600, 50) - 620) < 1e-6     # odds doubled -> +20
    assert factor > 0 and offset > 0
