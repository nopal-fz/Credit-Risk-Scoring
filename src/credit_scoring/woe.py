"""Weight of Evidence (WoE) binning, the classic input transform for credit scorecards.

Each feature is cut into bins (quantiles for numbers, frequent levels for categories,
plus a separate bin for missing values). Every bin is then replaced by

    WoE = ln( share of all goods in this bin / share of all bads in this bin )

so WoE > 0 means the bin holds relatively more good payers (lower risk), WoE < 0 more
defaulters. Information Value (IV) sums how far the two distributions differ across bins
and is the usual way to rank features before fitting the scorecard:
IV < 0.02 useless, 0.02-0.1 weak, 0.1-0.3 medium, > 0.3 strong (> 0.5: check for leakage).
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

MISSING = "__MISSING__"
OTHER = "__OTHER__"


@dataclass
class FeatureBins:
    name: str
    kind: str                      # "numeric" or "categorical"
    edges: list | None             # numeric: inner cut points, bin i = [edges[i-1], edges[i])
    categories: list | None        # categorical: levels kept as their own bin
    woe: dict                      # bin label -> WoE
    iv: float
    table: list                    # per-bin summary for the report


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def _numeric_labels(values: np.ndarray, edges: list) -> np.ndarray:
    bounds = [-np.inf, *edges, np.inf]
    names = np.array([f"[{_fmt(bounds[i])}, {_fmt(bounds[i + 1])})" for i in range(len(bounds) - 1)], dtype=object)
    idx = np.searchsorted(np.asarray(edges, dtype=float), values, side="right")
    labels = names[idx]
    labels[np.isnan(values)] = MISSING
    return labels


def _categorical_labels(series: pd.Series, categories: list) -> np.ndarray:
    s = series.astype(object).where(series.notna(), MISSING).astype(str).to_numpy(dtype=object)
    keep = set(categories) | {MISSING}
    return np.where(np.isin(s, list(keep)), s, OTHER)


class WoEBinner:
    def __init__(self, n_bins: int = 10, min_bin_share: float = 0.05, smoothing: float = 0.5):
        self.n_bins = n_bins
        self.min_bin_share = min_bin_share
        self.smoothing = smoothing  # added to each bin's counts so empty cells do not give ln(0)
        self.bins: dict[str, FeatureBins] = {}

    @staticmethod
    def _is_numeric(s: pd.Series) -> bool:
        return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)

    def _numeric_edges(self, values: np.ndarray) -> list:
        finite = values[~np.isnan(values)]
        if finite.size == 0:
            return []
        uniq = np.unique(finite)
        if uniq.size <= self.n_bins:
            # few distinct values (flags, counts): one bin per value, cut halfway between them
            return list((uniq[:-1] + uniq[1:]) / 2)
        qs = np.quantile(finite, np.linspace(0, 1, self.n_bins + 1)[1:-1])
        return list(np.unique(qs))

    def _labels(self, s: pd.Series, fb: FeatureBins) -> np.ndarray:
        if fb.kind == "numeric":
            return _numeric_labels(s.to_numpy(dtype=float, na_value=np.nan), fb.edges)
        return _categorical_labels(s, fb.categories)

    def fit(self, X: pd.DataFrame, y) -> "WoEBinner":
        y = np.asarray(y)
        n_bad_total, n_good_total = y.sum(), (1 - y).sum()
        for col in X.columns:
            s = X[col]
            if self._is_numeric(s):
                fb = FeatureBins(col, "numeric", self._numeric_edges(s.to_numpy(dtype=float, na_value=np.nan)),
                                 None, {}, 0.0, [])
            else:
                share = s.astype(object).value_counts(normalize=True, dropna=True)
                cats = [str(c) for c in share[share >= self.min_bin_share].index]
                fb = FeatureBins(col, "categorical", None, cats, {}, 0.0, [])

            labels = self._labels(s, fb)
            frame = pd.DataFrame({"bin": labels, "bad": y})
            grouped = frame.groupby("bin", sort=False)["bad"].agg(["size", "sum"])
            bad = grouped["sum"].to_numpy(dtype=float)
            good = grouped["size"].to_numpy(dtype=float) - bad
            k, a = len(grouped), self.smoothing
            dist_bad = (bad + a) / (n_bad_total + a * k)
            dist_good = (good + a) / (n_good_total + a * k)
            woe = np.log(dist_good / dist_bad)
            fb.iv = float(np.sum((dist_good - dist_bad) * woe))
            fb.woe = {str(b): float(w) for b, w in zip(grouped.index, woe)}
            fb.table = [
                {"bin": str(b), "n": int(n), "bad_rate": float(bd / n), "woe": float(w)}
                for b, n, bd, w in zip(grouped.index, grouped["size"], bad, woe)
            ]
            self.bins[col] = fb
        return self

    def transform(self, X: pd.DataFrame, columns: list | None = None) -> pd.DataFrame:
        columns = columns or list(self.bins)
        out = {}
        for col in columns:
            fb = self.bins[col]
            labels = self._labels(X[col], fb)
            # a bin never seen in training (e.g. a new category) gets WoE 0 = neutral
            out[col] = np.array([fb.woe.get(lbl, 0.0) for lbl in labels], dtype=float)
        return pd.DataFrame(out, index=X.index)

    def iv_table(self) -> pd.DataFrame:
        rows = [(fb.name, fb.kind, len(fb.woe), fb.iv) for fb in self.bins.values()]
        return (pd.DataFrame(rows, columns=["feature", "kind", "n_bins", "iv"])
                .sort_values("iv", ascending=False, ignore_index=True))

    def to_dict(self, columns: list | None = None) -> dict:
        columns = columns or list(self.bins)
        return {
            "n_bins": self.n_bins, "min_bin_share": self.min_bin_share, "smoothing": self.smoothing,
            "bins": {c: asdict(self.bins[c]) for c in columns},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WoEBinner":
        obj = cls(d["n_bins"], d["min_bin_share"], d["smoothing"])
        obj.bins = {c: FeatureBins(**fb) for c, fb in d["bins"].items()}
        return obj
