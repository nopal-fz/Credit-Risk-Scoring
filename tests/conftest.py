import copy

import pytest

from credit_scoring.config import load_config
from credit_scoring.features import build_features
from credit_scoring.fixture import make_fixture


@pytest.fixture(scope="session")
def cfg():
    c = copy.deepcopy(load_config())
    c["lightgbm"]["num_boost_round"] = 300
    c["lightgbm"]["early_stopping_rounds"] = 50
    c["duckdb"]["memory_limit"] = "1GB"
    return c


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    return make_fixture(tmp_path_factory.mktemp("raw"), n=3000, seed=0)


@pytest.fixture(scope="session")
def features_path(raw_dir, tmp_path_factory, cfg):
    out = tmp_path_factory.mktemp("features") / "features.parquet"
    build_features(raw_dir, out, cfg)
    return out


@pytest.fixture(scope="session")
def trained(features_path, tmp_path_factory, cfg):
    from credit_scoring.train import run
    base = tmp_path_factory.mktemp("run")
    summary = run(features_path, base / "models", base / "reports", cfg)
    return {"summary": summary, "models": base / "models", "reports": base / "reports"}
