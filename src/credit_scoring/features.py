"""Build the applicant-level feature table from the raw Home Credit CSVs with DuckDB.

All feature logic lives in sql/*.sql; this module only registers the raw files
as views, runs the SQL files in order, and writes the result to Parquet.

    python -m credit_scoring.features --raw data/raw --out data/features.parquet
"""
import argparse
import time
from pathlib import Path

import duckdb

from .config import SQL_DIR, load_config

# view name used in the SQL -> raw CSV file name in the Kaggle download
RAW_FILES = {
    "application": "application_train.csv",
    "bureau": "bureau.csv",
    "bureau_balance": "bureau_balance.csv",
    "previous_application": "previous_application.csv",
    "installments_payments": "installments_payments.csv",
    "pos_cash_balance": "POS_CASH_balance.csv",
    "credit_card_balance": "credit_card_balance.csv",
}


def register_raw(con: duckdb.DuckDBPyConnection, raw_dir: Path) -> None:
    for view, filename in RAW_FILES.items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"missing {path}")
        # sample_size=-1 scans the whole file to infer column types, so a column that
        # is empty for the first rows is not mistyped.
        con.execute(
            f"CREATE OR REPLACE VIEW {view} AS "
            f"SELECT * FROM read_csv('{path.as_posix()}', header = true, sample_size = -1)"
        )


def build_features(raw_dir: str | Path, out_path: str | Path, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    raw_dir, out_path = Path(raw_dir), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{cfg['duckdb']['memory_limit']}'")
    con.execute(f"SET threads = {int(cfg['duckdb']['threads'])}")
    register_raw(con, raw_dir)

    timings = {}
    for sql_file in sorted(SQL_DIR.glob("*.sql")):
        t0 = time.perf_counter()
        con.execute(sql_file.read_text(encoding="utf-8"))
        timings[sql_file.name] = round(time.perf_counter() - t0, 1)
        print(f"{sql_file.name:<22} {timings[sql_file.name]:>6.1f}s")

    n_rows, n_ids = con.execute("SELECT COUNT(*), COUNT(DISTINCT SK_ID_CURR) FROM features").fetchone()
    if n_rows != n_ids:
        raise ValueError(f"features has {n_rows} rows but {n_ids} applicants; a join duplicated rows")
    n_cols = len(con.execute("SELECT * FROM features LIMIT 0").description)

    con.execute(f"COPY features TO '{out_path.as_posix()}' (FORMAT parquet)")
    con.close()
    print(f"wrote {out_path}: {n_rows} rows x {n_cols} columns")
    return {"rows": n_rows, "columns": n_cols, "timings_s": timings}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/features.parquet")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    build_features(args.raw, args.out, load_config(args.config))


if __name__ == "__main__":
    main()
