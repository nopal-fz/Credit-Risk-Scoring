"""Fail the training job if test metrics fall below thresholds.json, so a worse model is never committed.

    python scripts/check_metrics.py reports/metrics.json thresholds.json
"""
import json
import sys


def main(metrics_path: str, thresholds_path: str) -> int:
    metrics = json.load(open(metrics_path))["metrics"]
    thresholds = json.load(open(thresholds_path))
    failed = False
    for key, minimum in thresholds.items():
        model, split, metric = key.split(".")
        value = metrics[model][split][metric]
        ok = value >= minimum
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'}  {key:<22} {value:.4f}  (min {minimum})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
