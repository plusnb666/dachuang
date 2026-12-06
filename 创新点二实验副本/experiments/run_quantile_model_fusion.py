import argparse
import sys
from pathlib import Path

COPY_ROOT = Path(__file__).resolve().parents[1]
if str(COPY_ROOT) not in sys.path:
    sys.path.insert(0, str(COPY_ROOT))

from experiments.model_fusion_runner import run_model_fusion


def _resolve_from_copy_root(path):
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = COPY_ROOT / resolved
    return resolved.resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Fuse existing quantile-mapped source predictions using similarity weights."
        )
    )
    parser.add_argument(
        "--input-results-dir",
        default="results/quantile_fusion_source_inputs_5seeds",
        help="directory containing prediction_series.csv and domain_diagnostics.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/quantile_model_fusion_formal_5seeds",
        help="new or empty directory for fused predictions and metrics",
    )
    args = parser.parse_args(argv)
    weights, predictions, metrics = run_model_fusion(
        _resolve_from_copy_root(args.input_results_dir),
        _resolve_from_copy_root(args.output_dir),
    )
    print(
        f"Saved {len(weights)} source weights, {len(predictions)} fused predictions, "
        f"and {len(metrics)} model/seed metric rows to "
        f"{_resolve_from_copy_root(args.output_dir)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
