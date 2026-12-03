#!/usr/bin/env python3
"""Build a static numerical-figure HTML report from latest saved exports."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rsoxs_unified_workup.catalog import build_results_catalog, select_results
from rsoxs_unified_workup.figure_data import build_figure_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--all-samples", action="store_true", help="Default: only April 2026 KSR scan sets")
    args = parser.parse_args()
    catalog = build_results_catalog(args.project / "results")
    view = select_results(catalog, latest_only=True, review_status=None)
    if not args.all_samples:
        view = view[view["scan_set_id"].astype(str).str.match(r"^ksr[^_]*_2026apr_")]
    directories = [Path(row["manifest_path"]).parent for _, row in view.iterrows()]
    summary = build_figure_report(
        directories, args.output or args.project / "reports" / "figure_review" / "data_backed_fig_review.html",
    )
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
