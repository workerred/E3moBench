# CLI entry point for nightly MLE optimization.
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Command-line entry point for offline human BPA MAP fitting and optional report export."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("run_nightly_mle")


def parse_args():
    parser = argparse.ArgumentParser(description="Human BPA MAP optimization (optional --final weak prior)")
    parser.add_argument(
        "--delta-mu-threshold",
        type=float,
        default=Config.GLOBAL_DELTA_MU_THRESHOLD,
        help="Score-change diagnostic threshold (does not stop annotation)",
    )
    parser.add_argument(
        "--fisher-sigma-threshold",
        type=float,
        default=Config.FISHER_SIGMA_THRESHOLD,
        help="Fisher σ convergence threshold",
    )
    parser.add_argument(
        "--roi-warning-threshold",
        type=float,
        default=Config.ROI_WARNING_THRESHOLD,
        help="ROI diagnostic warning threshold (does not stop annotation)",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=2000,
        help="Maximum number of MAP epochs",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=50,
        help="Early stopping patience",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze only without writing to the database",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force execution even if there are no new annotations",
    )
    parser.add_argument(
        "--min-new-comparisons",
        type=int,
        default=Config.MIN_NEW_COMPARISONS,
        help="Minimum number of new comparisons required to trigger MAP",
    )
    parser.add_argument(
        "--pool-type",
        type=str,
        default=None,
        help="Run only the specified pool, e.g. evoked or expressed",
    )
    parser.add_argument(
        "--dimension",
        type=str,
        default=None,
        help="Run only the specified dimension, e.g. valence / arousal / dominance",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Use weaker prior regularization for final score estimation",
    )
    parser.add_argument(
        "--prior-l2-weight",
        type=float,
        default=None,
        help="Manually override the prior L2 weight (lam_anchor)",
    )
    parser.add_argument(
        "--prior-decay",
        type=float,
        default=None,
        help="Manually override the prior decay coefficient (gamma_decay)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    from services.nightly_mle_service import run_mle_for_all_dimensions

    result = run_mle_for_all_dimensions(
        db_dsn=Config.DATABASE_URL,
        max_epochs=args.max_epochs,
        patience=args.patience,
        delta_mu_threshold=args.delta_mu_threshold,
        fisher_sigma_threshold=args.fisher_sigma_threshold,
        roi_warning_threshold=args.roi_warning_threshold,
        skip_if_no_new=not args.force,
        dry_run=args.dry_run,
        logger=logger,
        min_new_comparisons=args.min_new_comparisons,
        force=args.force,
        target_pool_type=args.pool_type,
        target_dimension=args.dimension,
        final_mode=args.final,
        prior_l2_weight=args.prior_l2_weight,
        prior_decay=args.prior_decay,
    )

    if result["errors"]:
        logger.warning("%d dimensions failed during MLE optimization", len(result["errors"]))
        for err in result["errors"]:
            logger.warning("  %s/%s: %s", err["pool_type"], err["dimension"], err["error"])

    if not args.dry_run and result["dimensions_processed"] > 0:
        try:
            from tools.generate_daily_report import generate_daily_json
            from datetime import date
            report_path = generate_daily_json(date.today(), db_dsn=Config.DATABASE_URL)
            logger.info("Daily report generated: %s", report_path)
        except Exception as exc:
            logger.warning("Daily report generation failed: %s", exc)

    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

