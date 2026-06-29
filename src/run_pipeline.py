from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .common import (
    MODEL_FAMILIES,
    check_required_packages,
    configure_logging,
    dataset_names,
    ensure_output_dirs,
    load_config,
    model_names,
    run_ids,
    selected_items,
)
from .progress import ProgressTracker


LOGGER = logging.getLogger(__name__)


def run_pipeline(config_path: str | Path, quick: bool = False) -> None:
    check_required_packages(include_ml=True)
    config = load_config(config_path)
    configure_logging(bool(config.get("project", {}).get("verbose", False)))
    ensure_output_dirs(config)

    from .data_audit import run_audit
    from .evaluate import run_evaluation
    from .reporting import build_all_reports
    from .split_data import run_split
    from .train_final import train_final_model
    from .tune import run_tuning

    all_datasets = dataset_names(config)
    all_models = model_names(config)
    datasets = selected_items(config, quick, "datasets", all_datasets)
    models = selected_items(config, quick, "models", all_models)
    runs = run_ids(config, quick)
    include_ensemble = set(MODEL_FAMILIES).issubset(set(models))
    total_candidates = len(datasets) * len(runs) * (len(models) + (1 if include_ensemble else 0))
    pipeline_progress = ProgressTracker(
        config,
        "pipeline",
        total_units=total_candidates,
        metadata={
            "datasets": datasets,
            "models": models,
            "runs": runs,
            "include_ensemble": include_ensemble,
        },
    )

    LOGGER.info("Starting audit for datasets: %s", ", ".join(datasets))
    run_audit(config_path)
    LOGGER.info("Creating frozen stress-test splits")
    run_split(config_path)

    for dataset in datasets:
        for run_id in runs:
            LOGGER.info("Starting dataset=%s run_id=%s", dataset, run_id)
            for model in models:
                pipeline_progress.record(
                    "pipeline_model",
                    "stage_started",
                    detail=f"Starting {dataset}/{model}/run{run_id}",
                )
                run_tuning(config_path, dataset, model, run_id, quick=quick)
                train_final_model(config_path, dataset, model, run_id)
                pipeline_progress.record(
                    "pipeline_model",
                    "stage_finished",
                    completed_increment=1,
                    detail=f"Finished {dataset}/{model}/run{run_id}",
                )
            run_evaluation(config_path, dataset, run_id, models=models, include_ensemble=include_ensemble)
            if include_ensemble:
                pipeline_progress.record(
                    "pipeline_ensemble",
                    "stage_finished",
                    completed_increment=1,
                    detail=f"Finished {dataset}/ensemble/run{run_id}",
                )

    reports = build_all_reports(config)
    pipeline_progress.record("pipeline", "finished", detail="Finished all reports")
    LOGGER.info(
        "Finished pipeline: per_run_rows=%s aggregate_rows=%s selections=%s",
        len(reports["per_run"]),
        len(reports["aggregate"]),
        len(reports["selection"]),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the complete weighted Optuna variant-classification pipeline.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--quick", action="store_true", help="Use quick mode: fewer Optuna trials and runs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(args.config, quick=args.quick)


if __name__ == "__main__":
    main()
