#!/usr/bin/env python3
"""Verify W&B training artifacts and manage required artifact aliases.

Usage:
  python scripts/wandb_admin.py --entity ENTITY --project nyc_airbnb --set-reference
  python scripts/wandb_admin.py --entity ENTITY --project nyc_airbnb --promote-best
  python scripts/wandb_admin.py --entity ENTITY --project nyc_airbnb --verify

Requires `wandb login` or WANDB_API_KEY in the environment. This script never
creates fake runs or artifacts; it operates only on artifacts already in W&B.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

import wandb


def _artifact_validation_mae(artifact: Any) -> float | None:
    value = (artifact.metadata or {}).get("validation_mae")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result >= 0 else None


def set_reference(api: wandb.Api, path: str) -> dict[str, Any]:
    artifact = api.artifact(f"{path}/clean_sample.csv:latest")
    artifact.alias("reference")
    return {"artifact": artifact.name, "version": artifact.version, "aliases": artifact.aliases}


def promote_best(api: wandb.Api, path: str, write_config: bool = False) -> dict[str, Any]:
    runs = api.runs(path, filters={"state": "finished"})
    candidates: list[tuple[float, Any, Any]] = []
    for run in runs:
        if run.job_type != "train_random_forest":
            continue
        for artifact in run.logged_artifacts():
            if artifact.name.split(":", 1)[0].split("/")[-1] != "random_forest_export":
                continue
            mae = _artifact_validation_mae(artifact)
            if mae is not None:
                candidates.append((mae, run, artifact))
    if not candidates:
        raise RuntimeError(
            "No finished train_random_forest run with a random_forest_export artifact "
            "containing validation_mae was found. Run the Hydra sweep and training first."
        )
    mae, run, artifact = min(candidates, key=lambda item: item[0])
    artifact.alias("prod")
    config_update = None
    if write_config:
        config_path = Path("config.yaml")
        if not config_path.is_file():
            raise FileNotFoundError("config.yaml not found; run this command from the repository root")
        project_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        run_config = dict(run.config)
        modeling = project_config.setdefault("modeling", {})
        rf_defaults = modeling.setdefault("random_forest", {})
        for key in ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf",
                    "n_jobs", "criterion", "max_features", "oob_score"):
            if key in run_config:
                rf_defaults[key] = run_config[key]
        if "max_tfidf_features" in run_config:
            modeling["max_tfidf_features"] = int(run_config["max_tfidf_features"])
        config_path.write_text(yaml.safe_dump(project_config, sort_keys=False), encoding="utf-8")
        config_update = str(config_path)
    return {
        "selected_run": run.id,
        "validation_mae": mae,
        "artifact": artifact.name,
        "version": artifact.version,
        "aliases": artifact.aliases,
        "selection_rule": "minimum validation_mae among finished train_random_forest runs",
        "default_config_updated": config_update,
    }


def verify(api: wandb.Api, path: str) -> dict[str, Any]:
    report: dict[str, Any] = {"project": path, "checks": {}}
    for name, alias in (("clean_sample.csv", "reference"), ("random_forest_export", "prod")):
        try:
            artifact = api.artifact(f"{path}/{name}:{alias}")
            report["checks"][f"{name}:{alias}"] = {
                "status": "FOUND",
                "version": artifact.version,
                "aliases": artifact.aliases,
                "validation_mae": _artifact_validation_mae(artifact),
            }
        except Exception as exc:  # W&B raises several API-specific not-found errors.
            report["checks"][f"{name}:{alias}"] = {"status": "MISSING", "detail": str(exc)}
    runs = api.runs(path, filters={"state": "finished"})
    training_runs = [run for run in runs if run.job_type == "train_random_forest"]
    report["finished_training_runs"] = len(training_runs)
    report["hyperparameter_configurations"] = [
        {"run_id": run.id, "config": dict(run.config), "mae": run.summary.get("mae")}
        for run in training_runs
    ]
    report["minimum_training_runs_met"] = len(training_runs) >= 3
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", required=True)
    parser.add_argument("--project", default="nyc_airbnb")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--set-reference", action="store_true")
    actions.add_argument("--promote-best", action="store_true")
    parser.add_argument("--write-config", action="store_true", help="When promoting, write the selected run parameters into config.yaml")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = f"{args.entity}/{args.project}"
    api = wandb.Api()
    try:
        if args.set_reference:
            result = set_reference(api, path)
        elif args.promote_best:
            result = promote_best(api, path, write_config=args.write_config)
        else:
            result = verify(api, path)
        print(json.dumps(result, indent=2, default=str))
        if args.verify:
            checks = result["checks"]
            if any(item["status"] != "FOUND" for item in checks.values()):
                return 2
            if not result["minimum_training_runs_met"]:
                return 3
        return 0
    except Exception as exc:
        print(f"W&B operation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
