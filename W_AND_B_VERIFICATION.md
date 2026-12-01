# W&B reviewer verification runbook

This runbook closes the W&B evidence gaps without fabricating remote evidence. Run from the repository root after authenticating with `wandb login` (or `WANDB_API_KEY`).

Set your actual W&B entity once:

```bash
export WANDB_ENTITY="YOUR_WANDB_ENTITY"
export WANDB_PROJECT="nyc_airbnb"
```

## 1. Create the required reference alias

After a successful pipeline run has uploaded `clean_sample.csv`:

```bash
python scripts/wandb_admin.py --entity "$WANDB_ENTITY" --project "$WANDB_PROJECT" --set-reference
```

## 2. Run at least three distinct hyperparameter training jobs

First run the pipeline through download, cleaning, checks and splitting. Then run the provided 15-job Hydra grid:

```bash
bash scripts/run_hyperparameter_search.sh
```

The grid crosses 3 TF-IDF feature counts with 5 `max_features` values. It creates 15 different configurations. Check the W&B project table for finished `train_random_forest` runs and their `mae`, `r2`, `max_tfidf_features`, and `max_features` values.

## 3. Automatically promote the lowest-validation-MAE model

After the sweep finishes:

```bash
python scripts/wandb_admin.py --entity "$WANDB_ENTITY" --project "$WANDB_PROJECT" --promote-best
```

The script scans finished `train_random_forest` runs, selects the `random_forest_export` artifact with the lowest `validation_mae` metadata, and assigns that exact artifact version the `prod` alias. It reports the selected run, metric, version, and alias.

## 4. Verify aliases and experiment count

```bash
python scripts/wandb_admin.py --entity "$WANDB_ENTITY" --project "$WANDB_PROJECT" --verify
```

A successful verification requires both `clean_sample.csv:reference` and `random_forest_export:prod`, plus at least three finished training runs. The JSON output lists the runs and their hyperparameter configurations. Exit code 2 indicates a missing alias; exit code 3 indicates fewer than three finished training runs.

## 5. Test the promoted model

Once `prod` exists, run:

```bash
mlflow run . -P steps=test_regression_model
```

Inspect the W&B `test_model` run summary for `validation_mae`, `test_mae`, `mae_delta_vs_validation`, and `test_to_validation_mae_ratio` (the ratio is omitted when validation MAE is zero).

## 6. Verify lineage in W&B

Open the `nyc_airbnb` project → Artifacts → `random_forest_export` → the promoted artifact version → **Lineage**. Confirm the graph links the raw `sample.csv` artifact through `clean_sample.csv`, `trainval_data.csv`, and the training run to the final model artifact. The training code records these edges through `run.use_artifact(...)` and `run.log_artifact(...)`; lineage is rendered by W&B and cannot be truthfully represented by a local screenshot.

Save a screenshot of the actual W&B Lineage page for the reviewer.

## 7. Confirm public project visibility

In W&B project settings, set project visibility to **Public**. Open the project URL in a private/incognito browser session while signed out. A successful signed-out view is the reviewer-facing proof. Visibility is an account-side setting and is not changed by this repository script.

## 8. Sample2 release regression

Set the repository clone URL and run:

```bash
export REPOSITORY_URL="https://github.com/OWNER/REPOSITORY.git"
bash scripts/run_sample2_release_checks.sh
```

The first run (1.0.0) is expected to fail on the out-of-boundary row. The second run (1.0.1) should pass the geographical check and produce a new trained model. Confirm the resulting W&B artifacts and save the actual run URLs/screenshots.

## 9. Submission Details

In the course submission form, enter both the public W&B project URL and source repository URL, plus `Repository platform: GitHub` (or Azure Repos as appropriate). This form is outside the ZIP and must be completed by the submitter.
