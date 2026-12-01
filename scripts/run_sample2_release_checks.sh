#!/usr/bin/env bash
# Reproduce the intentional failure in 1.0.0 and the corrected run in 1.0.1.
# Replace REPOSITORY_URL with the credential-free clone URL for the submitted repo.
set -euo pipefail
: "${REPOSITORY_URL:?Set REPOSITORY_URL to the submitted Git clone URL}"

failure_log="${TMPDIR:-/tmp}/nyc-sample2-v1.0.0.log"
success_log="${TMPDIR:-/tmp}/nyc-sample2-v1.0.1.log"

printf '\n1) Expected failure: release 1.0.0 should fail test_proper_boundaries.\n'
set +e
mlflow run "$REPOSITORY_URL" -v 1.0.0 \
  -P hydra_options="etl.sample='sample2.csv'" 2>&1 | tee "$failure_log"
run_status=${PIPESTATUS[0]}
set -e
if [[ $run_status -eq 0 ]]; then
  echo "ERROR: release 1.0.0 unexpectedly succeeded; inspect whether the historical tag contains the intended pre-fix code." >&2
  exit 1
fi
if ! grep -q "test_proper_boundaries" "$failure_log"; then
  echo "ERROR: release 1.0.0 failed, but not for the expected geographical-boundary test. Inspect $failure_log." >&2
  exit 1
fi
echo "Expected geographical-boundary failure observed for release 1.0.0."

printf '\n2) Corrected run: release 1.0.1 should complete.\n'
mlflow run "$REPOSITORY_URL" -v 1.0.1 \
  -P hydra_options="etl.sample='sample2.csv'" 2>&1 | tee "$success_log"
echo "Corrected release 1.0.1 completed. Inspect W&B for the new sample and model artifacts."
