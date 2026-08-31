#!/usr/bin/env bash
# Fetch the CDC FluSight hub: every team's submissions plus the ground truth.
#
# About 2 GB checked out. A shallow clone is enough; the history is not used.
set -euo pipefail
cd "$(dirname "$0")"
if [ -d hub/.git ]; then
  echo "updating existing clone"
  git -C hub pull --ff-only
else
  git clone --depth 1 https://github.com/cdcepi/FluSight-forecast-hub.git hub
fi
echo
echo "target data:"
ls -la hub/target-data/
echo
echo "teams with submissions: $(ls hub/model-output | wc -l)"
