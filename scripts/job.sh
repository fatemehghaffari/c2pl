#!/usr/bin/env bash
set -euo pipefail
: "${C2PL_WORK:?Set C2PL_WORK to your experiment output directory}"
export MPLBACKEND=Agg
exec "${PYTHON:-python}" "$@"
