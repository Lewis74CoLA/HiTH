#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    echo "Usage: bash visualization/render.sh WORKSPACE"
    exit 0
fi
source_dir=$(cd "$(dirname "$0")" && pwd)
if [[ $# != 1 || ! -d "$1/source_data" || ! -d "$1/input" ]]; then
    echo "Supply a separate workspace with the assets in configs/figure_inputs.tsv. See docs/visualization.md" >&2
    exit 2
fi
cd "$1"
mkdir -p QA components figures panels final review
for step in compact target compose roi revise; do
    python "$source_dir/$step.py"
done
