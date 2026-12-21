#!/usr/bin/env bash
# RX 6800 / Ryzen 7 3700X. This LAN server has no authentication.
set -euo pipefail
cd "$(dirname "$0")/terminal"
python_bin="${STRATA_PYTHON:-$HOME/.local/share/strata/source-venv/bin/python}"
export NCX_CPU_EXPERTS="${NCX_CPU_EXPERTS:-8}"
export NCX_CPU_ADMIT="${NCX_CPU_ADMIT:-3}"
export NCX_CPU_MAX_PINNED="${NCX_CPU_MAX_PINNED:-8}"
export NCX_RAM_KEEP_GIB="${NCX_RAM_KEEP_GIB:-6}"
export STRATA_RAM_KEEP_GIB="$NCX_RAM_KEEP_GIB"
# The launcher may reuse an existing server when only NCX variables change.
if [[ ${1:-} == --restart ]]; then
    "$python_bin" -B strata.py launch --stop --preset compact-128k
    shift
fi
exec "$python_bin" -B strata.py launch --family nemochonk --model Compact \
    --model-path /mnt/nvme/gguf/NemoChonk-Nano-95B-A7B --context 128k \
    --vision off --draft off --access lan --port 8080 --no-api-key --yes --no-tui \
    --set "STRATA_RAM_KEEP_GIB=$STRATA_RAM_KEEP_GIB" "$@"
