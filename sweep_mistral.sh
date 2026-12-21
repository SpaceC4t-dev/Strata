#!/usr/bin/env bash
# Restarts Compact 128K on the unauthenticated LAN endpoint for each trial.
set -euo pipefail
cd "$(dirname "$0")"
prefill=false
if [[ ${1:-} == --prefill ]]; then
    prefill=true
    shift
fi
if (( $# == 0 )); then
    echo "Usage: $0 --prefill CHUNK... | THREADS:ADMIT:LIMIT:RAM_GIB..." >&2
    exit 2
fi
for spec in "$@"; do
    if $prefill; then
        [[ $spec =~ ^(2048|4096|8192|16384)$ ]] || exit 2
    else
        [[ $spec =~ ^(4|6|8|10|12|16):[1-6]:([1-9]|10):[4-8]$ ]] || exit 2
    fi
done
out=$(mktemp -d "${TMPDIR:-/tmp}/mistral-sweep.XXXXXXXX")
echo "Results in $out"
engine_log="$HOME/.local/state/strata/launch/compact-128k.engine.log"
for spec in "$@"; do
    if $prefill; then
        export NCX_PP_CHUNK="$spec"
        args=(--suite long --max-tokens 1)
    else
        IFS=: read -r NCX_CPU_EXPERTS NCX_CPU_ADMIT NCX_CPU_MAX_PINNED NCX_RAM_KEEP_GIB <<< "$spec"
        export NCX_CPU_EXPERTS NCX_CPU_ADMIT NCX_CPU_MAX_PINNED NCX_RAM_KEEP_GIB
        args=(--suite "${SUITE:-short}")
    fi
    echo "Starting $spec"
    log="$out/$spec.log"
    ./server-mistral.sh --restart > "$log" 2>&1 || { tail "$log"; exit 1; }
    python3 bench_mistral.py --label "$spec" "${args[@]}" | tee -a "$out/results.jsonl"
    awk '/\[ncx\] ARCH / {block=""} {block=block $0 ORS} END {printf "%s", block}' "$engine_log" >> "$log"
done
