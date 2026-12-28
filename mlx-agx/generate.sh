#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=$root/build
target=${1:-g13s}
case $target in
    g13s) compiler_name=agx-spirv ;;
    g14x) compiler_name=agx-spirv-g14x ;;
    g15s) compiler_name=agx-spirv-g15s ;;
    g16s) compiler_name=agx-spirv-m4 ;;
    *) echo 'Usage: generate.sh g13s|g14x|g15s|g16s' >&2; exit 1 ;;
esac

if [ -n "${AGX_SPIRV:-}" ]; then
    compiler=$AGX_SPIRV
else
    : "${AGX_RUNTIME:=$root/../agx-runtime}"
    compiler=$root/../ggml-agx/build/src/asahi/agxmesh/$compiler_name
    if [ ! -x "$compiler" ]; then
        AGX_RUNTIME="$AGX_RUNTIME" "$root/../ggml-agx/generate.sh" compiler
    fi
fi

exec python3 -B "$root/mlx/pack.py" "$compiler" "$out/pack-$target.bin"
