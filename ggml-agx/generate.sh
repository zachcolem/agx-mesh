#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
: "${AGX_RUNTIME:?Set AGX_RUNTIME to the absolute path of the agx-runtime checkout}"
case $AGX_RUNTIME in /*) ;; *) echo 'AGX_RUNTIME must be absolute' >&2; exit 1 ;; esac
out=$root/build
. "$AGX_RUNTIME/mesa.sh"

compile() {
    for header in abi.h layout.h; do
        test -f "$AGX_RUNTIME/include/agx-runtime/$header"
    done
    prepare_mesa "$out" agxmesh
    mkdir -p "$extension/agx-runtime"
    for f in "$root/meson.build" "$root/ggml/compile.c" "$root/ggml/compile-agx3.h"; do
        cmp -s "$f" "$extension/${f##*/}" || cp "$f" "$extension/"
    done
    for header in abi.h layout.h; do
        file=$AGX_RUNTIME/include/agx-runtime/$header
        cmp -s "$file" "$extension/agx-runtime/$header" || cp "$file" "$extension/agx-runtime/"
    done
    build_mesa \
        src/asahi/agxmesh/agx-spirv \
        src/asahi/agxmesh/agx-spirv-g14x \
        src/asahi/agxmesh/agx-spirv-g15s \
        src/asahi/agxmesh/agx-spirv-m4
}
case ${1:-} in
    compiler) compile; exit ;;
    g13s) compiler=agx-spirv ;;
    g14x) compiler=agx-spirv-g14x ;;
    g15s) compiler=agx-spirv-g15s ;;
    g16s) compiler=agx-spirv-m4 ;;
    *) echo 'Usage: generate.sh compiler|g13s|g14x|g15s|g16s' >&2; exit 1 ;;
esac
: "${LLAMA:?Set LLAMA to the absolute path of the llama.cpp checkout}"
compile
exec python3 -B "$root/ggml/pack.py" "$LLAMA" "$build/src/asahi/agxmesh/$compiler" "$out/pack-$1.bin"
