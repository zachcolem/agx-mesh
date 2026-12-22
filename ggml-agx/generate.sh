#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
: "${AGX_RUNTIME:?Set AGX_RUNTIME to the absolute path of the agx-runtime checkout}"
case $AGX_RUNTIME in /*) ;; *) echo 'AGX_RUNTIME must be absolute' >&2; exit 1 ;; esac
out=$root/build
rev=b55088aa4ee3004f99764d6f066a40623d61b243
src=$out/mesa-$rev
archive=$out/mesa-$rev.tar.gz
build=$out/mesa-build
extension=$src/src/asahi/agxmesh

compile() {
    for header in abi.h layout.h; do
        test -f "$AGX_RUNTIME/include/agx-runtime/$header"
    done
    mkdir -p "$out"
    if ! test -f "$archive"; then
        curl -fLsS --retry 2 "https://codeload.github.com/omacom/mesa/tar.gz/$rev" -o "$archive.tmp"
        mv "$archive.tmp" "$archive"
    fi
    printf '%s  %s\n' b5d4b965953061eed1874d79b5250dc059ad8b63697c3fcfe6759e1069bb1bae "$archive" | sha256sum -c -
    if ! test -d "$src"; then
        tar -xzf "$archive" -C "$out"
    fi
    mkdir -p "$extension"
    if ! grep -Fxq "subdir('agxmesh')" "$src/src/asahi/meson.build"; then
        printf "\nsubdir('agxmesh')\n" >> "$src/src/asahi/meson.build"
    fi
    mkdir -p "$extension/agx-runtime"
    for f in "$root/meson.build" "$root/ggml/compile.c" "$root/ggml/compile16.h"; do
        cmp -s "$f" "$extension/${f##*/}" || cp "$f" "$extension/"
    done
    for header in abi.h layout.h; do
        file=$AGX_RUNTIME/include/agx-runtime/$header
        cmp -s "$file" "$extension/agx-runtime/$header" || cp "$file" "$extension/agx-runtime/"
    done
    if ! test -f "$build/build.ninja"; then
        meson setup "$build" "$src" --buildtype=plain -Doptimization=1 \
            -Dgallium-drivers=asahi -Dvulkan-drivers= -Dplatforms= -Dglx=disabled \
            -Degl=disabled -Dgbm=disabled -Dgles1=disabled -Dgles2=disabled \
            -Dopengl=false -Dglvnd=disabled -Dbuild-tests=false \
            -Dvideo-codecs= -Dgallium-va=disabled -Dvalgrind=disabled \
            -Dlibunwind=disabled -Ddraw-use-llvm=false
    fi
    ninja -C "$build" -j"${JOBS:-2}" \
        src/asahi/agxmesh/agx-spirv \
        src/asahi/agxmesh/agx-spirv-g14x \
        src/asahi/agxmesh/agx-spirv-m4
}
case ${1:-} in
    compiler) compile; exit ;;
    g13s) compiler=agx-spirv ;;
    g14x) compiler=agx-spirv-g14x ;;
    g16s) compiler=agx-spirv-m4 ;;
    *) echo 'Usage: generate.sh compiler|g13s|g14x|g16s' >&2; exit 1 ;;
esac
: "${LLAMA:?Set LLAMA to the absolute path of the llama.cpp checkout}"
compile
exec python3 -B "$root/ggml/pack.py" "$LLAMA" "$build/src/asahi/agxmesh/$compiler" "$out/pack-$1.bin"
