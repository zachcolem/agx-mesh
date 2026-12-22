#!/bin/sh
# SPDX-License-Identifier: MIT
# Rebuild native.h, native_g14x.h and native_m4.h with the pinned Mesa compiler. Writes only below the output directory.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
rev=${1:?usage: generate.sh MESA_REVISION OUTPUT_DIRECTORY}
out=${2:?usage: generate.sh MESA_REVISION OUTPUT_DIRECTORY}
mkdir -p "$out"
out=$(CDPATH= cd -- "$out" && pwd)
src=$out/mesa-$rev
build=$out/mesa-build
archive=$out/mesa-$rev.tar.gz
if ! test -f "$archive"; then
    curl -fLsS --retry 2 "https://codeload.github.com/omacom/mesa/tar.gz/$rev" -o "$archive.tmp"
    mv "$archive.tmp" "$archive"
fi
echo "b5d4b965953061eed1874d79b5250dc059ad8b63697c3fcfe6759e1069bb1bae  $archive" | sha256sum -c -
if ! test -f "$src/.agx-runtime"; then
    rm -rf "$src"
    tar -xzf "$archive" -C "$out"
    mkdir -p "$src/src/asahi/agx-runtime"
    printf "\nsubdir('agx-runtime')\n" >> "$src/src/asahi/meson.build"
    touch "$src/.agx-runtime"
fi
for f in "$root"/generator/*.[ch] "$root/generator/meson.build" "$root/include/agx-runtime/layout.h"; do
    dest=$src/src/asahi/agx-runtime/${f##*/}
    cmp -s "$f" "$dest" || cp "$f" "$dest"
done
if ! test -f "$build/build.ninja"; then
    meson setup "$build" "$src" --buildtype=plain -Doptimization=1 \
        -Dgallium-drivers=asahi -Dvulkan-drivers= -Dplatforms= -Dglx=disabled \
        -Degl=disabled -Dgbm=disabled -Dgles1=disabled -Dgles2=disabled \
        -Dopengl=false -Dglvnd=disabled -Dbuild-tests=false \
        -Dvideo-codecs= -Dgallium-va=disabled -Dvalgrind=disabled \
        -Dlibunwind=disabled -Ddraw-use-llvm=false
fi
ninja -C "$build" -j"${JOBS:-2}" src/asahi/agx-runtime/agx-native-gen
gen=$build/src/asahi/agx-runtime/agx-native-gen
"$gen" g13x > "$out/native.h" 2> "$out/native.txt" || { cat "$out/native.txt" >&2; exit 1; }
"$gen" g14x > "$out/native_g14x.h" 2> "$out/native_g14x.txt" || { cat "$out/native_g14x.txt" >&2; exit 1; }
"$gen" t6040 > "$out/native_m4.h" 2> "$out/native_m4.txt" || { cat "$out/native_m4.txt" >&2; exit 1; }
