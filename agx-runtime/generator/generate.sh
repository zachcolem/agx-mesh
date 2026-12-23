#!/bin/sh
# SPDX-License-Identifier: MIT
# Rebuild the native programs with the pinned Mesa compiler. Writes only below the output directory.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
AGX_RUNTIME=$root
. "$AGX_RUNTIME/mesa.sh"
# Older callers pass the revision first. Accept it only if it agrees with
# the lock, before creating an output directory or downloading anything.
if [ "$#" -eq 2 ]; then
    read_mesa_pin
    [ "$1" = "$mesa_rev" ] || { echo "Expected Mesa $mesa_rev from mesa.lock" >&2; exit 1; }
    shift
fi
[ "$#" -eq 1 ] || { echo 'Usage: generate.sh OUTPUT_DIRECTORY' >&2; exit 2; }
out=${1:?usage: generate.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
out=$(CDPATH= cd -- "$out" && pwd)
prepare_mesa "$out" agx-runtime
for f in "$root"/generator/*.[ch] "$root/generator/meson.build" "$root/include/agx-runtime/layout.h"; do
    dest=$extension/${f##*/}
    cmp -s "$f" "$dest" || cp "$f" "$dest"
done
build_mesa src/asahi/agx-runtime/agx-native-gen
gen=$build/src/asahi/agx-runtime/agx-native-gen
"$gen" g13x > "$out/native.h" 2> "$out/native.txt" || { cat "$out/native.txt" >&2; exit 1; }
"$gen" g14x > "$out/native_g14x.h" 2> "$out/native_g14x.txt" || { cat "$out/native_g14x.txt" >&2; exit 1; }
"$gen" t6030 > "$out/native_g15s.h" 2> "$out/native_g15s.txt" || { cat "$out/native_g15s.txt" >&2; exit 1; }
"$gen" t6040 > "$out/native_m4.h" 2> "$out/native_m4.txt" || { cat "$out/native_m4.txt" >&2; exit 1; }
