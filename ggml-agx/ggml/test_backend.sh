#!/bin/sh
# backend.cpp and the real runtime on a fake render node, for the four
# targets, on any Linux host: no GPU. Usage: test_backend.sh <llama.cpp source>
# LLAMA_BUILD is the llama.cpp build (for libggml-base.so), AGX_RUNTIME the
# runtime checkout, UAPI its DRM headers (default: AGX_RUNTIME/build/uapi).
# TEST_TARGETS narrows the targets (default "BA_G13 BA_G14X BA_G15S BA_G16").
# Builds in a fresh temporary directory.
set -eu
unset AGX_RENDER_NODE  # Always use the fake node.
here=$(dirname "$(realpath "$0")")
llama=$1
: "${AGX_RUNTIME:?Set AGX_RUNTIME to the agx-runtime checkout}"
: "${LLAMA_BUILD:?Set LLAMA_BUILD to the llama.cpp build}"
uapi=${UAPI:-$AGX_RUNTIME/build/uapi}
[ -r "$uapi/asahi_drm.h" ] || {
    echo "Missing $uapi/asahi_drm.h. Set UAPI or run make -C agx-runtime fetch-uapi." >&2
    exit 1
}
[ -f "$LLAMA_BUILD/bin/libggml-base.so" ] || { echo "Missing libggml-base.so in $LLAMA_BUILD/bin" >&2; exit 1; }
tmp=$(mktemp -d "${TMPDIR:-/tmp}/ggml-agx-backend.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
warn="-Wall -Wextra -Werror"
for target in ${TEST_TARGETS:-BA_G13 BA_G14X BA_G15S BA_G16}; do
    out=$tmp/$target
    mkdir "$out"
    c="-O2 $warn -D$target -I$AGX_RUNTIME/include -I$uapi"
    cc -std=c11 $c -c "$AGX_RUNTIME/src/agx.c" -o "$out/agx.o"
    cc -std=c11 $c -c "$AGX_RUNTIME/src/runtime.c" -o "$out/runtime.o"
    node="-std=gnu11 $c -I$AGX_RUNTIME/src -I$AGX_RUNTIME/tests"
    wrap="-Wl,--wrap=ioctl -Wl,--wrap=open -Wl,--wrap=clock_gettime"
    cc $node -DNODE_PACK_MAIN "$here/test_backend_node.c" $wrap -o "$out/write-pack"
    cc $node -c "$here/test_backend_node.c" -o "$out/node.o"
    # The pack is linked in the way build-plugin.sh links the real one.
    (cd "$out" && ./write-pack pack.bin && ld -r -b binary pack.bin -o pack.o &&
        objcopy --rename-section .data=.rodata,alloc,load,readonly,data,contents pack.o)
    cxx="c++ -std=c++17 -O2 $warn -D$target -isystem $llama/ggml/include -isystem $llama/ggml/src -I$AGX_RUNTIME/include"
    # Every G14X and G15S chip is opt-in, which makes the backend run kernels
    # of the real pack at startup: the test answers for the chip instead. The
    # runtime still sees an opt-in chip, and keeps its policies off.
    chip=
    case $target in BA_G14X | BA_G15S) chip=-Dba_unvalidated=test_validated ;; esac
    $cxx -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD $chip -c "$here/backend.cpp" -o "$out/backend.o"
    $cxx -c "$here/test_backend.cpp" -o "$out/test.o"
    c++ "$out/test.o" "$out/backend.o" "$out/node.o" "$out/pack.o" "$out/runtime.o" "$out/agx.o" \
        $wrap -Wl,--wrap=ba_record_ex,--wrap=stat,--wrap=fopen \
        -L"$LLAMA_BUILD/bin" -lggml-base -Wl,-rpath,"$LLAMA_BUILD/bin" -pthread -o "$out/test-backend"
    echo "== $target: test_backend"
    TMPDIR="$out" "$out/test-backend"
done
echo "ALL PASS (backend)"
