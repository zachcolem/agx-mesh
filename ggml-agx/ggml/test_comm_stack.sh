#!/bin/sh
# Two ranks with the real backend.cpp, comm_direct.cpp, runtime.c and agx.c on
# fake render nodes whose GPU runs, on any Linux host: no GPU, no tb_xdma.
# Usage: test_comm_stack.sh <llama.cpp source> [plain|asan|tsan|all] [case filter]
# LLAMA_BUILD is the llama.cpp build (for libggml-base.so), AGX_RUNTIME the
# runtime checkout, UAPI its DRM headers (default: AGX_RUNTIME/build/uapi).
# TEST_TOKENS sets the length of a case. Builds in a fresh temporary directory.
set -eu
unset AGX_RENDER_NODE  # Always use the fake node.
here=$(dirname "$(realpath "$0")")
llama=$1 what=${2:-plain} filter=${3:-}
: "${AGX_RUNTIME:?Set AGX_RUNTIME to the agx-runtime checkout}"
: "${BOLTLINK:?Set BOLTLINK to the BoltLink checkout}"
: "${LLAMA_BUILD:?Set LLAMA_BUILD to the llama.cpp build}"
uapi=${UAPI:-$AGX_RUNTIME/build/uapi}
[ -r "$uapi/asahi_drm.h" ] || {
    echo "Missing $uapi/asahi_drm.h. Set UAPI or run make -C agx-runtime fetch-uapi." >&2
    exit 1
}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/ggml-agx-stack.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
src=${SOURCE_DIR:-$here}

run() { # name, compiler flags
    out=$tmp/$1
    mkdir "$out"
    c="-O2 -g -Wall -Wextra -Werror $2 -DBA_G13 -I$AGX_RUNTIME/include -I$uapi"
    wrap="-Wl,--wrap=ioctl -Wl,--wrap=open -Wl,--wrap=clock_gettime -Wl,--wrap=mmap"
    cc -std=c11 $c -c "$AGX_RUNTIME/src/agx.c" -o "$out/agx.o"
    cc -std=c11 $c -c "$AGX_RUNTIME/src/runtime.c" -o "$out/runtime.o"
    node="-std=gnu11 $c -I$AGX_RUNTIME/src -I$AGX_RUNTIME/tests"
    cc $node -DNODE_PACK_MAIN "$here/test_comm_stack_node.c" $wrap -lpthread -o "$out/write-pack"
    cc $node -c "$here/test_comm_stack_node.c" -o "$out/node.o"
    (cd "$out" && ./write-pack pack.bin && ld -r -b binary pack.bin -o pack.o &&
        objcopy --rename-section .data=.rodata,alloc,load,readonly,data,contents pack.o)
    cxx="c++ -std=c++17 $c -isystem $llama/ggml/include -isystem $llama/ggml/src -I$BOLTLINK/include -I$BOLTLINK/lib"
    $cxx -c "$src/comm_direct.cpp" -o "$out/direct.o"
    $cxx -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD -I"$src" -c "$here/test_comm_stack.cpp" -o "$out/test.o"
    c++ $2 "$out/test.o" "$out/direct.o" "$out/node.o" "$out/pack.o" "$out/runtime.o" "$out/agx.o" $wrap \
        -L"$LLAMA_BUILD/bin" -lggml-base -Wl,-rpath,"$LLAMA_BUILD/bin" -pthread -o "$out/test-comm-stack"
    echo "== $1: test_comm_stack"
    TMPDIR="$out" "$out/test-comm-stack" ${filter:+"$filter"}
}

case $what in plain | asan | tsan | all) ;; *) echo "Unknown test mode '$what'" >&2; exit 1 ;; esac
case $what in plain | all) run plain "" ;; esac
case $what in asan | all)
    # libggml-base keeps its registries until exit, and a rank ends without closing the device.
    ASAN_OPTIONS=${ASAN_OPTIONS:+$ASAN_OPTIONS:}detect_leaks=0:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        run asan "-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
    ;;
esac
case $what in tsan | all)
    TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1 run tsan "-fsanitize=thread -fno-omit-frame-pointer -Wno-tsan"
    ;;
esac
echo "ALL PASS (stack, $what)"
