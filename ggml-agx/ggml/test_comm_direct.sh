#!/bin/sh
# Offline tests of the ggml-agx communicators on any Linux host: no GPU, no
# tb_xdma. Usage: test_comm_direct.sh <llama.cpp source> [plain|asan|tsan|all]
# Builds in a fresh temporary directory. BD_TEST_SCALE=<percent> sizes the
# stress cases (default 100; the tsan run uses 30 unless set).
# BD_TEST_JOB_MS=<ms> is how long the mock backend of the GPU-direct suite
# waits for a job (default 10000, the real one waits 2000; the tsan run uses
# 20000 unless set: its mock GPU idles several times slower). Raise it on a
# loaded machine if a start fails with "the backend refused deferred submission".
# BD_TEST_IDLE_X=<n> slows the mock GPU's wait n times (default 1; the tsan
# run is not changed by it). On a loaded machine the plain and asan runs
# fail without it in cases that have nothing wrong: the mock GPU's wait
# budgets last milliseconds, less than a host thread can be off the CPU.
# Use it together with BD_TEST_JOB_MS, e.g. 16 and 20000.
set -eu
here=$(dirname "$(realpath "$0")")
llama=$1
what=${2:-all}
: "${AGX_RUNTIME:?Set AGX_RUNTIME to the agx-runtime checkout}"
: "${BOLTLINK:?Set BOLTLINK to the BoltLink checkout}"
case $what in
    plain|asan|tsan|all) ;;
    *) echo "Unknown test mode '$what'" >&2; exit 1 ;;
esac
tmp=$(mktemp -d "${TMPDIR:-/tmp}/ggml-agx-comm.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
compile_cpp() {
    c++ -std=c++17 -O2 -g -isystem "$llama/ggml/include" -isystem "$llama/ggml/src" \
        -I"$AGX_RUNTIME/include" -I"$BOLTLINK/include" -I"$BOLTLINK/lib" "$@"
}
warn="-Wall -Wextra -Werror"

run() { # name, compiler flags
    name=$1
    flags=$2
    # The host's looks at a transmit slot against their word-by-word definition, and the other host piece of
    # the fast chained mode (comm_fast.h).
    compile_cpp $flags $warn "$here/test_comm_fast.cpp" -lpthread -o "$tmp/$name-fast"
    echo "== $name: test_comm_fast"
    "$tmp/$name-fast"
    cc -std=gnu11 -O2 -g $flags -DTB_XDMA_FAKE -I"$BOLTLINK/include" -c "$BOLTLINK/lib/libtbxdma.c" -o "$tmp/$name-tbx.o"
    compile_cpp $flags $warn -c "$here/comm_direct.cpp" -o "$tmp/$name-direct.o"
    compile_cpp $flags -DTB_XDMA_FAKE -c "$here/comm.cpp" -o "$tmp/$name-comm.o"
    # The GPU-direct suite: comm_direct.cpp under comm.cpp, mock backend, fake link.
    compile_cpp $flags $warn "$here/test_comm_direct_mock.cpp" "$tmp/$name-direct.o" \
        "$tmp/$name-comm.o" "$tmp/$name-tbx.o" -lpthread -o "$tmp/$name-direct"
    echo "== $name: test_comm_direct_mock"
    "$tmp/$name-direct"
    # The host-staged suite still passes: without the strong hooks, with its
    # own mock hooks, and with comm_direct.cpp linked in but not selected.
    compile_cpp $flags -DTB_XDMA_FAKE "$here/test_comm_mock.cpp" "$tmp/$name-comm.o" \
        "$tmp/$name-tbx.o" -lpthread -o "$tmp/$name-host"
    compile_cpp $flags -DTB_XDMA_FAKE -DTEST_DIRECT_HOOKS "$here/test_comm_mock.cpp" \
        "$tmp/$name-comm.o" "$tmp/$name-tbx.o" -lpthread -o "$tmp/$name-host-hooks"
    compile_cpp $flags -DTB_XDMA_FAKE "$here/test_comm_mock.cpp" "$here/test_comm_direct_stubs.cpp" \
        "$tmp/$name-comm.o" "$tmp/$name-direct.o" "$tmp/$name-tbx.o" -lpthread -o "$tmp/$name-host-linked"
    for t in host host-hooks host-linked; do
        echo "== $name: test_comm_mock ($t)"
        "$tmp/$name-$t"
    done
}

case $what in plain | all) run plain "" ;; esac
case $what in asan | all)
    # Options the caller has set stay in front (verify_asan_link_order=0, when something is preloaded).
    ASAN_OPTIONS=${ASAN_OPTIONS:+$ASAN_OPTIONS:}detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        run asan "-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
    ;;
esac
case $what in tsan | all)
    BD_TEST_SCALE=${BD_TEST_SCALE:-30} BD_TEST_JOB_MS=${BD_TEST_JOB_MS:-20000} \
        TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1 \
        run tsan "-fsanitize=thread -fno-omit-frame-pointer -Wno-tsan"
    ;;
esac
echo "ALL PASS ($what)"
