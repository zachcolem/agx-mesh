#!/bin/sh
# SPDX-License-Identifier: MIT
# The regular tests link the fake GPU. Only the explicit GPU test links DRM.
set -eu
here=$(dirname "$(realpath "$0")")
runtime=${AGX_RUNTIME:?}
target=${GGML_AGX_TARGET:-g13s}
mode=${1:-mock}
case "$target" in
    g13s) macro=BA_G13 ;;
    g15s) [ "$mode" = mock ] || exit 2; macro=BA_G15S ;;
    g16s) macro=BA_G16 ;;
    *) exit 2 ;;
esac
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
cp "$here/../build/pack-$target.bin" pack.bin
ld -r -b binary pack.bin -o pack.o
case "$mode" in
    mock)
        cc -D"$macro" -std=c11 -O1 -Dmain=runtime_tests -I"$runtime/include" -I"$runtime/src" \
           -I"$runtime/build/uapi" -c "$runtime/tests/test-runtime.c" -o mock.o
        set -- mock.o "$runtime/build/$target/runtime.o" ;;
    gpu)
        set -- -DTEST_AGX_GPU "$runtime/build/$target/libagx-runtime.a" -lggml-cpu ;;
    *) exit 2 ;;
esac
c++ -D"$macro" -UNDEBUG -std=c++17 -O1 -Wall -Wextra -Werror -isystem "$LLAMA/ggml/include" \
    -isystem "$LLAMA/ggml/src" -I"$runtime/include" "$here/test_fusions.cpp" \
    pack.o -Wl,-z,noexecstack -L"$LLAMA_BUILD/bin" "$@" -lggml-base -pthread -o test-fusions
# Masks are cached on first use. Run each group in a fresh process.
if [ "$target" = g15s ]; then
    # Negative control only. G15S must reject the requests even if a caller
    # bypasses the launcher. Never report a GPU fusion pass for this test.
    env -i LD_LIBRARY_PATH="$LLAMA_BUILD/bin" GGML_AGX_VERIFY_FUSE=3 \
        GGML_AGX_COMM_DIRECT=1 GGML_AGX_COMM_DEFER=1 GGML_AGX_ELIDE_BARRIERS=1 \
        GGML_AGX_SHARED_GATE=1 GGML_AGX_JOIN_CDM=1 GGML_AGX_FAST_DENSE=1 ./test-fusions chip-off
    echo "PASS g15s unfused fallback and host staging (mock)"
    exit
fi
set --
if [ "$target" = g13s ]; then
    set -- GGML_AGX_Q8_PAIR=1 GGML_AGX_Q8_VERIFY=1 GGML_AGX_VF3_Q8=uk4f4 \
        GGML_AGX_EXPERT_GU=pf32 GGML_AGX_Q8_GU=uk2f32 \
        GGML_AGX_GDN_DIRECT=1 GGML_AGX_RMS_MUL=1
fi
for group in 1 2 3; do
    env -i LD_LIBRARY_PATH="$LLAMA_BUILD/bin" GGML_CPU_DISABLE_FUSION=1 GGML_AGX_VERIFY_FUSE=$group \
        GGML_AGX_PREFILL_HC=1 GGML_AGX_PREFILL_SHARED=1 GGML_AGX_WEIGHTED8=1 \
        GGML_AGX_FAST_SEL=1 GGML_AGX_SHARED_GATE=1 "$@" ./test-fusions "$group"
done
env -i LD_LIBRARY_PATH="$LLAMA_BUILD/bin" GGML_CPU_DISABLE_FUSION=1 GGML_AGX_VERIFY_FUSE=1 \
    GGML_AGX_SHARED_GATE=0 ./test-fusions gate-off
env -i LD_LIBRARY_PATH="$LLAMA_BUILD/bin" GGML_AGX_VERIFY_FUSE=chain,router ./test-fusions subset
env -i LD_LIBRARY_PATH="$LLAMA_BUILD/bin" GGML_AGX_VERIFY_FUSE=1 GGML_AGX_VERIFY_FUSE2=1 \
    GGML_AGX_VERIFY_FUSE3=1 ./test-fusions qwen4
env -i LD_LIBRARY_PATH="$LLAMA_BUILD/bin" GGML_AGX_VERIFY_FUSE=1 GGML_AGX_DISABLE_FUSIONS=1 ./test-fusions flag-off
if [ "$mode" = mock ]; then
    env -i LD_LIBRARY_PATH="$LLAMA_BUILD/bin" ./test-fusions dense-off
    env -i LD_LIBRARY_PATH="$LLAMA_BUILD/bin" GGML_AGX_FAST_DENSE=1 ./test-fusions dense-on
    env -i LD_LIBRARY_PATH="$LLAMA_BUILD/bin" GGML_AGX_FAST_DENSE=1 GGML_AGX_VERIFY_FUSE=1 ./test-fusions chip-off
    echo "PASS $target dense kernel selection and fallback (mock)"
fi
echo "PASS $target fusion tests ($mode)"
