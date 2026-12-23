#!/bin/sh
# SPDX-License-Identifier: MIT
# The regular tests link the fake GPU. Only the explicit GPU test links DRM.
set -eu
here=$(dirname "$(realpath "$0")")
runtime=${AGX_RUNTIME:?}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
cp "$here/../build/pack-g13s.bin" pack.bin
ld -r -b binary pack.bin -o pack.o
case ${1:-mock} in
    mock)
        cc -DBA_G13 -std=c11 -O1 -Dmain=runtime_tests -I"$runtime/include" -I"$runtime/src" \
           -I"$runtime/build/uapi" -c "$runtime/tests/test-runtime.c" -o mock.o
        set -- mock.o "$runtime/build/g13s/runtime.o" ;;
    gpu)
        set -- -DTEST_AGX_GPU "$runtime/build/g13s/libagx-runtime.a" -lggml-cpu ;;
    *) exit 2 ;;
esac
c++ -DBA_G13 -UNDEBUG -std=c++17 -O1 -Wall -Wextra -Werror -isystem "$LLAMA/ggml/include" \
    -isystem "$LLAMA/ggml/src" -I"$runtime/include" "$here/test_fusions.cpp" \
    pack.o -Wl,-z,noexecstack -L"$LLAMA_BUILD/bin" "$@" -lggml-base -pthread -o test-fusions
# Masks are cached on first use. Run each group in a fresh process.
for group in 1 2 3; do
    env -i LD_LIBRARY_PATH="$LLAMA_BUILD/bin" GGML_CPU_DISABLE_FUSION=1 GGML_AGX_VERIFY_FUSE=$group \
        GGML_AGX_Q8_PAIR=1 GGML_AGX_Q8_VERIFY=1 GGML_AGX_VF3_Q8=uk4f4 \
        GGML_AGX_EXPERT_GU=pf32 GGML_AGX_Q8_GU=uk2f32 GGML_AGX_SHARED_GATE=1 \
        GGML_AGX_PREFILL_HC=1 GGML_AGX_PREFILL_SHARED=1 GGML_AGX_WEIGHTED8=1 \
        GGML_AGX_GDN_DIRECT=1 GGML_AGX_RMS_MUL=1 ./test-fusions "$group"
done
env -i LD_LIBRARY_PATH="$LLAMA_BUILD/bin" GGML_AGX_VERIFY_FUSE=chain,router ./test-fusions subset
env -i LD_LIBRARY_PATH="$LLAMA_BUILD/bin" GGML_AGX_VERIFY_FUSE=1 GGML_AGX_VERIFY_FUSE2=1 \
    GGML_AGX_VERIFY_FUSE3=1 ./test-fusions qwen4
echo 'PASS g13s fusion tests'
