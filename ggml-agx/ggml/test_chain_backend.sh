#!/bin/sh
# Chained packets in backend.cpp and runtime.c, against a fake GPU.
# Usage: test_chain_backend.sh <llama.cpp source> <llama.cpp build> <drm-uapi headers> [g13s|g14x|g15s|g16s]
# To compare two trees, TEST_ARGS=trace prints every submission of a fixed run. BACKEND_DIR names the other
# tree's ggml directory (and AGX_RUNTIME its runtime); TEST_DEFS=-DTRACE_ONLY leaves out what it may not have.
set -eu
here=$(dirname "$(realpath "$0")")
llama=$1 build=$2 uapi=$3 target=${4:-g13s}
: "${AGX_RUNTIME:?Set AGX_RUNTIME to the agx-runtime checkout}"
case $target in g13s) def=-DBA_G13 ;; g14x) def=-DBA_G14X ;; g15s) def=-DBA_G15S ;; g16s) def=-DBA_G16 ;; *) exit 2 ;; esac
tmp=$(mktemp -d "${TMPDIR:-/tmp}/ggml-agx-chain.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/pack.c" <<'EOF'
// A pack of kernels that only have a name: 32 bytes of it, the launch record, 8 bytes of code.
#include <agx-runtime/runtime.h>
#include <string.h>
#include <stdio.h>
int main(void)
{
    static const char *const names[] = {"layer", "comm_copy", "comm_mark", "comm_wait", "comm_add", "comm_wait_f"};
    for (unsigned i = 0; i < sizeof(names) / sizeof(*names); ++i) {
        char name[32] = {0};
        strcpy(name, names[i]);
        struct ba_kernel k = {.magic = BA_MAGIC, .code_size = 8, .mask = 1, .launch_words = BA_DISPATCH_WORDS,
                              .end_words = {0x40000000u}};
        k.launch[BA_LOCAL_WORD] = 32;
        k.launch[BA_LOCAL_WORD + 1] = k.launch[BA_LOCAL_WORD + 2] = 1;
        k.launch[BA_DISPATCH_WORDS - 1] = 0x600fffffu;
#ifdef BA_AGX3
        k.code_patch = i * 128;
        k.launch[2] = (uint32_t)(BA_GRID_VA >> 6);
#ifdef BA_G15S
        // An M3 Pro kernel carries both of its compute launches and a narrower barrier.
        k.launch[0] = 0x2007b;
        k.launch[1] = (uint32_t)(BA_GRID_VA >> 32) << 16;
        k.launch[3] = 0x40;
        k.launch[BA_DISPATCH_WORDS - 1] = 0x600215feu;
        k.hal200_prefix[0] = k.launch[0];
        k.hal200_prefix[1] = (uint32_t)(BA_GRID_VA >> 38) << 22;
        k.hal200_prefix[2] = k.launch[2];
        k.hal200_prefix[3] = 0x40000000u | (uint32_t)(BA_GRID_VA >> 40);
        k.launch_1d = k.launch[0] & ~0xe0000u;
#endif
#else
        const uint32_t entry = BA_PROGRAM_VA - USC_BASE;
        k.code_patch = 18;
        k.launch[1] = BA_GRID_VA - USC_BASE;
#ifdef BA_G14X
        k.launch[3] = 0x40000000u;
#endif
        memcpy(k.usc + k.code_patch, &entry, 4);
#endif
        fwrite(name, 32, 1, stdout);
        fwrite(&k, sizeof(k), 1, stdout);
        fwrite("shader.", 8, 1, stdout);
    }
    return 0;
}
EOF
cc -std=c11 $def -I"$AGX_RUNTIME/include" "$tmp/pack.c" -o "$tmp/pack"
"$tmp/pack" > "$tmp/pack.bin"
(cd "$tmp" && ld -r -b binary -z noexecstack pack.bin -o pack.o)
rt="cc -std=c11 -O2 -g -Wall -Wextra -Werror $def -I$AGX_RUNTIME/include -I$AGX_RUNTIME/src -I$uapi ${TEST_FLAGS:-}"
$rt -UNDEBUG -DBA_RETIRE_TEST -c "$AGX_RUNTIME/tests/test-runtime.c" -o "$tmp/agx.o"
$rt -c "$AGX_RUNTIME/src/runtime.c" -o "$tmp/runtime.o"
# A copy of the test, so that its #include "backend.cpp" finds the one of BACKEND_DIR and not its neighbour.
cp "$here/test_chain_backend.cpp" "$tmp/"
c++ -std=c++17 -O2 -g $def ${TEST_FLAGS:-} ${TEST_DEFS:-} -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD \
    -isystem "$llama/ggml/include" -isystem "$llama/ggml/src" -I"${BACKEND_DIR:-$here}" -I"$AGX_RUNTIME/include" \
    "$tmp/test_chain_backend.cpp" "$tmp/agx.o" "$tmp/runtime.o" "$tmp/pack.o" -L"$build/bin" -lggml-base -lpthread \
    -Wl,--wrap=agx_enqueue,--wrap=agx_enqueue_many -o "$tmp/test"
LD_LIBRARY_PATH="$build/bin:${LD_LIBRARY_PATH:-}" "$tmp/test" ${TEST_ARGS:-}
