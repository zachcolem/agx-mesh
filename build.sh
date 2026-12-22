#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
base=${MESH_ROOT:-$(dirname "$here")}
export LLAMA="$base/llama.cpp" BOLTLINK="$base/boltlink" AGX_RUNTIME="$here/agx-runtime"
export LLAMA_BUILD="$here/build/llama"
plugin=$here/ggml-agx
export JOBS=${JOBS:-2}
target=${2:-g13s}
targets=$(sed -n 's/^TARGET(\([a-z0-9]*\),.*/\1/p' "$AGX_RUNTIME/chips.def" | paste -sd' ' -)
[[ " $targets " = *" $target "* ]] || { echo "Expected one of: $targets" >&2; exit 2; }
[[ "$base" = /* && "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "Use an absolute MESH_ROOT and positive JOBS" >&2; exit 2; }
export GGML_AGX_TARGET="$target" GGML_AGX_COMM=1
pack_path="$plugin/build/pack-$target.bin"
plugin_out="$here/build/$target"
# The runtime Makefile also uses OUT, but as the root of its own build tree.
unset OUT UAPI PACK GGML_AGX_PACK_BASE GGML_BACKEND_PATH
verify() {
    while read -r name revision; do
        [[ -n "$name" ]] || continue
        dir="$base/$name"
        [[ -e "$dir/.git" ]] || { echo "Missing Git checkout $dir" >&2; return 1; }
        [[ "$(git -C "$dir" rev-parse HEAD)" = "$revision" ]] ||
            { echo "Expected $name at $revision" >&2; return 1; }
        git -C "$dir" diff --quiet HEAD -- || { echo "Modified sources in $name" >&2; return 1; }
        printf '%s %s\n' "$name" "$revision"
    done < components.lock
}
tools() {
    cmake -S "$LLAMA" -B "$LLAMA_BUILD" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON \
        -DGGML_RPC=ON -DGGML_RPC_RDMA=OFF -DGGML_NATIVE=OFF -DGGML_VULKAN=OFF \
        -DGGML_METAL=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
    cmake --build "$LLAMA_BUILD" --parallel "$JOBS" --target ggml-base ggml-cpu \
        ggml-rpc ggml-rpc-server llama-server llama-bench test-sampling
    c++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$LLAMA/ggml/include" check-rms.cpp \
        -L"$LLAMA_BUILD/bin" -lggml -lggml-base -o "$LLAMA_BUILD/bin/check-rms"
    LD_LIBRARY_PATH="$LLAMA_BUILD/bin" "$LLAMA_BUILD/bin/check-rms" CPU
}
runtime() {
    make -C "$AGX_RUNTIME" fetch-uapi
    make -C "$AGX_RUNTIME" -j"$JOBS" TARGET="$target" check
    make -C "$BOLTLINK" -j"$JOBS" all test
}
pack() (
    cd "$plugin"
    if [[ "$target" = g13s ]]; then
        export GGML_AGX_WEIGHTED8=1 GGML_AGX_PREFILL_HC=1 GGML_AGX_PREFILL_SHARED=1
        export GGML_AGX_VERIFY_FUSE=1 GGML_AGX_FAST_SEL=1 GGML_AGX_Q8_U1=1
        export GGML_AGX_MM_TILES='kq:128:64:32:32:16:k kqw:256:64:64:32:16:k'
        export GGML_AGX_VERIFY_FUSE2=1 GGML_AGX_VERIFY_FUSE3=1 GGML_AGX_REGCMAT=1
        export GGML_AGX_Q8OCC=1 GGML_AGX_Q8OCC2=1 GGML_AGX_Q8OCC3=1
    fi
    ./generate.sh "$target"
)
link_plugin() {
    python3 check_pack.py "$target" "$pack_path"
    OUT="$plugin_out" PACK="$pack_path" "$plugin/build-plugin.sh"
    LD_LIBRARY_PATH="$LLAMA_BUILD/bin" python3 - "$plugin_out/libggml-agx.so" <<'PY'
import ctypes, sys
module = ctypes.CDLL(sys.argv[1])
module.ggml_backend_init.restype = ctypes.c_void_p
if not module.ggml_backend_init():
    raise SystemExit("Backend registration failed")
print("Registered", sys.argv[1])
PY
    sha256sum "$pack_path" "$plugin_out/libggml-agx.so"
    write_buildinfo
}
repo_rev() {
    local dir=$1
    if [[ -e "$dir/.git" ]] && command -v git >/dev/null 2>&1; then
        local rev
        rev=$(git -C "$dir" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
        if [[ "$rev" != unknown ]] && ! git -C "$dir" diff --quiet HEAD -- 2>/dev/null; then
            rev="${rev}-dirty"
        fi
        printf '%s\n' "$rev"
    else
        printf 'unknown\n'
    fi
}
tool_ver() {
    local cmd=$1; shift
    if command -v "$cmd" >/dev/null 2>&1; then
        local line
        line=$("$cmd" "$@" 2>&1 | awk 'NF { print; exit }' || true)
        printf '%s\n' "${line:-unknown}"
    else
        printf 'unknown\n'
    fi
}
file_sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}
write_buildinfo() {
    local out="$plugin_out/BUILDINFO" mesa_rev=unknown llvm_ver=unknown
    if [[ -f "$plugin/generate.sh" ]]; then
        mesa_rev=$(awk -F= '/^rev=/{print $2; exit}' "$plugin/generate.sh")
        mesa_rev=${mesa_rev:-unknown}
    fi
    llvm_ver=$(tool_ver llvm-config --version)
    if [[ "$llvm_ver" = unknown ]]; then
        llvm_ver=$(tool_ver clang --version)
    fi
    mkdir -p "$plugin_out"
    {
        printf 'target=%s\n' "$target"
        printf 'built_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        printf 'agx_mesh=%s\n' "$(repo_rev "$here")"
        printf 'boltlink=%s\n' "$(repo_rev "$BOLTLINK")"
        printf 'llama_cpp=%s\n' "$(repo_rev "$LLAMA")"
        printf 'mesa_rev=%s\n' "$mesa_rev"
        printf 'glslc=%s\n' "$(tool_ver glslc --version)"
        printf 'llvm=%s\n' "$llvm_ver"
        printf 'gcc=%s\n' "$(tool_ver gcc --version)"
        printf 'cxx=%s\n' "$(tool_ver c++ --version)"
        printf 'pack_sha256=%s\n' "$(file_sha256 "$pack_path")"
        printf 'plugin_sha256=%s\n' "$(file_sha256 "$plugin_out/libggml-agx.so")"
    } > "$out"
}
check() {
    python3 -B -m unittest
    ctest --test-dir "$LLAMA_BUILD" --output-on-failure -R '^test-sampling$'
    if [[ -n ${SMOKE_MODEL:-} ]]; then
        python3 cpu_smoke.py "$SMOKE_MODEL" "$LLAMA_BUILD/bin"
    fi
    make -C "$BOLTLINK" sim-quick
    make -C "$plugin" test
}
case ${1:-all} in
    verify) verify ;;
    tools) tools ;;
    runtime) runtime ;;
    pack) pack ;;
    plugin) link_plugin ;;
    module) make -C "$BOLTLINK" module ;;
    buildinfo) write_buildinfo ;;
    check) check ;;
    all) verify; tools; runtime; pack; link_plugin; check ;;
    *) echo "Usage: ./build.sh [verify|tools|runtime|pack|plugin|module|check|all] [${targets// /|}]" >&2; exit 2 ;;
esac
