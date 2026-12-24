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
if [[ ${1:-} = test-fusions-gpu ]]; then
    target=$(python3 -B - "${2:-auto}" <<'PY'
import platform, sys
import mesh

if sys.platform != "linux" or platform.machine() != "aarch64":
    sys.exit("GPU fusion tests require an M1 Pro or M4 Pro running Linux")
try:
    chip = mesh.detect_chip()
except (OSError, ValueError) as error:
    sys.exit(str(error))
if not chip or not chip.enabled("FUSIONS"):
    sys.exit("GPU fusion tests require a chip with fusions enabled")
if sys.argv[1] not in ("auto", chip.target):
    sys.exit(f"Detected {chip.name}. Run ./build.sh test-fusions-gpu {chip.target}")
print(chip.target)
PY
    )
fi
targets=$(sed -n 's/^TARGET(\([a-z0-9]*\),.*/\1/p' "$AGX_RUNTIME/chips.def" | paste -sd' ' -)
[[ " $targets " = *" $target "* ]] || { echo "Expected one of: $targets" >&2; exit 2; }
[[ "$base" = /* && "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "Use an absolute MESH_ROOT and positive JOBS" >&2; exit 2; }
export GGML_AGX_TARGET="$target" GGML_AGX_COMM=1
pack_path="$plugin/build/pack-$target.bin"
plugin_out="$here/build/$target"
# The runtime Makefile also uses OUT, but as the root of its own build tree.
unset OUT UAPI PACK GGML_AGX_PACK_BASE GGML_BACKEND_PATH
. "$AGX_RUNTIME/mesa.sh"
verify() {
    read_mesa_pin
    printf 'mesa %s\n' "$mesa_rev"
    local name revision dir actual cache source
    for cache in "$plugin/build" "$AGX_RUNTIME/build/native"; do
        source="$cache/mesa-$mesa_rev"
        if [[ -f "$source.tar.gz" ]]; then
            check_mesa_archive "$source.tar.gz"
        fi
        if [[ -d "$source" ]]; then
            check_uapi "$source/include/drm-uapi"
        fi
    done
    # The full build refreshes this cache in runtime() before using it.
    if [[ ${1:-} != refresh && -d "$AGX_RUNTIME/build/uapi" ]]; then
        check_uapi "$AGX_RUNTIME/build/uapi" ||
            { echo "Refresh driver headers with make -C agx-runtime fetch-uapi" >&2; return 1; }
    fi
    for name in boltlink llama.cpp; do
        revision=$(awk -v name="$name" '$1 == name && NF == 2 {print $2}' components.lock)
        [[ "$revision" =~ ^[0-9a-f]{40}$ ]] ||
            { echo "Expected one $name revision in components.lock" >&2; return 1; }
        dir="$base/$name"
        [[ -e "$dir/.git" ]] || { echo "Missing Git checkout $dir" >&2; return 1; }
        actual=$(git -C "$dir" rev-parse HEAD)
        [[ "$actual" = "$revision" ]] ||
            { echo "Expected $name at $revision, found $actual" >&2; return 1; }
        git -C "$dir" diff --quiet HEAD -- || { echo "Modified sources in $name" >&2; return 1; }
        printf '%s %s\n' "$name" "$revision"
    done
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
# Keep a previously built pack from being attributed to a newer toolchain.
pack_algorithms() {
    (cd "$here" && python3 -B -c 'import chip_caps; print(*chip_caps.ALGORITHMS)')
}
pack_inputs() {
    pack_algorithms
    file_sha256 "$AGX_RUNTIME/mesa.lock"
    file_sha256 "$AGX_RUNTIME/uapi.sha256"
    file_sha256 "$pack_path"
}
check_pack_inputs() {
    read_mesa_pin
    [[ -s "$pack_path" ]] && cmp -s "$pack_path.sha256" <(pack_inputs) ||
        { echo "Missing or stale kernel pack. Run ./build.sh pack $target" >&2; return 1; }
}
pack() (
    # All packs include the general algorithms. The chip table controls use.
    # Keep chip-specific tile and occupancy variants separate.
    algorithms=$(pack_algorithms)
    for flag in $algorithms; do export "GGML_AGX_$flag=1"; done
    cd "$plugin"
    if [[ "$target" = g13s ]]; then
        export GGML_AGX_Q8_U1=1
        export GGML_AGX_MM_TILES='kq:128:64:32:32:16:k kqw:256:64:64:32:16:k'
        export GGML_AGX_REGCMAT=1
        export GGML_AGX_Q8OCC=1 GGML_AGX_Q8OCC2=1 GGML_AGX_Q8OCC3=1
    fi
    ./generate.sh "$target"
    pack_inputs > "$pack_path.sha256"
)
link_plugin() {
    check_pack_inputs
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
    local out="$plugin_out/BUILDINFO" llvm_ver=unknown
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
        printf 'mesa_archive_sha256=%s\n' "$mesa_sha256"
        printf 'uapi_manifest_sha256=%s\n' "$(file_sha256 "$AGX_RUNTIME/uapi.sha256")"
        printf 'glslc=%s\n' "$(tool_ver glslc --version)"
        printf 'llvm=%s\n' "$llvm_ver"
        printf 'gcc=%s\n' "$(tool_ver gcc --version)"
        printf 'cxx=%s\n' "$(tool_ver c++ --version)"
        printf 'pack_sha256=%s\n' "$(file_sha256 "$pack_path")"
        printf 'plugin_sha256=%s\n' "$(file_sha256 "$plugin_out/libggml-agx.so")"
    } > "$out"
}
test_fusions() {
    [[ "$target" = g13s || "$target" = g16s ]] ||
        { echo "The planner fixtures require g13s or g16s" >&2; return 1; }
    check_pack_inputs
    if [[ ${1:-mock} = gpu ]]; then
        python3 -B - "$plugin/ggml/test_fusions.sh" <<'PY'
import os, sys
from pathlib import Path
import mesh

mesh.reserve_gpu(Path.home() / ".hw.lock")
os.execv(sys.argv[1], [sys.argv[1], "gpu"])
PY
    else
        "$plugin/ggml/test_fusions.sh"
    fi
}
# The simulator tests BoltLink's sources and nothing from this checkout. Run it once for each version of them and
# compiler, and remember the pass. RERUN_SIM=1 runs it again.
sim_quick() {
    local inputs=(driver include sim Makefile) trees="" stamp=""
    if [[ -z $(git -C "$BOLTLINK" status --porcelain -- "${inputs[@]}" 2>&1) ]]; then
        trees=$(git -C "$BOLTLINK" rev-parse "${inputs[@]/#/HEAD:}" 2>/dev/null) || trees=""
    fi
    if [[ -n "$trees" ]]; then
        stamp=${XDG_CACHE_HOME:-$HOME/.cache}/agx-mesh/sim-quick/$(
            { printf '%s\n' "$trees" "${CC:-gcc}" "${CFLAGS:-}" "${LEGACY_NHI:-}" "${REV:-}" "${QUICK_SYNC_PCT:-}" "$(uname -m)"
              "${CC:-gcc}" --version; } | git hash-object --stdin)
        if [[ -e "$stamp" && ${RERUN_SIM:-0} != 1 ]]; then
            echo "BoltLink simulator: skipped, these sources passed on $(<"$stamp"). Set RERUN_SIM=1 to run it."
            return
        fi
    fi
    make -C "$BOLTLINK" sim-quick || return 1
    if [[ -n "$stamp" ]]; then
        mkdir -p "${stamp%/*}" && date -u +%Y-%m-%dT%H:%M:%SZ > "$stamp" || echo "Could not record the pass" >&2
    fi
}
check() {
    python3 -B -m unittest
    ctest --test-dir "$LLAMA_BUILD" --output-on-failure -R '^test-sampling$'
    if [[ ("$target" = g13s || "$target" = g16s) && -f "$pack_path" ]]; then
        test_fusions
    elif [[ "$target" = g15s && -f "$pack_path" ]]; then
        check_pack_inputs
        "$plugin/ggml/test_fusions.sh" mock
    fi
    if [[ -n ${SMOKE_MODEL:-} ]]; then
        python3 cpu_smoke.py "$SMOKE_MODEL" "$LLAMA_BUILD/bin"
    fi
    sim_quick
    make -C "$plugin" test
}
case ${1:-all} in
    verify) verify ;;
    tools) tools ;;
    runtime) runtime ;;
    pack) pack ;;
    plugin) link_plugin ;;
    module) make -C "$BOLTLINK" module ;;
    buildinfo) check_pack_inputs; write_buildinfo ;;
    test-fusions) test_fusions ;;
    test-fusions-gpu) test_fusions gpu ;;
    check) check ;;
    all) verify refresh; tools; runtime; pack; link_plugin; check ;;
    *) echo "Usage: ./build.sh [verify|tools|runtime|pack|plugin|module|test-fusions|test-fusions-gpu|check|all] [${targets// /|}]" >&2; exit 2 ;;
esac
