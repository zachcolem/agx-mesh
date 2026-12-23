#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
die() {
    printf '%s\n' "$1" >&2
    exit 1
}
[ "$(uname -s)" = Linux ] || die 'The plugin build requires Linux.'
for name in AGX_RUNTIME LLAMA LLAMA_BUILD PACK OUT; do
    eval "value=\${$name:-}"
    case $value in /*) ;; *) die "$name must be an absolute path" ;; esac
done
arch=${GGML_AGX_TARGET:-g13s}
case $arch in
    g13s) target=-DBA_G13 ;;
    g14x) target=-DBA_G14X ;;
    g15s) target=-DBA_G15S ;;
    g16s) target=-DBA_G16 ;;
    *) die "Unknown GGML_AGX_TARGET '$arch' (expected g13s, g14x, g15s, or g16s)" ;;
esac
archive=$AGX_RUNTIME/build/$arch/libagx-runtime.a
[ -f "$archive" ] || die "Missing runtime archive $archive"
[ -s "$PACK" ] || die "Missing or empty shader pack $PACK"
[ -f "$LLAMA_BUILD/bin/libggml-base.so" ] || die 'Missing libggml-base.so in LLAMA_BUILD/bin'
mkdir -p "$OUT"
tmp=$(mktemp -d "$OUT/.ggml-agx.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
cp "$PACK" pack.bin
ld -r -b binary pack.bin -o pack.o
objcopy --rename-section .data=.rodata,alloc,load,readonly,data,contents pack.o
set --
if [ "${GGML_AGX_COMM:-0}" = 1 ]; then
    case ${BOLTLINK:-} in /*) ;; *) die 'BOLTLINK must be an absolute path';; esac
    transport=$BOLTLINK/build/libtbxdma.a
    [ -f "$transport" ] || die "Missing BoltLink archive $transport"
    set -- -DGGML_AGX_COMM -I"$BOLTLINK/include" -I"$BOLTLINK/lib" \
        "$root/ggml/comm.cpp" "$root/ggml/comm_direct.cpp" "$transport"
fi
c++ "$target" -std=c++17 -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD -O3 -Wall -Wextra -Werror \
    -isystem "$LLAMA/ggml/include" -isystem "$LLAMA/ggml/src" -I"$AGX_RUNTIME/include" \
    -fPIC -shared -pthread "$root/ggml/backend.cpp" pack.o "$@" "$archive" \
    -L"$LLAMA_BUILD/bin" -lggml-base -Wl,-z,defs,-z,noexecstack -o libggml-agx.so
mv libggml-agx.so "$OUT/libggml-agx.so"
