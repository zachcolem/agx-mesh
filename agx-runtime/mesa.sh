# SPDX-License-Identifier: MIT
# Sourced by both shader generators and the header fetch. AGX_RUNTIME is absolute.
# mesa.lock contains one Mesa commit and the SHA-256 of its source archive.
uapi_headers='asahi_drm.h drm.h drm_mode.h'

read_mesa_pin() {
    if ! awk 'END { exit !(NR == 1 && NF == 2 && length($1) == 40 && length($2) == 64 &&
                           ($1 $2) ~ /^[0-9a-f]+$/) }' "$AGX_RUNTIME/mesa.lock"; then
        echo "Expected a Mesa commit and archive SHA-256 in $AGX_RUNTIME/mesa.lock" >&2
        return 1
    fi
    read -r mesa_rev mesa_sha256 < "$AGX_RUNTIME/mesa.lock" || test -n "$mesa_sha256"
    # A checksum tool will happily check a manifest missing one of the headers.
    if ! awk -v names="$uapi_headers" '
        BEGIN { n = split(names, a); for (i = 1; i <= n; ++i) wanted[a[i]] = 1 }
        NF != 2 || length($1) != 64 || $1 !~ /^[0-9a-f]+$/ || !($2 in wanted) { exit 1 }
        { delete wanted[$2] }
        END { if (NR != n) exit 1 }
    ' "$AGX_RUNTIME/uapi.sha256"; then
        echo "Expected one checksum per driver header in $AGX_RUNTIME/uapi.sha256" >&2
        return 1
    fi
}

check_sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -c "$1"
    else
        shasum -a 256 -c "$1"
    fi
}

check_uapi() (
    cd "$1" || exit 1
    check_sha256 "$AGX_RUNTIME/uapi.sha256"
)

check_mesa_archive() {
    printf '%s  %s\n' "$mesa_sha256" "$1" | check_sha256 - ||
        { echo "Archive $1 does not match mesa.lock" >&2; return 1; }
}

# Meson's build.ninja remembers the source directory. Give each revision
# its own build tree so changing the pin can't silently use the old compiler.
prepare_mesa() {
    read_mesa_pin
    src=$1/mesa-$mesa_rev
    build=$1/mesa-build-$mesa_rev
    archive=$src.tar.gz
    extension=$src/src/asahi/$2
    mkdir -p "$1"
    if ! test -f "$archive"; then
        curl -fLsS --retry 2 "https://codeload.github.com/omacom/mesa/tar.gz/$mesa_rev" -o "$archive.tmp"
        check_mesa_archive "$archive.tmp"
        mv "$archive.tmp" "$archive"
    else
        check_mesa_archive "$archive"
    fi
    if ! test -d "$src"; then
        tar -xzf "$archive" -C "$1"
    fi
    # The runtime fetches these separately, even on machines without Mesa.
    check_uapi "$src/include/drm-uapi"
    mkdir -p "$extension"
    if ! grep -Fxq "subdir('$2')" "$src/src/asahi/meson.build"; then
        printf "\nsubdir('%s')\n" "$2" >> "$src/src/asahi/meson.build"
    fi
}

build_mesa() {
    if ! test -f "$build/build.ninja"; then
        meson setup "$build" "$src" --buildtype=plain -Doptimization=1 \
            -Dgallium-drivers=asahi -Dvulkan-drivers= -Dplatforms= -Dglx=disabled \
            -Degl=disabled -Dgbm=disabled -Dgles1=disabled -Dgles2=disabled \
            -Dopengl=false -Dglvnd=disabled -Dbuild-tests=false \
            -Dvideo-codecs= -Dgallium-va=disabled -Dvalgrind=disabled \
            -Dlibunwind=disabled -Ddraw-use-llvm=false
    fi
    ninja -C "$build" -j"${JOBS:-2}" "$@"
}
