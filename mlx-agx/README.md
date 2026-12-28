# Experimental MLX backend for Linux on Apple silicon

This branch contains the runtime, shaders and MLX overlay used for the [single-Mac measurements](https://github.com/zachcolem/agx-mesh/blob/main/docs/MLX.md). Hardware testing covers the M1 Pro with 16 GPU cores and 32 GB of memory. A matching shader target on another chip does not establish MLX support. For llama.cpp, use [main](https://github.com/zachcolem/agx-mesh).

On Qwen3-4B 4-bit, the median decode gain across five cases was 18.1% versus the Omarchy v0.7.58 release library. The two paths gave the same top prediction at 506 of 512 positions given identical prior tokens. All five freely generated replies eventually differed. Qwen3.6-35B-A3B missed the speed target and showed larger numerical differences.

The [overlay](overlay) lets the Omarchy Vulkan backend send supported operations to [libmlx-agx](mlx) through a C interface. DMA-BUF shares buffers and sync files order work between the two backends. The measured path keeps most single-token operations on AGX. Prompt processing and unsupported operations still use Vulkan. The optional [distributed group](python) is separate from the single-Mac results.

## Build the experimental components

Use a separate source tree and Python environment. This is a source snapshot. It has no prebuilt wheel, shader pack, model weights or automatic installer. You need the [shader build dependencies](../docs/BUILDING.md), a C++20 compiler and the Omarchy MLX build dependencies. The following commands start in the root of this branch.

```sh
make -C agx-runtime fetch-uapi
./mlx-agx/generate.sh g13s
make -C mlx-agx -j2 TARGET=g13s UAPI="$PWD/agx-runtime/build/uapi" lib
```

The hardware run used shaderc 2026.1-1 and glslang 16.1.0-1. The SHA-256 of `mlx-agx/build/pack-g13s.bin` was `298468bb09bc4f0907407f6eb1760f61e904954e198e1173f8a8ef39f1ff3dcf`. Different shader compiler versions may produce different bytes.

### Patch the MLX backend

Use a fresh [Omarchy MLX v0.7.58 checkout](https://github.com/joshuaswarren/omarchy-mlx/tree/53062f88e360a922af5f5784e404fa98a4727041) at the commit below. Set `OMARCHY` to its absolute path. Apply the patch at the root of that checkout before it prepares its MLX tree.

```sh
(
  set -eu
  : "${OMARCHY:?Set OMARCHY to a clean Omarchy MLX v0.7.58 checkout}"
  test "$(git -C "$OMARCHY" rev-parse HEAD)" = 53062f88e360a922af5f5784e404fa98a4727041
  patch -d "$OMARCHY" -p1 --fuzz=0 --batch --forward < mlx-agx/overlay/omarchy-mlx-v0.7.58-agx-hook.patch
  cp mlx-agx/overlay/agx_bridge_hook.h mlx-agx/overlay/agx_bridge_hook.cpp \
     mlx-agx/mlx/mlx_agx_bridge_abi.h "$OMARCHY/overlay/mlx/backend/omarchy/"
)
```

Follow the checkout's build instructions to rebuild MLX with this overlay. Keep `libmlx.so` beside its bundled OpenBLAS libraries with an `$ORIGIN` runpath. The [runpath checker](overlay/check_rpath.py) can check the result with `--load-test`. The measurements used Omarchy's patches for `mlx-lm` 0.31.3. The unmodified MLX wheel alone cannot load the bridge.

### Enable AGX for one process

Run an inference script with the rebuilt MLX in its environment. Replace `your_script.py` with the path to your script. No Thunderbolt connection is required.

```sh
MLX_AGX=1 MLX_AGX_DMABUF=1 MLX_AGX_LAYER_OPS=1 MLX_AGX_ELIDE_BARRIERS=1 \
MLX_AGX_LIB="$PWD/mlx-agx/build/libmlx-agx.so" \
MLX_AGX_PACK="$PWD/mlx-agx/build/pack-g13s.bin" \
MLX_AGX_STATS=1 MLX_AGX_FALLBACK_PROFILE=1 python3 your_script.py
```

Check the exit statistics for nonzero layer and matrix dispatches. Use `MLX_AGX=0` in the same build for a Vulkan comparison. A temporary library banner can appear on standard output in this snapshot. Check generated tokens directly when comparing results.

### Offline tests

Use a host-native MLX installation for the mock tests. The overlay compiler also needs a **clean** Omarchy source tree, the corresponding MLX headers and Vulkan headers. The check applies the patch in a scratch directory.

```sh
make -C mlx-agx -j2 TARGET=g13s UAPI="$PWD/agx-runtime/build/uapi" test test-asan test-tsan
make -C mlx-agx test-overlay OMARCHY_MLX_DIR="$CLEAN_OMARCHY" \
  OMARCHY_MLX_HEADERS="$MLX_INCLUDE" VULKAN_INC="$VULKAN_INCLUDE"
```

The [project license](../LICENSE) covers the new implementation. See the [Omarchy MLX license](../docs/omarchy-mlx-LICENSE) for the overlay and adapted material.
