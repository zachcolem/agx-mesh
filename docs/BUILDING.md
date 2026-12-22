# Building

Run every command here from the `agx-mesh` directory.

`agx-mesh`, `boltlink` and `llama.cpp` sit side by side in one directory, and their directory names matter. [components.lock](../components.lock) pins the exact revision of the other two.

## First build

Clone this repository into a fresh parent directory. If the other two
repositories share its Git host and owner, run the following from inside
`agx-mesh` to check out the pinned revisions. For a different layout, set
`GIT_BASE` to the common parent of the repository URLs, or place the
two checkouts manually as listed above.

```sh
(
  set -eu
  if [ -n "${GIT_BASE:-}" ]; then
    base=${GIT_BASE%/}
  else
    origin=$(git remote get-url origin)
    base=${origin%/*}
  fi
  while read -r name revision; do
    test ! -e "../$name" || { echo "Already exists: ../$name" >&2; exit 1; }
    git clone --no-checkout -- "$base/$name.git" "../$name"
    git -C "../$name" checkout --detach "$revision"
  done < components.lock
  ./build.sh verify
)
```

Use Linux arm64 for the integrated build. To run the result you need Linux on the Macs first: see [the hardware guide](HARDWARE.md#install-linux-on-each-mac). Git, Bash, GNU Make, binutils, C++17, Python 3.10 or newer, CMake, Ninja and the shader toolchain are required. The [`ggml-agx` README](../ggml-agx/README.md) lists the Debian 13 package names. Omarchy is Arch-based, so install the equivalents with `pacman`; we have only written the Debian names down. The kernel module needs the `linux-aurora-headers` package there. Install Git and CA certificates too. The initial build requires internet access to fetch pinned Mesa sources and DRM headers (verified by SHA-256) unless cached. The server is built for API use without downloading a web UI.

```sh
./build.sh verify
JOBS=2 ./build.sh all g13s
```

`verify` checks the exact Git revisions and tracked changes in both sibling checkouts. Set `MESH_ROOT` to an absolute directory containing those checkouts if they live elsewhere. The build does not need an Apple GPU, load a module, change memory limits or start an inference service.

| Phase | What it does |
| --- | --- |
| `./build.sh tools` | Build llama-server, the RPC worker, llama-bench and the sampling test. Run the RMS check on CPU. |
| `./build.sh runtime g13s` | Build and test agx-runtime and BoltLink userspace. |
| `./build.sh pack g13s` | Compile shaders for the M1 Pro using the pinned Mesa compiler. |
| `./build.sh plugin g13s` | Validate the pack, link and register `build/g13s/libggml-agx.so`. |
| `./build.sh check` | Run launcher and sampling tests, both page sizes of the driver simulator and mocked ggml communication tests. |
| `./build.sh module` | Separate, optional kernel build. Requires headers for the target kernel. |

The default target is `g13s`. For an M2 Pro or M2 Max, which nobody has tried, repeat the runtime, pack and plugin phases with `g14x`. For an M4, use `g16s`. `mesh.py` picks the right one for the chip, or accepts `--target`. Each target has its own kernel pack.

## Try inference without the Macs

For a quick check on a machine with Python 3.10 or newer, run `python3 -B -m unittest` from this directory. These tests use no model, GPU or network.

After `./build.sh tools`, supply a local copy of the small public stories260K model. These commands use a temporary directory outside the checkouts.

```sh
model_dir=$(mktemp -d)
curl -fL https://huggingface.co/ggml-org/tiny-llamas/resolve/def3e2dd70df35ecbf6403ea347de4c5977220c1/stories260K.gguf \
  -o "$model_dir/stories260K.gguf"
echo "047bf46455a544931cff6fef14d7910154c56afbc23ab1c5e56a72e69912c04b  $model_dir/stories260K.gguf" | sha256sum -c - &&
  ./cpu_smoke.py "$model_dir/stories260K.gguf" build/llama/bin
```

The test compares 16 greedy token IDs and the decoded text from local CPU inference and a loopback RPC worker. It checks the server log for layer offload and RPC buffers. Both processes exit after the test. Set `SMOKE_MODEL` to the absolute GGUF path to include it in `./build.sh check`.

Next: [run it on real hardware](HARDWARE.md).
