# Running on M1 Pro

Run every command here from the `agx-mesh` directory.

Use dedicated Linux test machines and a trusted private link. The GPU driver and the out-of-tree Thunderbolt module operate on real device memory. Keep a fallback boot path. RPC and the transport assume trusted peers. Do not expose either service to an untrusted network.

## Install Linux on each Mac

We use [Omarchy](https://omarchy.org) 4.6.1, which on these Macs is Arch Linux ARM with the `linux-aurora` 7.3.0 kernel. It installs next to macOS and keeps macOS bootable. Another distribution should work if it has that kernel's GPU driver, but we have not tried one.

We chose Omarchy partly for its kernel. On the M1 Pro, `linux-aurora` lets Apple's power controller (the PMP) manage memory speed, and its `apple-pmp-report` driver raises that speed while the CPU is busy. Don't expect it to make models much faster. On one M1 Pro running Muse, keeping a CPU core busy so the memory speed stayed up gained about 1%. We have not compared it with other kernels.

1. **Back up the Mac.** The installer shrinks the macOS partition.
2. **Install from macOS** (15 or later, on an administrator account):

   ```sh
   brew install omacom/mac/omarchy
   ```

   Or download the installer from [omarchy.org](https://omarchy.org/#install). It checks the Mac and shows its plan before changing anything.
3. **Choose how to divide the disk.** Each system keeps its own copy of every model, because Linux cannot write to the macOS volume and macOS cannot read the Linux one. The models here are 20 to 45 GB each.
4. **Finish in macOS Recovery** when the installer asks: shut down, hold the power button until the startup options appear, and choose Omarchy.
5. **Set the disk password** on first boot. Omarchy has no recovery key for it.

To get back to macOS later, shut down and hold the power button for the startup options. From Linux, `sudo asahi-bless --next --set-boot-macos -y` followed by a reboot starts macOS once, and the restart after that returns to Linux.

Omarchy supports M1, M2 and M3 Macs. M4 and newer are not supported yet; M4 is in testing on its edge channel, which is what our M4 Pro runs. The published benchmarks use M1 Pros. See [mixed-chip results](CHIPS.md#mixed-model-run) for the M4 Pro. Only the [M3 Pro](CHIPS.md#m3-pro) has an opt-in M3 build. It has never run on hardware. Base M3, M3 Max and all Ultra chips remain unsupported. Check [the chip table](../README.md#chip-support) before installing. See [Omarchy's Mac page](https://omarchy.org/manual/mac-support/) for the details and for removing it again.

## What each Mac needs

- Apple Silicon arm64 Linux with the Aurora DRM driver exposing a render node and `gpu_mem_limit_pct` (Aurora DRM 1.0.0 here). [Installing Omarchy](#install-linux-on-each-mac) gives you this.
- To join Macs together: Thunderbolt 3/4 or USB4 data cables (not USB-only cables), matching kernel headers with `CONFIG_USB4=y`, and private IPv4 addresses configured on the Thunderbolt interfaces.
- Model weights are not included. Plan disk space for the GGUF shards on the coordinator (about 36 GB for Qwen4-35B-A3B UD-Q4_K_XL) and for each other Mac's share of the model (cached under `$XDG_CACHE_HOME`).

## Check each machine first

1. [Build](BUILDING.md) the same revisions on every machine. Check the driver and available render nodes.

```sh
uname -r
ls -l /dev/dri/renderD*
python3 chip_report.py
```

The runtime tries `renderD128` first, then the other nodes in number order.
It uses the first accessible node whose DRM driver is `aurora` or `asahi`.
The launcher prints its path. To choose one, run for example
`AGX_RENDER_NODE=/dev/dri/renderD129 ./mesh.py probe`. The override must
pass the same checks. If it fails, the runtime stops.

If you cannot read and write the node, add your user to its group (usually
`render`) and log in again. A build host can compile the plugin without a
GPU. Only a compatible GPU appears as `AGX0`. Listing it runs no GPU work.

2. Use an idle machine with stable external power, adequate cooling and memory headroom. Monitor battery discharge, temperatures, `MemAvailable` and kernel messages during tests. Stop on GPU resets, DART faults, transport errors or sustained memory pressure. The launcher runs in the foreground and does not manage power or impose thermal cutoffs.
3. On each idle host, test GPU arithmetic without a model or network connection.

```sh
./mesh.py probe --dry-run
./mesh.py probe
```

On any chip except the M1 Pro and M4 Pro the probe refuses to run until you prefix it with `AGX_ALLOW_UNVALIDATED=1`. See [the chip table](../README.md#chip-support) first.

The probe runs two RMS normalization and multiplication passes, including zero and near-zero inputs. It checks the GPU output against a double-precision CPU reference. Expect `Testing AGX0` and `PASS RMS`. The probe, rank and solo commands take a nonblocking advisory lock on `~/.hw.lock`. A lock only coordinates programs that respect it under the same user. Check for other GPU jobs first. Never delete a busy lock file.

## Turn off the desktop

Boot to a text console so the desktop does not take RAM from the model. Make sure you can log in over SSH first, then on **each** Mac:

```sh
sudo systemctl enable --now sshd
sudo systemctl set-default multi-user.target
sudo reboot
```

On Omarchy this stops the login screen and Hyprland from starting. With nothing else running, `free -m` showed about 2 GB in use on our 32 GB Macs: under 1 GB for Linux itself and 1 GB that the kernel holds in reserve. To bring the desktop back, run `sudo systemctl set-default graphical.target` and reboot.

## Raise the GPU memory limit

With no desktop running, the GPU can have most of the RAM. The Aurora driver's default is 50% per program. That is under 16 GB on a 32 GB Mac, too little for each Mac's share of the Qwen4 model here (about 18 GB).

On **each** Mac, create `/etc/systemd/system/gpu-memory-limit.service`:

```ini
[Unit]
Description=Give the GPU most of the RAM for inference
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'for f in /sys/dev/char/226:*/device/gpu_mem_limit_pct; do echo 88 > "$f"; done'

[Install]
WantedBy=multi-user.target
```

Then turn it on and check it:

```sh
sudo systemctl enable --now gpu-memory-limit.service
cat /sys/dev/char/226:*/device/gpu_mem_limit_pct   # expect 88
```

88% is what we ran on 32 GB Macs. It leaves about 4 GB for Linux and the model server. GPU memory cannot be swapped out, so keep about 4 GB free whatever the RAM size: that is roughly 94% on a 64 GB Mac, which we have not tested. Writing 0 removes the limit entirely, so a model that is too big can exhaust memory and take the machine down.

On an M1, M1 Max, M2, M2 Pro, M2 Max, M4 or M4 Max, which have never been tested, prefix commands with `AGX_ALLOW_UNVALIDATED=1` (`mesh.py` preserves `AGX_*` variables while clearing inherited `GGML_*` and `LLAMA_*` variables). Read the chip table in the README first.

## Choosing model settings

`solo` and `client` read metadata from the first GGUF shard. Renaming a model
does not change its settings. Use `--dry-run` to see the resulting command.

| Profile | Server | GPU |
| --- | --- | --- |
| `qwen4` | Three draft tokens with built-in multi-token prediction (MTP) | [Algorithms and tuning for the detected chip](CHIPS.md) |
| `generic` | Ordinary decoding without a draft model | Backend defaults for the selected target |

Automatic selection uses `qwen4` for the 35B-A3B graph with one MTP layer.
Other architectures, different dimensions, and files without that layer get
`generic`. This removes a launcher requirement. The backend must still support
the model's operations and quantization. To test Qwen4 without its tuning
or drafting, pass `--profile generic`.

**Workers do not read the GGUF.** They default to `qwen4` for the commands below.
For other models, add `--profile generic` to **each** `rank` command. Run the
`client` dry run first if unsure. It prints a reminder when the workers need
that option. The profile leaves the link and GPU-direct settings alone.

A dry run with a placeholder path uses `generic`. Use `--profile qwen4` to
preview the published command before downloading the file. With a real file,
the launcher checks that it matches the requested profile. If the metadata
reader cannot parse a header, `--profile generic` leaves GGUF loading to llama.cpp.

To isolate the effect of graph fusion, repeat a run with `--no-fusions` on
`solo` or on every `rank`. This keeps the model profile, draft settings,
individual operation kernels and transport options in place. It asks the
planner to run the ggml operations separately, including paired Q8 projections.
When loading the plugin directly, set `GGML_AGX_DISABLE_FUSIONS=1` before
starting the process. The individual kernel and fusion controls still work
when the switch is off.

To change one GPU setting in the active profile, use `--tune NAME=VALUE`.
Omit the `GGML_AGX_` prefix shown by `--dry-run`. For instance,
`--tune Q8_PAIR=0` disables paired projections, and `--tune EXPERT_GU=`
removes the expert gate override. Repeat `--tune` for multiple settings.
For dense models such as Muse Glimmer on M1 Pro, `--profile generic` also
accepts [`--tune FAST_DENSE=1`](CHIPS.md#m1-pro-dense-kernels) on `solo`
or each `rank`. Check output against the CPU when changing settings.

The `qwen4` profile enables three groups of verification fusions on M1 Pro
and M4 Pro. On [M4 Pro](CHIPS.md#m4-pro-validation), the shared expert
projection stays separate unless you pass `--tune SHARED_GATE=1`.
To try just the `chain` and `router` matchers from those groups, clear
the two extra group switches as well as setting the list.

```sh
./mesh.py solo --model "$MODEL" --dry-run \
  --tune VERIFY_FUSE=chain,router --tune VERIFY_FUSE2= --tune VERIFY_FUSE3=
```

See [`vf_mask()`](../ggml-agx/ggml/verify-fuse.h) for the available names.
The list leaves separate controls such as `Q8_PAIR` and `PREFILL_HC` alone.

## Single-Mac baseline

Model weights are not included in these repositories. Download the Qwen4-35B-A3B UD-Q4_K_XL GGUF shards externally, keep all shard files in the same directory, and pass the first shard (e.g. `*-00001-of-00002.gguf`) as `MODEL`.

```sh
MODEL=/path/to/first-shard.gguf
./mesh.py solo --model "$MODEL" --dry-run
./mesh.py solo --model "$MODEL"
```

The single-Mac configuration uses memory mapping, lazy reads, eight context checkpoints and a zero host prompt-cache budget. It uses a 32,768-token context by default. Lower `--ctx-size` for a smaller experiment and record the change. The model file size alone cannot predict whether the workload will fit. The GPU allocation limit, resident weights, KV cache, checkpoints and other processes all matter. The launcher does not change the GPU memory limit or kernel memory reserves, so set the limit first as described above.

## Two Macs

Stop the solo test first. Connect the two Macs with one Thunderbolt 3/4 or USB4 data cable. A USB-only cable will not create an XDomain peer. Two M1 Pros on one cable is the arrangement we have tested most. For more, see [More than two Macs](#more-than-two-macs).

1. **Check kernel headers and build/load `tb_xdma.ko` on every Mac.** Follow the sibling `boltlink/README.md` for module details. First check the running kernel's headers for the Thunderbolt flag we use on Macs:

```sh
grep -F RING_FLAG_NO_INTERRUPT "/lib/modules/$(uname -r)/build/include/linux/thunderbolt.h"
```

If that prints nothing, the driver still builds but falls back to polling after the first interrupt, which we have not tested on a Mac. `linux-aurora` is built with Clang, so the module must be too: install `clang`, `lld` and `llvm`, and the build picks them up. A module built with GCC can crash the Mac when it loads. Build and load the module on **every** Mac with matching options (`e2e` must match at both ends of a cable; `e2e=0` is the default, or pass `e2e=1` everywhere):

```sh
./build.sh module                    # or KDIR=/path/to/kernel/build ./build.sh module
sudo insmod ../boltlink/tb_xdma.ko
```

2. **Find `/dev/tb_xdma*`, grant access and verify each link.** Once the module is loaded at both ends of a cable, each Mac shows one device for it. Numbers can differ between Macs and change after a reboot:

```sh
ls -l /dev/tb_xdma*
dmesg | grep tb_xdma
```

Verify one cable at a time: run `sudo ../boltlink/build/bench_regmem peer /dev/tb_xdma0 0` at one end and the same with `1` at the other, using each Mac's own device name, then exit the benchmark. `/dev/tb_xdma*` defaults to `root:root 0600`, so grant access before running `mesh.py rank` as a non-root user:

```sh
sudo chown "$USER" /dev/tb_xdma*     # one session; see ../boltlink/contrib/70-tb-xdma.rules for a group rule
```

Check `ulimit -l` if you run user-page `TB_XDMA_IOCTL_REG` tools (such as `bench_regmem`) without `sudo`; default limits (often 64 KiB or 8 MiB) fail with `ENOMEM` unless raised in `/etc/security/limits.d/`. GPU-direct `dma-buf` registration in `ggml-agx` does not charge `RLIMIT_MEMLOCK`.

3. **Give each Mac a private IPv4 address on the cable.** The cable creates a `thunderbolt*` interface without an IPv4 address:

```sh
# Mac A
sudo ip addr add 10.0.0.1/24 dev thunderbolt0 && sudo ip link set thunderbolt0 up
# Mac B
sudo ip addr add 10.0.0.2/24 dev thunderbolt0 && sudo ip link set thunderbolt0 up
# From Mac A (expect dev thunderbolt0)
ping -c 3 10.0.0.2 && ip route get 10.0.0.2
```

The interface may be `thunderbolt1` or another number on your Mac: check `ip -br link`. The number can change after a reboot, and an address added this way does not survive one, so check both again after every restart.

### Block the worker ports everywhere else

The workers have no password or encryption. Block them from every other network on **every** Mac before starting. With `ufw`, keep SSH open first so you don't lock yourself out:

```sh
sudo ufw allow ssh
for n in 0 1 2 3; do sudo ufw allow in on thunderbolt$n; done   # the number can change between boots
sudo ufw default deny incoming
sudo ufw enable
sudo ufw status
```

Check that the list has no other rule covering TCP ports `50055` and `51055`.

Check the rule against the current Thunderbolt interface on every Mac.
A rule for a previous interface number can block the connection even
when the workers start.

### Start the workers

The launcher refuses addresses that are not on a Thunderbolt interface. Give every process the same addresses in the same order. The launcher does not configure networking, change privileges or use SSH.

```sh
# In every shell, with your own Thunderbolt addresses
HOSTS="10.0.0.1 10.0.0.2"
```

Start one worker on each Mac. `--index` is that Mac's position in the list, counting from 0, and `--link` is its BoltLink device for the cable. Append `--dry-run` to inspect any command first.

```sh
# Mac A
./mesh.py rank --index 0 --hosts $HOSTS --link /dev/tb_xdma0

# Mac B
./mesh.py rank --index 1 --hosts $HOSTS --link /dev/tb_xdma0
```

Once every worker is listening, start the coordinator on Mac A. Only the coordinator needs the GGUF.

```sh
# Mac A, second terminal
MODEL=/path/to/first-shard.gguf
./mesh.py client --hosts $HOSTS --model "$MODEL"
```

The client checks each RPC port with a five-second timeout. This can
show up as a short connection in the worker log. If the model is still
loading after three minutes, the launcher prints network advice and leaves
the server running. A large model can take longer than that.

If setup never finishes, check `ip -br link`, `ip -br -4 addr` and the firewall
on every Mac. Check TCP access to each worker and back to rank 0 on the
bootstrap port. That port opens only during setup. A test connection can
take a worker's place, so avoid probing it. Restart all workers before
retrying. The launcher changes no network or firewall settings.

**CPU pinning is automatic.** `mesh.py` looks for performance cores in Linux sysfs and prints its choice. It uses only online CPUs allowed by the current affinity mask. Check the final `taskset` command with `--dry-run`.

The launcher assumes the coordinator runs on the same Mac as worker 0. With at least eight available performance cores, the coordinator gets the lower half and worker 0 the rest. With four to seven, they share all of them. Other workers, `solo` and `probe` use all available performance cores. On a 10-core M1 Pro this gives worker 0 CPUs `6-9`, worker 1 `2-9` and the coordinator `2-5`. We have only measured the effect of pinning on that layout.

If the launcher cannot identify at least four performance cores or find `taskset`, it keeps the existing affinity. Use `--no-pin` to disable automatic pinning. An explicit list such as `--cpus 2-5` always takes precedence. If you run the coordinator elsewhere, choose the ranges yourself on the affected Macs.

The model is divided equally by default. To give a Mac with more memory a bigger share, add `--split` with one number per host, such as `--split 2 3`.

The default worker port is 50055. Rank 0 also listens on the private link at the worker port plus 1,000 (51055 by default) during communicator setup. Start every worker before the client; if the direct BoltLink link fails to initialize, the client exits instead of falling back to TCP. Every worker except the first caches its share of the model on disk (in our test with two Macs, about 18 GB for Qwen4). Set `XDG_CACHE_HOME` to a directory with enough free space if `$HOME/.cache` is small or to isolate a run.

The coordinator serves the HTTP API only on loopback port 8095. Check `curl --noproxy '*' -fsS http://127.0.0.1:8095/health` and inspect the worker logs for one AGX rank per Mac, a successful direct link handshake and completed reductions during generation. Device enumeration is insufficient. If the backend falls back to host staging, record that distinction.

The client and all workers must agree on rank order and RPC port. The client uses the fork's compiled Qwen4 catch-up optimization. No external preload is needed.

Stop the coordinator first with Ctrl-C, then the workers. If a peer exits unexpectedly, stop the other processes and restart every worker before the coordinator. Do not reuse an errored registered transfer. Compare runs using [the timing protocol](BENCHMARKS.md).

### More than two Macs

Three Macs, two M1 Pros and an M4 Pro, have [run a model together](CHIPS.md#mixed-model-run). Four or more have not. Three were slower than two on Qwen4 (33 against 40 tokens/s), so do this for a model that needs the memory. Build the same version on every Mac. Cable three Macs in a ring: each Mac to the next, and the last back to the first. The order around the ring is the order you pass to `--hosts`. Four Macs need two or three cables each. Load the module, find the devices and open the firewall on every Mac as above.

**Give each Mac one private IPv4 address and use it on all of its cables.** Each cable creates a `thunderbolt*` interface without an IPv4 address. Add a route to the Mac at the other end, so traffic takes the right cable. (Don't use `ip addr add ... peer ...`: Omarchy's `arp_ignore=1` setting leaves those addresses unanswered.) This is a ring of three:

```sh
# Mac A (10.0.0.1): thunderbolt0 goes to B, thunderbolt1 goes to C
sudo ip link set thunderbolt0 up && sudo ip addr add 10.0.0.1/32 dev thunderbolt0 && sudo ip route add 10.0.0.2/32 dev thunderbolt0 src 10.0.0.1
sudo ip link set thunderbolt1 up && sudo ip addr add 10.0.0.1/32 dev thunderbolt1 && sudo ip route add 10.0.0.3/32 dev thunderbolt1 src 10.0.0.1

# Mac B (10.0.0.2): thunderbolt0 goes to A, thunderbolt1 goes to C
sudo ip link set thunderbolt0 up && sudo ip addr add 10.0.0.2/32 dev thunderbolt0 && sudo ip route add 10.0.0.1/32 dev thunderbolt0 src 10.0.0.2
sudo ip link set thunderbolt1 up && sudo ip addr add 10.0.0.2/32 dev thunderbolt1 && sudo ip route add 10.0.0.3/32 dev thunderbolt1 src 10.0.0.2

# Mac C (10.0.0.3): thunderbolt0 goes to A, thunderbolt1 goes to B
sudo ip link set thunderbolt0 up && sudo ip addr add 10.0.0.3/32 dev thunderbolt0 && sudo ip route add 10.0.0.1/32 dev thunderbolt0 src 10.0.0.3
sudo ip link set thunderbolt1 up && sudo ip addr add 10.0.0.3/32 dev thunderbolt1 && sudo ip route add 10.0.0.2/32 dev thunderbolt1 src 10.0.0.3

# From each Mac, check every other one (expect dev thunderbolt*)
ping -c 3 10.0.0.2 && ip route get 10.0.0.2
```

Interface numbers can differ on your Macs. `cat /sys/class/net/thunderbolt0/device/../device_name` prints the name of the Mac on that cable. If you mixed them up, delete the address and route and swap the two interfaces. These settings are lost when a cable is unplugged or a Mac restarts. Every worker must be able to reach the first Mac, and the first Mac must be able to reach every worker. In a ring of more than three, some are not directly cabled to it and need routes through a neighbour, which has not been tested.

Then pass every address and both devices on each Mac:

```sh
HOSTS="10.0.0.1 10.0.0.2 10.0.0.3"
./mesh.py rank --index 0 --hosts $HOSTS --link /dev/tb_xdma0 /dev/tb_xdma1    # on Mac A; index 1 on B, 2 on C
./mesh.py client --hosts $HOSTS --model "$MODEL"                               # on Mac A, once every worker is listening
```

## Record a diagnostic trace

Start fresh workers for the diagnostic. On each Mac, choose a **new** directory
outside the checkout. The launcher creates it with mode `0700`. Its parent must
already exist. Use a different path for every worker session.

```sh
# On each Mac, with HOSTS set as above and that Mac's own --index
INDEX=0
./mesh.py rank --index $INDEX --hosts $HOSTS --link /dev/tb_xdma0 --trace-dir "$HOME/mesh-trace-$INDEX"
```

Run the client as above, make one request, then stop the client first.
Allow the communicator to finish writing its exchange summary and timeline
before stopping the workers. A trace can be tens of megabytes. Keep raw
logs private because they may include local paths, addresses and peer names.

```sh
# Run on each Mac with its own directory
D="$HOME/mesh-trace-$INDEX"
python3 trace_report.py "$D/timeline.txt" "$D/worker.log"
```

The report checks the exchange count and rejects partial or mixed-rank
traces. The backend retains up to 200,000 exchange records per communicator.
The host timeline has a separate buffer and no completeness marker. Run
throughput tests without `--trace-dir`.
