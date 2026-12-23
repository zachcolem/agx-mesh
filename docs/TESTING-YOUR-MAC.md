# Help us support your Mac

So far we have only run this on the M1 Pro and M4 Pro. If you have another Apple Silicon Mac, a report from you is the fastest way to get it supported. The report itself only reads settings, and it tells us the most, so stopping after step 1 or 2 is a real help. Installing Linux, running the GPU check and joining Macs carry risks, which each step explains.

**When you're done, send us what you got:** open [a Mac test report](https://github.com/zachcolem/agx-mesh/issues/new?template=mac-report.yml) and paste the output into the form. You need a free GitHub account. Please report failures too, as they are often more useful than passes.

| Your chip | What we need |
| --- | --- |
| M1, M1 Max, M2, M2 Pro, M2 Max, M4, M4 Max | The code exists but has never run on these. Do all four steps. |
| M3 Pro | Steps 1 and 2. Step 3 is optional with the untested [M3 Pro build](#m3). |
| M3, M3 Max | Steps 1 and 2. Read [the M3 section](#m3) first. |
| M1 Ultra, M2 Ultra | Steps 1 and 2. These join two chips, which our GPU code does not handle yet. |
| M3 Ultra, M5 and newer | Step 1 for now. Do step 2 only if you already run Linux on it. |
| M1 Pro, M4 Pro | Already tested. Reports of problems are welcome. |

## 1. Report what you have (safe)

[`chip_report.py`](../chip_report.py) is one file with nothing to install or build. It reads settings, runs no GPU work and needs no root. It leaves out serial numbers, host names and addresses, but read the output before you post it.

```sh
curl -LO https://raw.githubusercontent.com/zachcolem/agx-mesh/main/chip_report.py
python3 chip_report.py
```

In macOS it prints the model, chip and memory (macOS may first offer to install Apple's command line tools, which include Python). In Linux it also prints the GPU and driver details we need. If you don't run Linux yet and aren't sure you want to, paste the macOS output into [the form](https://github.com/zachcolem/agx-mesh/issues/new?template=mac-report.yml) and stop here.

## 2. Run the report in Linux

Follow [Install Linux on each Mac](HARDWARE.md#install-linux-on-each-mac), then run the same script again. **The installer shrinks your macOS partition, so back up the Mac first.** Check that the installer supports your exact model before you start. M4 Macs need its edge channel, which is still in testing.

Paste the output into [a Mac test report](https://github.com/zachcolem/agx-mesh/issues/new?template=mac-report.yml). If you're going on to step 3, you can send both together.

## 3. Run the GPU check (can freeze the Mac)

This sends small calculations to the GPU and compares them with the CPU. It needs no model and no cable. Our code has never run on your chip, so the GPU or the whole Mac could hang. Save your work, and expect to hold the power button if it does.

[Build](BUILDING.md) for your chip, then run:

```sh
AGX_ALLOW_UNVALIDATED=1 ./mesh.py probe 2>&1 | tee probe.txt
sudo dmesg | grep -iE 'asahi|aurora|agx|gpu' | tail -50 > gpu-log.txt
```

Read both files for anything private, then paste them into the same report, **whether it passes or fails**. If it hangs, tell us the last line you saw. If it says your chip is unsupported, stop. The variable cannot turn that off, and changing the code to get past it would send your GPU instructions meant for a different chip.

## 4. Run a model, then a second Mac

If the check passes, say in the issue how much memory you have. We'll suggest a model that fits and how to compare its answers with the CPU.

If you also have a second Mac and a Thunderbolt or USB4 data cable, tell us which one. An M1 Pro is ideal because we know how it should behave. Joining Macs means loading [a kernel driver](HARDWARE.md#two-macs), which can crash either Mac.

## M3

**This project has never run on M3 hardware.** The M3 Pro (T6030) has an opt-in [`g15s` build](BUILDING.md). Start with the read-only report. If you choose to run step 3, save your work first. The Mac could freeze. Send the probe output and GPU log before trying a model. All other M3 variants refuse the probe. Please don't edit the chip table to force it.

Two M3 Macs of the same model can accept different compute launch formats. The runtime reads the format from the driver. On an M3 Pro, the probe should say `legacy` if the report says `old`, or `HAL200` if it says `new`. Please include these lines from the report so we can check which format your Mac uses.

- `os-fw-version` and `system-fw-version`
- `GPU features` and `M3 launch format`

| Chip | How useful right now |
| --- | --- |
| M3 Pro | The best one to start with. We have a build ready to try. |
| M3 | Useful. Its GPU may need extra care that the M3 Pro's doesn't. |
| M3 Max | Useful, but its Linux graphics support is very new. |
| M3 Ultra | Too early. Its Linux graphics support isn't finished. |

If you're willing to try test builds later, say so in your issue and we'll reply there when one is ready.
