"""Read the same per-SoC policy as the native AGX runtime."""
from dataclasses import dataclass, field
from pathlib import Path
import re

TABLE = Path(__file__).resolve().parent / "agx-runtime" / "chips.def"
# Shared algorithms each have a build flag and a launcher flag with the
# same name. They require neither a new model profile nor per-chip tiles.
ALGORITHMS = ("VERIFY_FUSE", "VERIFY_FUSE2", "VERIFY_FUSE3", "WEIGHTED8",
              "PREFILL_HC", "PREFILL_SHARED", "FAST_SEL", "SHARED_GATE")
# Explicit switches available across profiles, independent of a pack's tuning defaults.
MANUAL_KERNELS = ("FAST_DENSE",)
FEATURES = ("GPU_DIRECT", "DEFER", "BARRIER", "ELIDE_BARRIERS", "JOIN_CDM", "CACHE",
            "FUSIONS", *ALGORITHMS, "KERNEL_TUNING", *MANUAL_KERNELS)
COVERAGE = {"MODEL": "tested with a model", "NO_MODEL": "tested without a model", "UNTESTED": "untested"}


@dataclass(frozen=True)
class Evidence:
    coverage: str
    source: str

    def __str__(self):
        return f"{COVERAGE[self.coverage]} ({self.source})"


@dataclass(frozen=True)
class Capability:
    policy: str
    evidence: tuple[Evidence, ...]


@dataclass
class Chip:
    soc: str
    name: str
    target: str
    access: str
    evidence: Evidence
    features: dict[str, Capability] = field(default_factory=dict)

    def policy(self, feature):
        return self.features[feature].policy

    def enabled(self, feature):
        return self.policy(feature) in ("AUTO", "PENDING")


def read_table(path=TABLE):
    """Reject malformed or ambiguous records instead of silently dropping a guard."""
    targets, chips, evidence = [], {}, {}
    text = re.sub(r"/\*.*?\*/", "", path.read_text(), flags=re.S)
    for line in text.splitlines():
        if not line.strip():
            continue
        if m := re.fullmatch(r"TARGET\((\w+), 0x[0-9a-f]+, \d+\)", line):
            if m[1] not in targets:
                targets.append(m[1])
                continue
        elif m := re.fullmatch(r'EVIDENCE\((\w+), (\w+), "([^"]+)"\)', line):
            if m[1] not in evidence and m[2] in COVERAGE:
                evidence[m[1]] = Evidence(m[2], m[3])
                continue
        elif m := re.fullmatch(r"""CHIP\(0x([0-9a-f]{4}), \d+, '\w', \d+, (\w+), """
                               r'(TESTED|OPT_IN), "([^"]+)", (\w+)\)', line):
            soc, target, access, name, proof = m.groups()
            if soc not in chips and target in targets and proof in evidence:
                chips[soc] = Chip("t" + soc, name, target, access, evidence[proof])
                continue
        elif m := re.fullmatch(r"CAP\(0x([0-9a-f]{4}), (\w+), (AUTO|PENDING|EXPERIMENTAL|OFF), (\w+(?:, \w+)*)\)", line):
            soc, feature, policy, proof = m.groups()
            refs = proof.split(", ")
            chip = chips.get(soc)
            if (chip and feature in FEATURES and feature not in chip.features and all(r in evidence for r in refs)
                    and (policy not in ("AUTO", "PENDING") or any(evidence[r].coverage != "UNTESTED" for r in refs))
                    and (policy != "PENDING" or feature in ALGORITHMS)
                    and (feature not in MANUAL_KERNELS or policy in ("OFF", "EXPERIMENTAL"))
                    and (chip.access == "TESTED" or policy == "OFF"
                         or (feature, policy) == ("KERNEL_TUNING", "EXPERIMENTAL"))):
                chip.features[feature] = Capability(policy, tuple(evidence[r] for r in refs))
                continue
        raise ValueError(f"invalid or duplicate entry in {path}: {line}")
    if not chips or "NO_TEST" not in evidence or evidence["NO_TEST"].coverage != "UNTESTED":
        raise ValueError(f"incomplete chip table in {path}")
    for chip in chips.values():
        for feature in FEATURES:
            chip.features.setdefault(feature, Capability("OFF", (evidence["NO_TEST"],)))
    return targets, {chip.soc: chip for chip in chips.values()}


TARGETS, CHIPS = read_table()


def preview_chip(target):
    """An offline target preview can use a policy only if it is unambiguous."""
    candidates = [c for c in CHIPS.values() if c.target == target]
    tested = [c for c in candidates if c.access == "TESTED"]
    if len(tested) == 1:
        return tested[0]
    if candidates and not tested:
        # Only use a shared policy if there is no ambiguity between chips.
        if any(c.features != candidates[0].features for c in candidates):
            raise ValueError(f"no unique preview policy for {target}")
        return candidates[0]
    raise ValueError(f"no unique preview policy for {target}")


def describe(soc=None):
    if soc:
        c = CHIPS[soc]
        print(f"{c.name} ({c.soc}, {c.target}, {c.access})  {c.evidence}")
        if any(c.policy(f) == "PENDING" for f in FEATURES):
            print("PENDING means enabled for testing, pending validation of this build.")
        for feature in FEATURES:
            cap = c.features[feature]
            scope = "group" if feature == "GPU_DIRECT" else "algorithm" if feature in ALGORITHMS else "local"
            prefix = f"{feature:16} {scope:9}  {cap.policy:12}  "
            print(prefix + ("\n" + " " * len(prefix)).join(map(str, cap.evidence)))
    else:
        print("SoC    Chip     Pack   Access   GPU-direct     Model testing")
        for c in CHIPS.values():
            print(f"{c.soc}  {c.name:7}  {c.target}   {c.access:7}  {c.policy('GPU_DIRECT'):13}  {c.evidence}")
        print("Use --chip t6040 (or another SoC) for all features and their evidence.")
    print("GPU-direct needs agreement from every rank. One host-staged rank makes the whole group host-staged.")
