#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Static shader concurrency, rounding, and barrier-epoch verification tests."""
from __future__ import annotations

import math
import re
import unittest
from pathlib import Path

SHADERS_DIR = Path(__file__).resolve().parent.parent / "mlx" / "shaders"


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def _split_top_level_if_sections(src: str) -> list[str]:
    """Split a multi-variant .comp shader at top-level #if/#elif/#else/#endif blocks."""
    sections: list[str] = []
    cur: list[str] = []
    depth = 0
    for line in src.splitlines():
        s = line.strip()
        if s.startswith("#if"):
            if depth == 0 and cur:
                sections.append("\n".join(cur))
                cur = []
            depth += 1
        elif s.startswith("#elif") or s.startswith("#else"):
            if depth == 1:
                sections.append("\n".join(cur))
                cur = []
        elif s.startswith("#endif"):
            depth = max(0, depth - 1)
            if depth == 0 and cur:
                sections.append("\n".join(cur))
                cur = []
            continue
        cur.append(line)
    if cur:
        sections.append("\n".join(cur))
    return sections


def find_shared_war_hazards(shader_path: Path) -> list[str]:
    """Detect shared-memory arrays read then overwritten in the same barrier epoch.

    Catches REVIEW.md §3 where `sg_buf` was written for phase-1 max, read after
    barrier(), and overwritten for phase-2 sum without an intervening barrier().
    """
    src = _strip_comments(shader_path.read_text())
    hazards: list[str] = []
    for sec_idx, sec in enumerate(_split_top_level_if_sections(src)):
        shared_names = re.findall(r"\bshared\s+[A-Za-z0-9_]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[", sec)
        if not shared_names:
            continue
        main_pos = sec.find("void main()")
        if main_pos < 0:
            continue
        body = sec[main_pos:]
        epochs = re.split(r"\bbarrier\s*\(\s*\)\s*;", body)
        for arr in shared_names:
            write_pat = re.compile(rf"\b{re.escape(arr)}\s*\[[^\]]+\]\s*=")
            read_pat = re.compile(rf"\b{re.escape(arr)}\s*\[[^\]]+\](?!\s*=)")
            for ep_idx, ep in enumerate(epochs):
                reads = list(read_pat.finditer(ep))
                writes = list(write_pat.finditer(ep))
                if not reads or not writes:
                    continue
                # Bitonic sort pairs disjoint (i, ixj) per thread with barrier() after each step.
                if "ixj" in ep and arr in ("s_val", "s_idx"):
                    continue
                if reads[0].start() < writes[-1].start():
                    hazards.append(
                        f"{shader_path.name} (section {sec_idx}, epoch {ep_idx}): "
                        f"shared array '{arr}' read then overwritten without intervening barrier()"
                    )
    return hazards


class ShaderAuditTests(unittest.TestCase):
    def test_no_shared_memory_war_hazards_in_any_shader(self) -> None:
        shaders = sorted(SHADERS_DIR.glob("*.comp"))
        self.assertGreater(len(shaders), 0)
        all_hazards: list[str] = []
        for sp in shaders:
            all_hazards.extend(find_shared_war_hazards(sp))
        self.assertEqual(
            all_hazards, [], "Shared-memory WAR hazards found:\n" + "\n".join(all_hazards)
        )

    def test_no_packHalf2x16_in_any_shader(self) -> None:
        for sp in sorted(SHADERS_DIR.glob("*.comp")):
            clean = _strip_comments(sp.read_text())
            self.assertIsNone(
                re.search(r"\bpackHalf2x16\b", clean),
                f"{sp.name} must not use truncating packHalf2x16",
            )

    def test_reduce_router_softmax_uses_separate_max_and_sum_shared_arrays(self) -> None:
        src = _strip_comments((SHADERS_DIR / "reduce_router.comp").read_text())
        self.assertIn("shared float sg_max[4];", src)
        self.assertIn("shared float sg_sum[4];", src)
        self.assertNotIn("sg_buf", src)

    def test_softmax_adversarial_four_subgroup_schedule(self) -> None:
        """Model subgroup 0 reaching phase-2 sum store before subgroups 1..3 read phase-1 max."""
        src = _strip_comments((SHADERS_DIR / "reduce_router.comp").read_text())
        m = re.search(r"#elif\s+defined\(SOFTMAX\)(.*?)#elif\s+defined\(ARGPARTITION\)", src, re.S)
        self.assertIsNotNone(m)
        softmax_src = m.group(1)
        shared_arrays = re.findall(r"\bshared\s+float\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[4\]", softmax_src)
        self.assertGreaterEqual(len(shared_arrays), 1)
        # Adversarial schedule on 128 FP32 zeros:
        # Phase 1: all 4 subgroups write max=0.0, then pass barrier 1.
        # Subgroup 0 immediately reads max, sums 32 * exp(0) = 32.0, writes sum slot 0.
        # Subgroups 1..3 then read max slots and compute their sums.
        x = [0.0] * 128
        if len(shared_arrays) == 1:
            max_buf = [0.0, 0.0, 0.0, 0.0]
            sum_buf = max_buf  # aliased (buggy)
        else:
            max_buf = [0.0, 0.0, 0.0, 0.0]
            sum_buf = [0.0, 0.0, 0.0, 0.0]
        row_max = [0.0] * 4
        # Subgroup 0 runs ahead of subgroups 1..3
        row_max[0] = max(max_buf)
        sum_buf[0] = sum(math.exp(x[i] - row_max[0]) for i in range(0, 32))
        for sg in (1, 2, 3):
            row_max[sg] = max(max_buf)
            sum_buf[sg] = sum(math.exp(x[i] - row_max[sg]) for i in range(sg * 32, (sg + 1) * 32))
        inv_sum = 1.0 / sum(sum_buf)
        out = [math.exp(x[i] - row_max[i // 32]) * inv_sum for i in range(128)]
        expected = 1.0 / 128.0
        max_err = max(abs(v - expected) for v in out)
        self.assertLess(max_err, 1e-7, f"Softmax 4-subgroup race corrupted outputs: out[0]={out[0]}, out[32]={out[32]}")

    def test_vk_to_agx_handoff_checks_encoder_idle_for_pending_event_waits(self) -> None:
        """REVIEW.md §2: cb_vk_flush_export_sync_fd must check enc.idle(), not only enc.synchronized()."""
        hook = (Path(__file__).resolve().parent.parent / "overlay" / "agx_bridge_hook.cpp").read_text()
        m = re.search(r"int\s+cb_vk_flush_export_sync_fd\s*\([^)]*\)\s*\{(.*?)\n\}", hook, re.S)
        self.assertIsNotNone(m)
        body = m.group(1)
        self.assertIn("enc.idle()", body, "cb_vk_flush_export_sync_fd must check enc.idle() so pending Event::wait semaphores are not dropped")
        self.assertNotRegex(body, r"if\s*\(\s*enc\.synchronized\(\)\s*\)")

    def test_concatenate_uses_atomic_try_eval_concat(self) -> None:
        """REVIEW.md §15: Concatenate must resolve/record all slices atomically via try_eval_concat."""
        hook = (Path(__file__).resolve().parent.parent / "overlay" / "agx_bridge_hook.cpp").read_text()
        m = re.search(r"dynamic_cast<Concatenate\*>\(&arr\.primitive\(\)\)(.*?)dynamic_cast<Reduce\*>", hook, re.S)
        self.assertIsNotNone(m)
        body = m.group(1)
        self.assertIn("try_eval_concat", body, "Concatenate must use atomic try_eval_concat")
        self.assertNotIn("try_eval_copy_strided", body, "Concatenate must not loop over partial try_eval_copy_strided calls")

    def test_comm_mlx_no_same_dispatch_fail_word_race(self) -> None:
        """B.8: COMM_COPY_RAW and COMM_ADD must never write w[C_FAIL] in the same dispatch that reads w[C_FAIL]."""
        src = _strip_comments((SHADERS_DIR / "comm_mlx.comp").read_text())
        for sec_name, pat in (
            ("COMM_COPY_RAW", r"#elif\s+defined\(COMM_COPY_RAW\)(.*?)#elif\s+defined\(COMM_MARK\)"),
            ("COMM_ADD", r"#elif\s+defined\(COMM_ADD\)(.*)\Z"),
        ):
            m = re.search(pat, src, re.S)
            self.assertIsNotNone(m, f"section {sec_name} not found")
            body = m.group(1)
            self.assertIsNone(
                re.search(r"\bw\s*\[\s*C_FAIL\s*\]\s*=", body),
                f"{sec_name} must not write w[C_FAIL] while other lanes read w[C_FAIL]",
            )
            self.assertIn("w[C_STALE_FAIL]", body, f"{sec_name} must publish stale-header faults to disjoint w[C_STALE_FAIL]")

    def test_per_channel_gdn_explicit_refusal_no_scalar_fallback(self) -> None:
        """C.11: Per-channel T=1 GDN must refuse explicitly and never route to scalar decode shader."""
        root = Path(__file__).resolve().parent.parent
        hook = (root / "overlay" / "agx_bridge_hook.cpp").read_text()
        self.assertIn(
            'if (!raw_gates && a_or_g.ndim() == 4)',
            hook,
            "agx_bridge_hook.cpp must explicitly refuse per-channel T=1 GDN",
        )
        self.assertIn(
            'throw std::invalid_argument(',
            hook,
            "agx_bridge_hook.cpp must throw on per-channel T=1 GDN instead of falling back",
        )
        patch = (root / "overlay" / "omarchy-mlx-v0.7.58-agx-hook.patch").read_text()
        self.assertIn(
            "(g.dtype() == bfloat16 && g.ndim() == 3)",
            patch,
            "overlay patch must exclude g.ndim()==4 from scalar T=1 decode_shape in primitives.cpp",
        )


if __name__ == "__main__":
    unittest.main()
