import tempfile
import unittest
from pathlib import Path

from trace_report import report


PREFIX = "[ggml-agx comm direct] "
BASE = PREFIX + "trace base rank=0 mono_ns=10000000\n"
SUMMARY = PREFIX + "rank=0 exchanges=2 gpu=2 host_chunks=0\n"
TIMELINE = """slice 0 1 kernel:1,1,1*1
queue 10000000 0 1 0 0
submit 10000000 10500000 1
compute 9500000 12500000 20 1
drain 12300000 14000000
"""


def row(seq, start, end, size):
    return (PREFIX + f"trace rank=0 seq={seq} enq_start=0.0 enq_mid=0.0 enq_end=0.0 mark=0.0 "
            f"xchg_start={start:.1f} xchg_end={end:.1f} bell=0.0 freed=0.0 caller_cpu=0.0 gpu=1 bytes={size}\n")


ROWS = row(0, -100, 2100, 65536) + row(1, 1900, 3000, 65537)


class TraceReportTests(unittest.TestCase):
    def run_report(self, timeline=TIMELINE, stderr=BASE + ROWS + SUMMARY):
        with tempfile.TemporaryDirectory() as scratch:
            timeline_path = Path(scratch, "timeline")
            stderr_path = Path(scratch, "stderr")
            timeline_path.write_text(timeline)
            stderr_path.write_text(stderr)
            return report(timeline_path, stderr_path)

    def test_reports_union_and_overlap_with_signed_offsets(self):
        result = self.run_report()
        self.assertIn("Rank 0", result)
        self.assertIn("2 records, 131073 recorded bytes, 3.1000 ms", result)
        self.assertIn("Small (≤64 KiB): 1 records, 65536 recorded bytes, 2.2000 ms", result)
        self.assertIn("Large (>64 KiB): 1 records, 65537 recorded bytes, 1.1000 ms", result)
        self.assertIn("compute: 1 intervals, 3.0000 ms union wall time, 2.6000 ms overlapping exchange", result)
        self.assertIn("submit: 1 intervals, 0.5000 ms union wall time, 0.5000 ms overlapping exchange", result)
        self.assertIn("drain: 1 intervals, 1.7000 ms union wall time, 0.7000 ms overlapping exchange", result)

    def test_rejects_missing_footer_and_incomplete_exchange_count(self):
        with self.assertRaisesRegex(ValueError, "missing exchange rows or final"):
            self.run_report(stderr=BASE + ROWS)
        with self.assertRaisesRegex(ValueError, "exchange trace incomplete"):
            self.run_report(stderr=BASE + row(0, 0, 100, 64) + SUMMARY)

    def test_rejects_mixed_and_partial_data(self):
        with self.assertRaisesRegex(ValueError, "exactly one rank"):
            self.run_report(stderr=BASE + ROWS + SUMMARY + BASE)
        with self.assertRaisesRegex(ValueError, "incomplete timeline"):
            self.run_report(timeline=TIMELINE.rstrip("\n"))
        with self.assertRaisesRegex(ValueError, "invalid monotonic interval"):
            self.run_report(stderr=BASE + row(0, 100, 0, 8) + SUMMARY)

    def test_flags_unobserved_host_event_kinds(self):
        result = self.run_report(timeline="compute 10000000 11000000 20 1\n")
        self.assertIn("submit: no intervals recorded", result)
        self.assertIn("Timeline data has no completeness marker", result)


if __name__ == "__main__":
    unittest.main()
