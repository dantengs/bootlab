"""Synthetic checkpoint provenance and compatibility checks."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bootlab import feasibility  # noqa: E402
from bootlab.checkpoint_store import limbs  # noqa: E402


class CheckpointSource(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.tmp)
        self.sdp = self.root / "sdp"
        self.sdp.mkdir()
        (self.sdp / "objectives.json").write_bytes(b"synthetic SDP")
        self.manifest = feasibility.sdp_manifest(self.sdp)
        self.ck = self.root / "checkpoint"
        self.ck.mkdir()
        self.item = {"id": 0, "x": ["0.5"]}
        self.node = SimpleNamespace(node_type="cpu", host="node")
        self.receipt = {**self.item, "sdp_sha256": self.manifest, "sdp_path": str(self.sdp),
                        "layout": {"nodes": 1, "node_type": "cpu", "procs": 1, "precision": 785}}
        self.metadata = {"current": 1, "options": {"precision": "785", "sdpDir": str(self.sdp)}}
        (self.ck / "checkpoint.json").write_text(json.dumps(self.metadata))
        (self.ck / "checkpoint_1_0").write_bytes(struct.pack('<qq', 1, 1) + bytes(12 + 8 * limbs(785)))
        self.receipt["checkpoint"] = feasibility.checkpoint_fingerprint(self.ck, self.receipt, self.node, 1, 785)

    def check(self, receipt=None, manifest=None, node=None, procs=1, bits=785):
        return feasibility.interrupted_checkpoint(self.ck, receipt or self.receipt, self.item,
                                                  manifest or self.manifest, node or self.node, procs, bits)

    def test_valid_synthetic_generation_and_old_receipt(self):
        before = (self.ck / "checkpoint_1_0").read_bytes()
        self.assertEqual(self.check(), 1)
        self.assertEqual((self.ck / "checkpoint_1_0").read_bytes(), before)
        self.assertIsNone(self.check(receipt={"id": 0, "x": ["0.5"]}))

    def test_equal_length_payload_corruption_is_not_accepted(self):
        rank = self.ck / "checkpoint_1_0"
        data = bytearray(rank.read_bytes())
        data[-1] = 1
        rank.write_bytes(data)
        self.assertIsNone(self.check())

    def test_multi_rank_resume_needs_the_original_block_timings(self):
        self.receipt["layout"]["procs"] = 2
        (self.ck / "checkpoint_1_1").write_bytes((self.ck / "checkpoint_1_0").read_bytes())
        timings = self.ck / "block_timings"
        timings.write_text("1\n2\n")
        self.receipt["checkpoint"] = feasibility.checkpoint_fingerprint(self.ck, self.receipt, self.node, 2, 785)
        self.assertEqual(self.check(procs=2), 1)
        timings.write_text("2\n1\n")
        self.assertIsNone(self.check(procs=2))
        timings.unlink()
        self.assertIsNone(self.check(procs=2))
        self.assertIsNone(feasibility.checkpoint_fingerprint(self.ck, self.receipt, self.node, 2, 785))

    def test_changed_sdp_or_missing_rank(self):
        (self.sdp / "objectives.json").write_bytes(b"different SDP")
        self.assertIsNone(self.check(manifest=feasibility.sdp_manifest(self.sdp)))
        (self.ck / "checkpoint_1_0").unlink()
        self.assertIsNone(self.check())

    def test_bad_layout_precision_and_truncated_rank(self):
        self.assertIsNone(self.check(node=SimpleNamespace(node_type="other", host="node")))
        self.assertIsNone(self.check(procs=2))
        self.assertIsNone(self.check(bits=768))
        self.metadata["options"]["precision"] = "768"
        (self.ck / "checkpoint.json").write_text(json.dumps(self.metadata))
        self.assertIsNone(self.check())
        self.metadata["options"]["precision"] = "785"
        (self.ck / "checkpoint.json").write_text(json.dumps(self.metadata))
        (self.ck / "checkpoint_1_0").write_bytes(struct.pack('<qq', 1, 1))
        self.assertIsNone(self.check())

    def test_wrong_source_or_extra_rank(self):
        self.metadata["options"]["sdpDir"] = "another SDP"
        (self.ck / "checkpoint.json").write_text(json.dumps(self.metadata))
        self.assertIsNone(self.check())
        self.metadata["options"]["sdpDir"] = str(self.sdp)
        (self.ck / "checkpoint.json").write_text(json.dumps(self.metadata))
        (self.ck / "checkpoint_1_1").write_bytes(struct.pack('<qq', 0, 0))
        self.assertIsNone(self.check())


if __name__ == "__main__":
    unittest.main()
