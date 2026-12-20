"""Artificial gen5/PMP and 3.0sky directory fixtures; no solver required."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bootlab import execute, skydive_step, sparse_perturbations


class SparseGrid(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sdp, self.logs = self.root / "sdp", self.root / "logs"
        self.parts = [self.part("obj", {"objective": ["0", "1"]}),
                      self.part("norm", {"normalization": ["1", "0"]})]
        self.parts += [self.matrix(str(i)) for i in range(5)]
        self.lists = {}
        self.manifest("c", self.parts)
        self.manifest("plus_0", self.parts[:3] + [self.matrix("A")] + self.parts[4:6] + [self.matrix("B")])
        self.calls = []

    def part(self, name, value):
        part = self.root / (name + ".json")
        part.write_text(json.dumps(value))
        return part

    def matrix(self, name, count=1):
        return self.part(name, {"PositiveMatrixWithPrefactorArray": [{"tag": name}] * count})

    def manifest(self, name, parts):
        nsv = self.root / (name + ".nsv")
        nsv.write_bytes(b"".join(os.fsencode(p) + b"\0" for p in parts))
        self.lists[name] = nsv

    def convert(self, **kwargs):
        return sparse_perturbations.convert(self.lists, self.sdp, self.logs, 785, self.build, **kwargs)

    def build(self, lists, logs):
        outputs, counts = {}, {}
        for name, manifest in lists.items():
            path = self.sdp / name
            if path.exists():
                shutil.rmtree(path)
            path.mkdir(parents=True)
            obj, norm, *parts = [json.loads(Path(os.fsdecode(p)).read_bytes())
                                 for p in manifest.read_bytes().split(b"\0") if p]
            tags = [block["tag"] for part in parts for block in part["PositiveMatrixWithPrefactorArray"]]
            (path / "objectives.json").write_text(json.dumps(obj))
            (path / "normalization.json").write_text(json.dumps(norm))
            for i, tag in enumerate(tags):
                (path / f"block_info_{i}.json").write_text('{"num_points":1,"dim":1}')
                (path / f"block_data_{i}.bin").write_bytes(tag.encode())
            command = f"pmp2sdp_3.0sky --precision 785 --input {manifest} --output {path}"
            (path / "control.json").write_text(json.dumps(dict(command=command, num_blocks=len(tags))))
            counts[name] = len(tags)
            outputs[name] = path
        self.calls.append((logs, counts))
        return outputs

    def audit(self):
        return json.loads((self.logs / "sparse-perturbations.json").read_bytes())["directions"]

    def test_noncontiguous_indices_multiple_directions_and_full_command(self):
        self.manifest("plus_1", [*self.parts[:2], self.matrix("C"), *self.parts[3:]])
        self.manifest("plus_2", [*self.parts[:2], *(self.matrix("D" + str(i)) for i in range(5))])
        sdps = self.convert()
        self.assertEqual(self.calls, [(self.logs, {"c": 5, "plus_0": 2, "plus_1": 1, "plus_2": 5})])
        self.assertEqual(self.audit()["plus_0"], dict(mode="sparse", linked=3, changed=[1, 4]))
        self.assertEqual(self.audit()["plus_1"]["changed"], [0])
        self.assertEqual(self.audit()["plus_2"]["mode"], "dense")
        for name, expected in (("plus_0", "0A23B"), ("plus_1", "C1234")):
            control = json.loads((sdps[name] / "control.json").read_bytes())
            self.assertEqual(control["num_blocks"], 5)
            self.assertTrue(control["command"].endswith(f" --input {self.lists[name]} --output {sdps[name]}"))
            self.assertEqual({p.name for p in sdps[name].iterdir()}, {p.name for p in sdps["c"].iterdir()})
            for i, value in enumerate(expected):
                f = sdps[name] / f"block_data_{i}.bin"
                self.assertEqual(f.read_bytes(), value.encode())
                self.assertEqual(f.samefile(sdps["c"] / f.name), i not in self.audit()[name]["changed"])

    def test_global_parts_must_be_shared(self):
        for i, key in enumerate(("objective", "normalization")):
            parts = self.parts.copy()
            parts[i] = self.part("other" + key, {key: ["2", "3"]})
            parts[3] = self.matrix("different")
            self.manifest("plus_" + str(i), parts)
        self.convert()
        self.assertEqual(self.calls[0][1], dict(c=5, plus_0=5, plus_1=5))
        self.assertTrue(all(d["mode"] == "dense" for d in self.audit().values()))

    def test_nonstandard_converter_uses_original_manifest(self):
        self.convert(program="another_converter")
        self.assertEqual(self.calls[0][1]["plus_0"], 5)

    def test_multiple_blocks_per_part_force_dense_replay(self):
        self.manifest("c", self.parts[:2] + [self.matrix("two", count=2)] + self.parts[3:])
        self.manifest("plus_0", self.parts[:2] + [self.root / "two.json", self.matrix("A")] + self.parts[4:])
        self.convert()
        self.assertEqual([r["plus_0"] for _, r in self.calls], [1, 6])
        self.assertEqual(self.calls[1][0], self.logs / "sparse-fallback")
        self.assertEqual(self.audit()["plus_0"]["mode"], "dense")

    def test_empty_plus_two_blocks_cannot_mask_bad_offsets(self):
        self.manifest("c", self.parts[:2] + [self.matrix("empty", 0), self.matrix("two", 2)] + self.parts[4:])
        self.convert()
        self.assertEqual(self.calls[0][1]["plus_0"], 5)
        self.assertEqual(self.audit()["plus_0"]["mode"], "dense")

    def test_no_hardlinks_uses_dense_replay(self):
        with patch.object(os, "link", side_effect=OSError("unsupported")):
            sdps = self.convert()
        self.assertEqual([r["plus_0"] for _, r in self.calls], [2, 5])
        self.assertFalse((sdps["plus_0"] / "block_data_3.bin").samefile(sdps["c"] / "block_data_3.bin"))

    def test_bad_partial_layout_or_global_data_never_published(self):
        for file in ("block_info_1.json", "normalization.json", "objectives.json"):
            with self.subTest(file=file):
                def build(lists, logs):
                    sdps = self.build(lists, logs)
                    if logs == self.logs:
                        (sdps["plus_0"] / file).write_text("{}")
                    return sdps

                sparse_perturbations.convert(self.lists, self.sdp, self.logs, 785, build)
                self.assertEqual(self.calls[-1][1]["plus_0"], 5)
                self.assertEqual(self.audit()["plus_0"]["mode"], "dense")

    def test_converter_failure_propagates(self):
        with patch.object(self, "build", side_effect=execute.StepFailed("oom")) as build:
            with self.assertRaises(execute.StepFailed):
                self.convert()
            self.assertEqual(build.call_count, 1)

    def test_skydive_step_opt_in(self):
        run = SimpleNamespace(node=SimpleNamespace(multi=False), opts={}, p=SimpleNamespace(builtin=False),
                              wide=False, pmp2sdp="pmp2sdp_3.0sky")

        def build(r, n, manifests, root, logs, prec):
            return self.build(manifests, logs)

        with patch.object(skydive_step, "_build_sdps", build):
            for enable, multi in ((False, False), (True, True), (True, False)):
                run.opts["sparse_perturbations"], run.node.multi = enable, multi
                skydive_step.build_sdps(run, 1, self.lists, self.sdp, self.logs, 785)
        self.assertEqual([r["plus_0"] for _, r in self.calls], [5, 5, 2])
