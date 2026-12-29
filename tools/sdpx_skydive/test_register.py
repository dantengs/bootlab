"""Standalone CLI checks. The ELF signatures are synthetic and never executed."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest

from experiments import site_switches

SCRIPT = Path(__file__).resolve().with_name("register.py")
SCHUR_MARKERS = b"BOOTLAB_SDPX_IFMA batches=\0BOOTLAB_SCHUR_Q\0BOOTLAB_SCHUR_TRSM\0BOOTLAB_SCHUR_CHOL\0"
PC_MARKERS = b"BOOTLAB_PC_MPI\0BOOTLAB_PC_IFMA\0"
XY_KEYS = ("BOOTLAB_STEP_REFINE", "BOOTLAB_PAIR_IFMA", "BOOTLAB_X_IFMA")
XY_MODES = ("refine", "pair", "xy")


class Register(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.base = self.root / "base"
        self.new = self.root / "copy"
        (self.base / "bench").mkdir(parents=True)
        (self.base / "bench" / "row").write_bytes(b"sample")
        (self.base / "setup.sh").write_bytes(b"#!/bin/sh\n")
        self.binary = self.root / "feature_3.0sky"
        self.binary.write_bytes(b"\x7fELF\x00BOOTLAB_SDPX_STEP calls=\x00BOOTLAB_SDPX_DOT hits=\x00")
        self.binary.chmod(0o755)
        self.sha = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        self.original = (f'binds = [{json.dumps(str(self.root))}]\n'
                         'dynamical_sdp = "stock_3.0sky"\nsetup = "setup.sh"\n'
                         '[env] # keep\nOMP_NUM_THREADS = "1"\n[mpi]\ntransport = "ib"\n')
        self.source = self.base / "site.toml"
        self.source.write_bytes(self.original.encode())

    def cli(self, action, mode="both", *, dest=None, sha=None, ok=True, use_binary=True):
        cmd = [sys.executable, "-B", str(SCRIPT), action]
        if action == "create":
            cmd.append(str(self.base))
        cmd.extend([str(dest or self.new), "--sha256", sha or self.sha])
        if use_binary:
            cmd.extend(["--binary", str(self.binary)])
        if mode is not None:
            cmd.extend(["--mode", mode])
        result = subprocess.run(cmd, cwd=self.root, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0 if ok else 2, result.stderr)
        if ok:
            return json.loads(result.stdout)
        return result.stderr

    def test_modes_and_original(self):
        for mode, bits in (("off", "00"), ("step", "10"), ("dot", "01"), ("both", "11")):
            with self.subTest(mode=mode):
                dest = self.root / mode
                receipt = self.cli("create", mode, dest=dest)
                self.assertEqual(self.cli("verify", mode, dest=dest), receipt)
                cfg = tomllib.loads((dest / "site.toml").read_text())
                self.assertEqual(cfg["env"], {"OMP_NUM_THREADS": "1", "BOOTLAB_SDPX_STEP": bits[0],
                                               "BOOTLAB_SDPX_DOT": bits[1]})
                self.assertEqual(cfg["dynamical_sdp"], str(self.binary))
                self.assertEqual(cfg["dynamical_sdp_sha256"], self.sha)
                self.assertEqual(cfg["mpi"], {"transport": "ib"})
                self.assertEqual((dest / "bench" / "row").read_bytes(), b"sample")
                self.assertEqual((dest / "setup.sh").read_bytes(), b"#!/bin/sh\n")
        self.assertEqual(self.source.read_bytes(), self.original.encode())
        self.assertEqual(sorted(p.name for p in self.base.iterdir()), ["bench", "setup.sh", "site.toml"])

    def test_memory_transport_needs_reader(self):
        self.source.write_text(self.original + '\n[generators.sdpx-o2]\ntransport = "memory"\n')
        self.assertIn("SDPX panel reader", self.cli("create", ok=False))
        self.binary.write_bytes(self.binary.read_bytes() + b"BootLab memory panel is unavailable")
        digest = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        self.cli("create", sha=digest)
        self.cli("verify", sha=digest)

    def test_resident_needs_session_protocol(self):
        self.source.write_text(self.original + '\n[generators.sdpx-o2]\ntransport = "memory"\nexecution = "resident"\n')
        self.binary.write_bytes(self.binary.read_bytes() + b"BootLab memory panel is unavailable")
        digest = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        self.assertIn("session solver", self.cli("create", sha=digest, ok=False))
        self.binary.write_bytes(self.binary.read_bytes() + b"BootLab session unavailable")
        digest = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        self.cli("create", sha=digest)
        self.cli("verify", sha=digest)

    def test_ifma_build_all_modes(self):
        old = self.binary.read_bytes()
        self.binary = self.root / "batch_3.0sky"
        self.binary.write_bytes(old + b"BOOTLAB_SDPX_IFMA batches=\x00")
        self.binary.chmod(0o755)
        self.sha = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        for mode, bits in (("off", "000"), ("step", "100"), ("dot", "010"), ("both", "110"), ("ifma", "111")):
            with self.subTest(mode=mode):
                dest = self.root / mode
                receipt = self.cli("create", mode, dest=dest)
                self.assertEqual(self.cli("verify", mode, dest=dest), receipt)
                flags = {"BOOTLAB_SDPX_STEP": bits[0], "BOOTLAB_SDPX_DOT": bits[1], "BOOTLAB_SDPX_IFMA": bits[2]}
                self.assertEqual(receipt["switches"], flags)
                cfg = tomllib.loads((dest / "site.toml").read_text())
                self.assertEqual(cfg["env"], {"OMP_NUM_THREADS": "1", **flags})
        self.cli("verify", "both", dest=self.root / "ifma", ok=False)
        self.cli("verify", "ifma", dest=self.root / "both", ok=False)
        self.assertEqual(self.source.read_bytes(), self.original.encode())

    def test_ifma_requires_explicit_capable_binary(self):
        modes = ("ifma", "q", "trsm", "schur", "chol", "full", "pcscalar", "pc") + XY_MODES
        for action in ("create", "verify"):
            for mode in modes + ("off", "both", "step", "dot", "next", "wide", "window"):
                error = self.cli(action, mode, use_binary=False, ok=False)
                self.assertIn("--binary", error)
        for mode in modes:
            self.assertIn("BOOTLAB_SDPX_IFMA batches=", self.cli("create", mode, ok=False))
        self.binary.write_bytes(self.binary.read_bytes() + b"BOOTLAB_SDPX_IFMA\x00")
        self.sha = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        self.assertIn("BOOTLAB_SDPX_IFMA batches=", self.cli("create", "ifma", ok=False))
        self.assertFalse(self.new.exists())

    def test_schur_before_cholesky(self):
        with self.binary.open("ab") as f:
            f.write(b"BOOTLAB_SDPX_IFMA batches=\0BOOTLAB_SCHUR_Q\0BOOTLAB_SCHUR_TRSM\0BOOTLAB_SCHUR solves=\0")
        self.sha = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        for mode in ("chol", "full"):
            self.assertIn("BOOTLAB_SCHUR_CHOL", self.cli("create", mode, ok=False))
        receipt = self.cli("create", "schur")
        self.assertEqual(self.cli("verify", "schur"), receipt)
        self.assertNotIn("BOOTLAB_SCHUR_CHOL", receipt["switches"])
        self.assertEqual(len(receipt["switches"]), 5)

    def test_schur_build_all_modes(self):
        self.check_schur_modes(pc=False)
        for mode in ("pcscalar", "pc"):
            self.assertIn("BOOTLAB_PC_MPI", self.cli("create", mode, ok=False))
        self.assertFalse(self.new.exists())

    def test_pc_build_all_modes(self):
        self.check_schur_modes(pc=True)
        self.cli("verify", "full", dest=self.root / "pcscalar", ok=False)
        self.cli("verify", "pcscalar", dest=self.root / "pc", ok=False)
        self.cli("verify", "pc", dest=self.root / "pcscalar", ok=False)
        for mode in XY_MODES:
            self.assertIn("BOOTLAB_STEP_REFINE", self.cli("create", mode, ok=False))

    def test_xy_build_all_modes(self):
        self.check_schur_modes(pc=True, xy=True)
        for previous, mode in zip(("pc", "refine", "pair"), XY_MODES, strict=True):
            self.cli("verify", mode, dest=self.root / previous, ok=False)
            self.cli("verify", previous, dest=self.root / mode, ok=False)

    def check_schur_modes(self, *, pc, xy=False):
        modes = ("off", "step", "dot", "both", "ifma", "q", "trsm", "schur", "chol", "full")
        with self.binary.open("ab") as f:
            f.write(SCHUR_MARKERS)
            if pc:
                f.write(PC_MARKERS)
                modes += ("pcscalar", "pc")
            if xy:
                f.write(b"".join(k.encode()+b"\0" for k in XY_KEYS))
                modes += XY_MODES
        self.sha = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        for mode in modes:
            with self.subTest(mode=mode):
                dest = self.root / mode
                receipt = self.cli("create", mode, dest=dest)
                self.assertEqual(self.cli("verify", mode, dest=dest), receipt)
                full = mode in ("full", "pcscalar", "pc") + XY_MODES
                flags = {"BOOTLAB_SDPX_STEP": str(int(mode not in ("off", "dot"))),
                         "BOOTLAB_SDPX_DOT": str(int(mode not in ("off", "step"))),
                         "BOOTLAB_SDPX_IFMA": str(int(full or mode in ("ifma", "q", "trsm", "schur", "chol"))),
                         "BOOTLAB_SCHUR_Q": str(int(full or mode in ("q", "schur"))),
                         "BOOTLAB_SCHUR_TRSM": str(int(full or mode in ("trsm", "schur"))),
                         "BOOTLAB_SCHUR_CHOL": str(int(full or mode == "chol"))}
                if pc:
                    flags["BOOTLAB_PC_MPI"] = str(int(mode in ("pcscalar", "pc") + XY_MODES))
                    flags["BOOTLAB_PC_IFMA"] = str(int(mode in ("pc",) + XY_MODES))
                if xy:
                    bits = {"refine": "100", "pair": "110", "xy": "111"}.get(mode, "000")
                    flags.update(zip(XY_KEYS, bits, strict=True))
                self.assertEqual(receipt["switches"], flags)
                cfg = tomllib.loads((dest / "site.toml").read_text())
                self.assertEqual(cfg["env"], {"OMP_NUM_THREADS": "1", **flags})
        self.cli("verify", "ifma", dest=self.root / "schur", ok=False)
        self.cli("verify", "trsm", dest=self.root / "q", ok=False)
        self.cli("verify", "full", dest=self.root / "schur", ok=False)
        self.cli("verify", "schur", dest=self.root / "full", ok=False)
        self.assertEqual(self.source.read_bytes(), self.original.encode())

    def test_partial_build_requires_each_xy_switch(self):
        base = self.binary.read_bytes() + SCHUR_MARKERS + PC_MARKERS
        for i, missing in enumerate(XY_KEYS):
            with self.subTest(missing=missing):
                markers = b"".join(k.encode() + (b"_DEBUG\0" if k == missing else b"\0")
                                   for k in XY_KEYS)
                self.binary.write_bytes(base + markers)
                self.sha = hashlib.sha256(self.binary.read_bytes()).hexdigest()
                for mode in XY_MODES[i:]:
                    self.assertIn(missing, self.cli("create", mode, ok=False))
                dest = self.root / missing
                mode = ("pc", "refine", "pair")[i]
                receipt = self.cli("create", mode, dest=dest)
                self.assertEqual(self.cli("verify", mode, dest=dest), receipt)
                self.assertNotIn(missing, receipt["switches"])
                for key in XY_KEYS[i+1:]:
                    self.assertEqual(receipt["switches"][key], "0")
        self.assertFalse(self.new.exists())

    def test_partial_build_requires_each_pc_switch(self):
        base = self.binary.read_bytes() + SCHUR_MARKERS
        self.binary.write_bytes(base + b"BOOTLAB_PC_IFMA\0BOOTLAB_PC_MPI_DEBUG\0")
        self.sha = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        for mode in ("pcscalar", "pc"):
            self.assertIn("BOOTLAB_PC_MPI", self.cli("create", mode, ok=False))
        self.binary.write_bytes(base + b"BOOTLAB_PC_MPI\0BOOTLAB_PC_IFMA_DEBUG\0")
        self.sha = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        self.assertIn("BOOTLAB_PC_IFMA", self.cli("create", "pc", ok=False))
        self.assertFalse(self.new.exists())
        receipt = self.cli("create", "pcscalar")
        self.assertEqual(self.cli("verify", "pcscalar"), receipt)
        self.assertEqual(receipt["switches"]["BOOTLAB_PC_MPI"], "1")
        self.assertNotIn("BOOTLAB_PC_IFMA", receipt["switches"])

    def test_partial_build_requires_each_schur_switch(self):
        base = self.binary.read_bytes() + b"BOOTLAB_SDPX_IFMA batches=\0BOOTLAB_SCHUR solves=\0"
        self.binary.write_bytes(base)
        self.sha = hashlib.sha256(base).hexdigest()
        for mode in ("q", "trsm", "schur", "chol", "full"):
            self.cli("create", mode, ok=False)
        for supported, missing in (("q", "trsm"), ("trsm", "q"), ("chol", "q")):
            with self.subTest(supported=supported):
                marker = f"BOOTLAB_SCHUR_{supported.upper()}\0BOOTLAB_SCHUR_{missing.upper()}_DEBUG\0"
                self.binary.write_bytes(base + marker.encode())
                self.sha = hashlib.sha256(self.binary.read_bytes()).hexdigest()
                self.cli("create", supported, dest=self.root / supported)
                for mode in (missing, "schur", "full"):
                    error = self.cli("create", mode, ok=False)
                    self.assertIn("BOOTLAB_SCHUR_" + missing.upper(), error)
        self.assertFalse(self.new.exists())

    def test_no_implicit_mode_or_overwrite(self):
        self.cli("create", None, ok=False)
        self.cli("create", "stock", ok=False)
        self.cli("create", dest=self.base, ok=False)
        self.cli("create", dest=self.base / "inside", ok=False)
        self.assertFalse((self.base / "inside").exists())
        self.assertFalse(self.new.exists())
        self.cli("create")
        self.cli("create", "off", ok=False)
        self.cli("verify", None, ok=False)
        self.cli("verify", "step", ok=False)
        self.cli("verify")

    def test_missing_env_and_config_drift(self):
        self.source.write_bytes(self.original.split("[env]")[0].encode())
        self.cli("create")
        cfg = self.new / "site.toml"
        cfg.write_bytes(cfg.read_bytes().replace(b'BOOTLAB_SDPX_DOT = "1"', b'BOOTLAB_SDPX_DOT = "0"'))
        self.cli("verify", ok=False)

    def test_binary_drift_and_missing_switch(self):
        self.cli("create", sha="0" * 64, ok=False)
        self.assertFalse(self.new.exists())
        self.cli("create")
        self.binary.write_bytes(b"\x7fELF\x00BOOTLAB_SDPX_STEP calls=\x00BOOTLAB_SDPX_DOT\x00")
        self.cli("verify", ok=False)
        self.cli("create", dest=self.root / "bad", sha=hashlib.sha256(self.binary.read_bytes()).hexdigest(),
                 ok=False)

    def test_next_is_complete_and_opt_in(self):
        markers = SCHUR_MARKERS + PC_MARKERS + b"".join(k.encode()+b"\0" for k in XY_KEYS)
        self.binary.write_bytes(self.binary.read_bytes()+markers)
        self.sha = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        self.assertIn("BOOTLAB_OPT_REUSE", self.cli("create", "next", ok=False))
        with self.binary.open("ab") as stream:
            stream.write(b"".join(k.encode()+b"\0" for k in site_switches("off")))
        self.sha = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        for mode in ("next", "wide", "window", "xy", "off"):
            dest = self.root / mode
            data = self.cli("create", mode, dest=dest)
            self.assertEqual(self.cli("verify", mode, dest=dest), data)
            env = data["switches"]
            for k in ("REUSE", "BY", "BTX", "ASSEMBLY", "SF", "PF", "OVERLAP", "BASES", "XINVERSE"):
                self.assertEqual(env["BOOTLAB_OPT_"+k], str(int(mode in ("next", "wide", "window"))))
            for k in ("MIXED", "GUARD", "SKIP", "CAPTURE", "LIFT", "RIDGE", "PROFILE", "VERIFY"):
                self.assertEqual(env["BOOTLAB_OPT_"+k], "0")
            self.assertEqual(env["BOOTLAB_OPT_QT"], "3" if mode in ("next", "wide", "window") else "1")
            self.assertEqual(env["BOOTLAB_OPT_QWIDE"], str(int(mode in ("wide", "window"))))
            self.assertEqual(env["BOOTLAB_OPT_QWINDOW"], str(int(mode == "window")))
        self.cli("verify", "wide", dest=self.root / "window", ok=False)
        self.assertEqual(self.source.read_bytes(), self.original.encode())

    def test_conflicting_config(self):
        for text in (self.original.replace("[env]", '[env]\nAPPTAINERENV_BOOTLAB_OPT_SKIP = "1"'),
                     self.original.replace("[env]", '[env]\nSINGULARITYENV_BOOTLAB_SDPX_STEP = "1"'),
                     self.original.replace("[env]", '[env]\nBOOTLAB_SCHUR_VERIFY = "1"'),
                     self.original.replace("[env]", '[env]\nBOOTLAB_PC_VERIFY = "1"'),
                     self.original.replace("[env]", '[env]\nBOOTLAB_XY_VERIFY = "1"'),
                     self.original.replace(json.dumps(str(self.root)), '"/missing/bind"'),
                     self.original + '[generators.alt]\ndynamical_sdp = "alternate"\n',
                     'dynamical_sdp_sha256 = "other"\n' + self.original,
                     self.original.replace("[env]", '[env]\nBOOTLAB_SCHUR_Q = "1"'),
                     self.original.replace("[env]", '[env]\nBOOTLAB_SCHUR_TRSM = "1"'),
                     self.original.replace("[env]", '[env]\nBOOTLAB_SCHUR_CHOL = "1"'),
                     self.original.replace("[env]", '[env]\nBOOTLAB_PC_MPI = "1"'),
                     self.original.replace("[env]", '[env]\nBOOTLAB_PC_IFMA = "1"'),
                     self.original.replace("[env]", '[env]\nBOOTLAB_STEP_REFINE = "1"'),
                     self.original.replace("[env]", '[env]\nBOOTLAB_PAIR_IFMA = "1"'),
                     self.original.replace("[env]", '[env]\nBOOTLAB_X_IFMA = "1"'),
                     self.original.replace("[env]", '[env]\nBOOTLAB_OPT_MIXED = "1"'),
                     self.original.replace("[env]", '[env]\nBOOTLAB_SDPX_IFMA = "1"'),
                     self.original.replace("[env]", '[env]\nBOOTLAB_SDPX_STEP = "1"')):
            self.source.write_bytes(text.encode())
            self.cli("create", ok=False)
            self.assertFalse(self.new.exists())


if __name__ == "__main__":
    unittest.main()
