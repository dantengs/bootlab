"""Search tests with exact answers, independent of the physical model providers."""
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal as D
from io import StringIO
from pathlib import Path
import runpy
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bootlab import navigator as nav


class Ellipsoid:
    """N = sum (x_i / scale_i)^2 - 1. Coordinates need not be dimensionless."""
    has_gradient = True

    def __init__(self, **start):
        self.axes = {k: nav.Axis(v, -100, 100, 2**i, "1e-6") for i, (k, v) in enumerate(start.items())}
        self.history = []

    def contains(self, point):
        return True

    def sample(self, x, gradient):
        v = sum((z/self.axes[k].scale)**2 for k, z in x.items())-1
        g = {k: 2*x[k]/self.axes[k].scale**2 for k in gradient}
        return nav.Sample(x, v, D(0), "Solved", {"source": "analytic"}, g)

    def evaluate(self, points, *, gradient, cold, witness):
        self.history.append((points, gradient, cold, witness))
        return [self.sample(p, gradient) for p in points]


class Search(unittest.TestCase):
    def test_public_provider_example(self):
        path = Path(__file__).resolve().parents[1] / "examples/navigator/ellipsoid.py"
        with redirect_stdout(StringIO()):
            scope = runpy.run_path(str(path), run_name="__main__")
        self.assertTrue(scope["result"]["verified"][0]["curvature_pivots"])
        self.assertEqual(len(scope["arc"]["verified"]), 4)

    def test_point_with_and_without_gradient(self):
        for provided in (True, False):
            m = Ellipsoid(a="0.5", b=1, c=-2, d=4)
            m.has_gradient = provided
            r = nav.run(m, nav.Task("point"))
            self.assertEqual(r["verified"][0]["value"], 0)
            self.assertEqual(r["verified"][0]["gradient"], dict(a=1, b=D(".5"), c=D("-.25"), d=D(".125")))
            self.assertEqual([len(q) for q, *_ in m.history], [1 if provided else 9, 17])
            self.assertTrue(m.history[-1][2])

    def test_interior_from_outside(self):
        m = Ellipsoid(d="3.25", gap="-2.5", r=1)
        ans = nav.run(m, nav.Task("interior"))
        self.assertLess(ans["verified"][0]["value"], 0)
        self.assertGreater(ans["search_evaluations"], 1)
        self.assertEqual(m.history[-1][2:], (True, True))

    def test_ray_uses_physical_units(self):
        m = Ellipsoid(x=0, y=0, z=0)
        task = nav.Task("slice", {"z": 16, "x": -3})
        ans = nav.run(m, task)
        pt = ans["verified"][0]["point"]
        self.assertLess(abs(pt["x"]+D(".6")), D("1e-9"))
        self.assertLess(abs(pt["z"]-D("3.2")), D("1e-9"))
        self.assertEqual(pt["y"], 0)
        self.assertEqual(len(ans["verified"][0]["probes"]), 2)
        verify = nav.run(m, task, candidates=ans["candidates"])
        self.assertEqual(verify["search_evaluations"], 0)

    def test_extremum_support_function_all_dimensions(self):
        for maximize in (False, True):
            for analytic in (False, True):
                m = Ellipsoid(alpha="0.05", beta="-.2", mu="1.1", angle=2)
                m.has_gradient = analytic
                a = {"alpha": 3, "beta": -2, "angle": "1.25"}
                task = nav.Task("extremum", a, maximize=maximize)
                ans = nav.run(m, task)
                result = ans["verified"][0]
                self.assertEqual(len(result["curvature_pivots"]), 3)
                self.assertTrue(all(x > 0 for x in result["curvature_pivots"]))
                den = D(125).sqrt()
                for k, ax in m.axes.items():
                    expected = (1 if maximize else -1)*D(a.get(k, 0))*ax.scale**2/den
                    self.assertLess(abs(result["point"][k]-expected), D("1e-4"))

    def test_one_dimension(self):
        m = Ellipsoid(x=0)
        self.assertEqual(nav.run(m, nav.Task("extremum", {"x": 1}))["verified"][0]["point"]["x"], -1)

    def test_inactive_axis_never_varies_even_in_probes(self):
        m = Ellipsoid(x=0, fixed="0.5", z=0)
        task = nav.Task("trace", {"z": 1}, plane=("z", "x"), segments=3, reverse=True)
        ans = nav.run(m, task)
        self.assertEqual(len(ans["candidates"]), 4)
        self.assertFalse(ans["closed"])
        self.assertLess(ans["candidates"][1]["point"]["x"], 0)
        self.assertTrue(all(p["fixed"] == D("0.5") for group, *_ in m.history for p in group))
        self.assertTrue(all(set(r["gradient"]) == {"z", "x"} for r in ans["verified"]))
        bad = deepcopy(ans["candidates"])
        bad[2]["point"]["fixed"] = 0
        with self.assertRaisesRegex(ValueError, "slice"):
            nav.run(m, task, candidates=bad)
        with self.assertRaisesRegex(ValueError, "reversed|disconnected"):
            nav.run(m, task, candidates=ans["candidates"][:1]+ans["candidates"][:3])

    def test_close_corrects_to_starting_section(self):
        m = Ellipsoid(x=0, y=0, z=1)
        task = nav.Task("trace", {"x": 1}, plane=("x", "y"), segments=85, step="0.22", close=True)
        ans = nav.run(m, task, nav.Tolerances(max_evaluations=350))
        self.assertTrue(ans["closed"])
        self.assertTrue(15 < len(ans["verified"]) < 85)
        for k, v in ans["verified"][0]["point"].items():
            self.assertLess(abs(v-ans["verified"][-1]["point"][k]), D("1e-8"))
        with self.assertRaisesRegex(ValueError, "before closure"):
            nav.run(m, replace(task, segments=4))
        with self.assertRaisesRegex(ValueError, "return"):
            nav.run(m, task, candidates=ans["candidates"][:-1])

    def test_bad_contracts(self):
        m = Ellipsoid(x=0, y=0)
        for task in (nav.Task("extremum", {"x": 0}), nav.Task("slice", {"x": 1.0}),
                     nav.Task("slice", {"unknown": 1}), nav.Task("point", maximize=True),
                     nav.Task("trace", {"x": 1}, plane=("x", "x"), segments=1),
                     nav.Task("trace", {"x": 1}, plane=("x", "y"), segments=0)):
            with self.assertRaises(ValueError):
                nav.run(m, task)
        for value in ("NaN", "Infinity", 0.1, True):
            with self.assertRaises(ValueError):
                nav.Axis(value, -1, 1, 1, "0.1")
        with self.assertRaisesRegex(ValueError, "unresolved step"):
            m.axes["x"] = nav.Axis(2, -5, 5, 1, "2.4e-31")
            nav.run(m, nav.Task("point"), nav.Tolerances(digits=32))

    def test_does_not_clip_or_infer_a_sign(self):
        m = Ellipsoid(x=0)
        m.contains = lambda p: p["x"] < D("0.5")
        with self.assertRaisesRegex(ValueError, "domain|budget"):
            nav.run(m, nav.Task("slice", {"x": 1}), nav.Tolerances(max_evaluations=5))
        m = Ellipsoid(x=2)
        with self.assertRaisesRegex(ValueError, "interior"):
            nav.run(m, nav.Task("slice", {"x": -1}))

    def test_audit_or_gradient_failure(self):
        for changes in (dict(status="NumericalError"), dict(value=D("NaN")), dict(noise=D("1e-3")),
                        dict(evidence={}), dict(point={"x": D("9")}), dict(gradient={"x": D(0)}),
                        dict(gradient=None), dict(gradient={"x": D("NaN")}), dict(gradient={"other": D(1)})):
            m = Ellipsoid(x="0.5")
            original = m.sample
            m.sample = lambda x, g: replace(original(x, g), **changes)
            with self.assertRaises(ValueError):
                nav.run(m, nav.Task("point"))
        m = Ellipsoid(x="0.5")
        r = nav.run(m, nav.Task("point"))["candidates"]
        r[0]["value"] += 1
        with self.assertRaisesRegex(ValueError, "disagrees"):
            nav.run(m, nav.Task("point"), candidates=r)

    def test_saddle_has_positive_axis_curvatures_but_is_not_a_maximum(self):
        # On x=0 the matrix [[1,-3],[-3,8]] has determinant -1. Even the
        # directions (1,0), (0,1) and (1,1) all point outside.
        m = Ellipsoid(x="-.5", y=0, z=0)
        m.axes = {k: replace(a, scale=1) for k, a in m.axes.items()}
        def saddle(p, _):
            x, y, z = p.values()
            return nav.Sample(p, x+y*y+8*z*z-6*y*z, D(0), "Solved", {"exact": True})
        m.sample = saddle
        target = nav.Task("extremum", {"x": 1}, maximize=True)
        with self.assertRaisesRegex(ValueError, "curvature"):
            nav.run(m, target, candidates=[dict(point=dict(x=0, y=0, z=0), gradient=dict(x=1, y=0, z=0),
                                              value=0, noise=0)])

    def test_root_with_zero_slope_is_not_a_transverse_slice(self):
        m = Ellipsoid(x="-.1", y=0)
        m.sample = lambda p, _: nav.Sample(p, p["x"]**3+p["y"], D(0), "Solved", {"exact": True})
        with self.assertRaisesRegex(ValueError, "transverse"):
            nav.run(m, nav.Task("slice", {"x": 1}), candidates=[
                dict(point=dict(x=0, y=0), gradient=dict(x=0, y=1), value=0, noise=0)])
