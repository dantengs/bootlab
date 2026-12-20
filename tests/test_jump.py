"""Dynamic large steps (bootlab.jump): the rules. The loop with them: test_skydive.Loop."""
import unittest

from bootlab import jump
from bootlab.solver_contract import JumpProfile


def rec(at=1, ext=["1e-4", "0", "0"], alpha="0.05", it=3, climbed=False, fm=False, n="-1e-3", **kw):
    return {"verdict": "stepped", "step": at, "ext_step": ext, "alpha_d": alpha, "call_iterations": it,
            "climbed": climbed, "find_minimum": fm, "navigator": n, **kw}


class Rules(unittest.TestCase):
    def test_first(self):
        self.assertEqual(jump.decide(rec(), [])["jump"], 1)

    def test_straight(self):
        """cos 1: floor(0.5 / alpha) steps, at most 8, at least 1."""
        self.assertEqual(jump.decide(rec(alpha="0.1"), [rec()])["jump"], 5)
        self.assertEqual(jump.decide(rec(alpha="0.01"), [rec()])["jump"], 8)
        self.assertEqual(jump.decide(rec(alpha="0.9"), [rec()])["jump"], 1)

    def test_turning(self):
        """cos 0.995: 2 steps; cos 0.95: 1; a climbing call: 1. The full step is dx / alpha."""
        bent = ["1e-4", str(1e-4 * 0.1005), "0"]           # cos about 0.995
        self.assertEqual(jump.decide(rec(ext=bent), [rec()])["jump"], 2)
        self.assertEqual(jump.decide(rec(ext=["1e-4", "3.3e-5", "0"]), [rec()])["jump"], 1)
        self.assertEqual(jump.decide(rec(climbed=True), [rec()])["jump"], 1)
        self.assertEqual(jump.decide(rec(ext=["2e-4", "0", "0"], alpha="0.1"), [rec()])["jump"], 5)

    def test_direction_is_independent_of_scale(self):
        # One squared norm can be subnormal while the product is a normal float.
        u, v = [2.6e-162, 7.8e-163], [1e80, 0.0]
        for a, b in ((u, v), (v, u)):
            self.assertAlmostEqual(jump.cosine(a, b), 1 / 1.09 ** 0.5)
        # The bend is lost if the small component is rounded to zero before normalizing.
        for scale in ("e-4", "e-323", "e-400"):
            for slope, expected in (("0", 8), ("0.1", 2), ("0.3", 1)):
                with self.subTest(scale=scale, slope=slope):
                    line = rec(ext=["1" + scale, slope + scale, "0"])
                    self.assertEqual(jump.decide(line, [rec()])["jump"], expected)

    def test_after_a_large_step(self):
        before = [rec(at=2, jump=4)]
        back = jump.decide(rec(at=3, fm=True), before)
        self.assertEqual(back["jump_retry"], {"m": 2, "step": 2, "record": 1})
        self.assertIn("back: m = 4 -> 2 (left the allowed region)", back["jump_note"])
        sign = jump.decide(rec(at=3, n="2e-17"), before)
        self.assertEqual((sign["jump"], sign["jump_cooldown"]), (1, jump.FOREVER))
        over = jump.decide(rec(at=3, it=8), before)                # 3 + 1.5 x 3 = 7.5
        self.assertEqual((over["jump"], over["jump_cooldown"]), (1, 2))
        self.assertEqual(jump.decide(rec(at=3, it=7), before)["jump"], 8)
        turned = jump.decide(rec(at=3, ext=["1e-4", "2.1e-5", "0"]), before)   # cos 0.979
        self.assertEqual((turned["jump"], turned["jump_cooldown"]), (1, 2))

    def test_leaving_goes_back_by_half(self):
        """findMinimumQ false to true after a jump of m: back to the point before the jump and m -> floor(m / 2),
        8 -> 4 -> 2 -> 1; the retry at m = 1 that leaves the region too is a normal step, the run goes on."""
        hist = [rec(at=1, jump=8)]                       # step 1 sent step 2's point 8 steps ahead
        d = jump.decide(rec(at=2, fm=True), hist)
        self.assertEqual((d["jump"], d["jump_retry"]), (4, {"m": 4, "step": 1, "record": 1}))
        self.assertIn("back: m = 8 -> 4 (left the allowed region)", d["jump_note"])
        for at, m in ((3, 2), (4, 1)):
            hist.append(rec(at=at - 1, fm=True, **d))
            d = jump.decide(rec(at=at, fm=True), hist)
            self.assertEqual((d["jump"], d["jump_retry"]), (m, {"m": m, "step": 1, "record": 1}))
        hist.append(rec(at=4, fm=True, **d))
        d = jump.decide(rec(at=5, fm=True), hist)
        self.assertNotIn("jump_retry", d)                # m = 1: normal iteration, no going back
        self.assertEqual(d["jump"], 8)

    def test_two_goes_back_to_one(self):
        d = jump.decide(rec(at=2, fm=True), [rec(at=1, jump=2)])
        self.assertEqual((d["jump"], d["jump_retry"]), (1, {"m": 1, "step": 1, "record": 1}))

    def test_accepted_retry_compares_with_source(self):
        source = rec(jump=8)
        rejected = rec(at=2, alpha="0", fm=True, n="1", **jump.decide(rec(at=2, fm=True), [source]))
        history = [source, rejected, {"verdict": "aborted"}]
        d = jump.decide(rec(at=3), history)
        self.assertEqual(d, {"jump": 8, "jump_cooldown": 0, "jump_note": "cos 1.00000000"})
        self.assertTrue(jump.after_jump(history, len(history)))

    def test_single_step_leaving_goes_on(self):
        """m = 1 and findMinimumQ false to true: the path may leave the allowed region on a normal step (and come
        back): no going back, no stop."""
        d = jump.decide(rec(at=2, fm=True), [rec(at=1, jump=1)])
        self.assertNotIn("jump_retry", d)
        self.assertEqual(d["jump"], 8)

    def test_entering_cools_down(self):
        """findMinimumQ true to false after a large step, N changing sign with it: the usual way
        into the allowed region; no going back, and not the sign rule (no large steps for ever): m = 1 for 2 calls,
        then large steps again."""
        d = jump.decide(rec(at=2, fm=False, n="-6.5e-19"), [rec(at=1, jump=2, fm=True, n="1.1e-18")])
        self.assertNotIn("jump_retry", d)
        self.assertEqual((d["jump"], d["jump_cooldown"]), (1, 2))
        self.assertIn("entered the allowed region", d["jump_note"])
        hist = [rec(at=1, jump=2, fm=True, n="1.1e-18"), rec(at=2, n="-6.5e-19", **d)]
        for left in (1, 0):
            e = jump.decide(rec(at=3, n="-6.5e-19"), hist)
            self.assertEqual(e["jump_cooldown"], left)
            hist.append(rec(at=3, n="-6.5e-19", **e))
        self.assertEqual([l["jump"] for l in hist[1:]], [1, 1, 8])

    def test_sign_cooldown(self):
        """large_steps_sign_cooldown = 3: N changing sign after a large step cools down 3 calls, then jumps again."""
        sign = jump.decide(rec(at=2, n="2e-17"), [rec(at=1, jump=4)], sign_cooldown=3)
        self.assertEqual((sign["jump"], sign["jump_cooldown"]), (1, 3))
        self.assertIn("m = 1 for 3 calls", sign["jump_note"])
        hist = [rec(at=1, jump=4), rec(at=2, n="2e-17", **sign)]
        for left in (2, 1, 0):
            d = jump.decide(rec(at=3, n="2e-17"), hist, sign_cooldown=3)
            self.assertEqual(d["jump_cooldown"], left)
            hist.append(rec(at=3, n="2e-17", **d))
        self.assertEqual([l["jump"] for l in hist[2:]], [1, 1, 8])

    def test_cooldown(self):
        self.assertEqual(jump.decide(rec(), [rec(at=1, jump=1, jump_cooldown=2)])["jump"], 1)
        self.assertEqual(jump.decide(rec(), [rec(at=1, jump=1, jump_cooldown=1)])["jump"], 8)
        forever = jump.decide(rec(), [rec(at=1, jump=1, jump_cooldown=jump.FOREVER)])
        self.assertEqual((forever["jump"], forever["jump_cooldown"]), (1, jump.FOREVER - 1))

    def test_after_jump(self):
        hist = [rec(jump=1), {"verdict": "aborted"}, rec(jump=3), {"verdict": "aborted"}]
        self.assertEqual([jump.after_jump(hist, k) for k in range(5)], [False, False, False, True, True])


class ProfileRules(unittest.TestCase):
    def test_growth_only_for_straight_full_steps(self):
        profile = JumpProfile(full_step_growth=3, max_jump=7)
        source = rec(alpha="1", jump=3)
        for line, expected in ((rec(alpha="0.99"), 7), (rec(alpha="0.9899999999999999999999"), 1),
                               (rec(alpha="0.1"), 5), (rec(alpha="1", climbed=True), 1),
                               (rec(alpha="1", ext=["1", "0.1", "0"]), 2)):
            with self.subTest(line=line):
                self.assertEqual(jump.decide(line, [source], profile=profile)["jump"], expected)
        self.assertEqual(jump.decide(rec(alpha="1"), [source])["jump"], 1)

    def test_budget_uses_warm_source_and_actual_retry(self):
        profile = JumpProfile(use_previous_iterations=True, iterations_per_extra_step=2, full_step_growth=2)
        source = rec(it=17, jump=4)
        rejected = rec(at=2, it=50, fm=True, **jump.decide(rec(fm=True), [source], profile=profile))
        history = [source, rejected, {"verdict": "aborted"}]
        # Retrying at m = 2 permits 17 + 2 iterations. Neither rejected call sets the baseline.
        ok = jump.decide(rec(it=19, alpha="1"), history, profile=profile)
        self.assertEqual((ok["jump"], ok["jump_cooldown"]), (4, 0))
        over = jump.decide(rec(it=20, alpha="1"), history, profile=profile)
        self.assertEqual((over["jump"], over["jump_cooldown"]), (1, 2))
        for prev in (rec(it=17, first_call=True, jump=2), rec(it=None, jump=2), rec(it=1, jump=2)):
            with self.subTest(prev=prev):
                self.assertEqual(jump.decide(rec(it=5), [prev], profile=profile)["jump_cooldown"], 0)
                self.assertEqual(jump.decide(rec(it=6), [prev], profile=profile)["jump_cooldown"], 2)

    def test_invalid_growth_profiles(self):
        for opts in ({"full_step_growth": 1}, {"full_step_growth": 2.5}, {"full_step_growth": True},
                     {"full_step_threshold": 0}, {"full_step_threshold": 2}, {"full_step_threshold": float("nan")},
                     {"use_previous_iterations": 1}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                JumpProfile(**opts)


if __name__ == "__main__":
    unittest.main()
