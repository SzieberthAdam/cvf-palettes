import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

from cvdpal import cvf, plan


class TestDeadline(unittest.TestCase):
    def test_durations(self):
        now = 1_000_000.0
        self.assertEqual(plan.deadline("5h", now) - now, 5 * 3600)
        self.assertEqual(plan.deadline("90m", now) - now, 90 * 60)
        self.assertEqual(plan.deadline("1h30m", now) - now, 90 * 60)

    def test_time_of_day_is_the_next_one(self):
        now = dt.datetime(2026, 12, 5, 18, 0).timestamp()
        self.assertEqual(dt.datetime.fromtimestamp(plan.deadline("07:00", now)), dt.datetime(2026, 12, 6, 7, 0))
        self.assertEqual(dt.datetime.fromtimestamp(plan.deadline("19:30", now)), dt.datetime(2026, 12, 5, 19, 30))

    def test_nonsense(self):
        with self.assertRaises(SystemExit):
            plan.deadline("5x")


class TestChoose(unittest.TestCase):
    def test_time_follows_the_weights(self):
        weights = {7: 24.0, 16: 67.0}
        spent = {7: 0.0, 16: 0.0}
        for _ in range(91):
            n = plan.choose(weights, spent)
            spent[n] += 1
        # CVF16 gets about 67/91 of the slices, CVF07 the rest.
        self.assertAlmostEqual(spent[16], 67, delta=1)
        self.assertAlmostEqual(spent[7], 24, delta=1)


class TestCounts(unittest.TestCase):
    def test_saved_and_kept(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cvf07.optima.json"
            found = {("000000", "FFFFFF"): {"hex": ["000000", "FFFFFF"], "minimum": 1.0}}
            cvf.save_state(path, 7, found)
            self.assertEqual(cvf.load_counts(path), {})
            cvf.save_state(path, 7, found, {"runs": 5, "polished": 2, "fine_checks": 1})
            cvf.save_state(path, 7, found)  # without counts: the saved ones stay
            self.assertEqual(cvf.load_counts(path), {"runs": 5, "polished": 2, "fine_checks": 1})
            self.assertEqual(json.loads(path.read_text())["optima"][0]["minimum"], 1.0)
            self.assertEqual(plan.size_state(Path(d), 7)["runs"], 5)
            cvf.save_state(path, 7, found, {"runs": 5, "polished": 2, "fine_checks": 1, "minutes": 20.5})
            self.assertEqual(plan.size_state(Path(d), 7)["minutes"], 20.5)


if __name__ == "__main__":
    unittest.main()
