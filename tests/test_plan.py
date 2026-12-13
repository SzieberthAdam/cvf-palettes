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
            path = cvf.optima_path(d, 7)
            found = {("000000", "FFFFFF"): {"hex": ["000000", "FFFFFF"], "minimum": 1.0}}
            cvf.save_state(path, 7, found)
            self.assertEqual(cvf.load_counts(path), {})
            cvf.save_state(path, 7, found, {"runs": 5, "polished": 2, "fine_checks": 1})
            cvf.save_state(path, 7, found)  # without counts: the saved ones stay
            self.assertEqual(cvf.load_counts(path), {"runs": 5, "polished": 2, "fine_checks": 1})
            self.assertEqual(cvf.load_state(path)[("000000", "ffffff")]["minimum"], 1.0)
            self.assertEqual(plan.size_state(Path(d), 7)["runs"], 5)
            cvf.save_state(path, 7, found, {"runs": 5, "polished": 2, "fine_checks": 1, "minutes": 20.5})
            self.assertEqual(plan.size_state(Path(d), 7)["minutes"], 20.5)


class TestBinaryOptima(unittest.TestCase):
    def test_round_trip_and_old_json(self):
        found = {("000000", "0a0b0c", "ffffff"): {"hex": ["000000", "0a0b0c", "ffffff"], "minimum": 40.123456789,
                                                   "polished": True, "bruteforce": True},
                 ("000000", "777777", "ffffff"): {"hex": ["000000", "777777", "ffffff"], "minimum": 43.5}}
        with tempfile.TemporaryDirectory() as d:
            old = Path(d) / "cvf03.optima.json"  # the format before: read when there is no .npz
            old.write_text(json.dumps({"n": 3, "runs": 7, "optima": list(found.values())}), encoding="utf-8")
            path = cvf.optima_path(d, 3)
            self.assertEqual(cvf.load_state(path), found)
            self.assertEqual(cvf.load_counts(path), {"runs": 7})
            cvf.save_state(path, 3, found)
            self.assertTrue(path.exists())
            old.unlink()
            self.assertEqual(cvf.load_state(path), found)
            self.assertEqual(cvf.load_counts(path), {"runs": 7})
            self.assertEqual(plan.size_state(Path(d), 4)["kind"], "new")


if __name__ == "__main__":
    unittest.main()
