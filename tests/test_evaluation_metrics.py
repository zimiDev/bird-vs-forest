import unittest
from src.evaluation_metrics import high_confidence_rate, wilson_interval


class EvaluationMetricsTests(unittest.TestCase):
    def test_perfect_small_test_set_is_not_certain(self):
        lower, upper = wilson_interval(60, 60)
        self.assertAlmostEqual(lower, 0.9398, places=4)
        self.assertAlmostEqual(upper, 1.0)

    def test_zero_correct(self):
        lower, upper = wilson_interval(0, 10)
        self.assertAlmostEqual(lower, 0.0)
        self.assertGreater(upper, 0.0)

    def test_invalid_counts(self):
        for counts in [(0, 0), (-1, 5), (6, 5)]:
            with self.assertRaises(ValueError):
                wilson_interval(*counts)

    def test_threshold_is_inclusive(self):
        self.assertEqual(high_confidence_rate([0.4, 0.8, 0.99]), (2, 3, 2 / 3))

    def test_empty_or_invalid_scores(self):
        for values in [[], [1.1], [float("nan")]]:
            with self.assertRaises(ValueError):
                high_confidence_rate(values)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            high_confidence_rate([0.5], -0.1)


if __name__ == "__main__":
    unittest.main()
