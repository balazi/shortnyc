import unittest

from metrics import compare_mae


class CompareMaeTest(unittest.TestCase):
    def test_equal_metrics_have_no_delta(self):
        comparison = compare_mae(10.0, 10.0)

        self.assertEqual(comparison["mae_delta_vs_validation"], 0.0)
        self.assertEqual(comparison["test_to_validation_mae_ratio"], 1.0)

    def test_worse_test_metric_reports_increase(self):
        comparison = compare_mae(10.0, 12.0)

        self.assertEqual(comparison["mae_delta_vs_validation"], 2.0)
        self.assertEqual(comparison["test_to_validation_mae_ratio"], 1.2)

    def test_zero_validation_mae_omits_undefined_ratio(self):
        comparison = compare_mae(0.0, 1.0)

        self.assertEqual(comparison["mae_delta_vs_validation"], 1.0)
        self.assertNotIn("test_to_validation_mae_ratio", comparison)

    def test_rejects_non_finite_or_negative_metrics(self):
        for values in ((float("nan"), 1.0), (1.0, float("inf")), (-1.0, 1.0), (1.0, -1.0)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                compare_mae(*values)


if __name__ == "__main__":
    unittest.main()
