import unittest

from babel.experiments.decode_calibrate import collect


def row(phase="dev", mismatch=False):
    return {"phase": phase, "code": "es_pud", "seed": 0, "mismatch": mismatch,
            "curve": [[0.8, 1, [0.5]], [0.0, 0, None]]}


class CalibrationInputTests(unittest.TestCase):
    def test_development_conditions_remain_separate(self):
        data = collect({"phase": "dev", "rows": [row(), row(mismatch=True)]})
        self.assertEqual(data, {("es_pud", 0, False): [([0.5], 1)],
                                ("es_pud", 0, True): [([0.5], 1)]})

    def test_reject_final_or_unlabelled_file(self):
        for phase in ("final", None):
            with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, "phase=dev"):
                collect({"phase": phase, "rows": [row()]})

    def test_reject_mixed_or_unlabelled_rows(self):
        for phase in ("final", None):
            with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, "phase=dev"):
                collect({"phase": "dev", "rows": [row(), row(phase, mismatch=True)]})

    def test_reject_duplicate_even_if_first_curve_is_empty(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            collect({"phase": "dev", "rows": [dict(row(), curve=[]), row()]})
