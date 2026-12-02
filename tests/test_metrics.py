"""Label mapping and chance level.

The course notebook subtracted 2 from event codes. Rest/left/right were
stored as 1/2/3, so that shift produced -1/0/1 and a chance level that
is only meaningful for two classes. These tests lock the corrected mapping.
"""

import unittest

import numpy as np

from mi_bci.metrics import codes_to_labels, majority_chance


class MetricsTest(unittest.TestCase):
    def test_balanced_chance_is_one_half(self):
        self.assertEqual(majority_chance(np.array([0, 0, 1, 1])), 0.5)

    def test_imbalanced_chance_is_the_majority_rate(self):
        self.assertEqual(majority_chance(np.array([0, 0, 0, 1])), 0.75)

    def test_three_class_codes_stay_non_negative(self):
        codes = np.array([1, 2, 3, 1])
        event_id = {"rest": 1, "left": 2, "right": 3}
        labels = codes_to_labels(codes, event_id)
        self.assertEqual(labels.tolist(), [0, 1, 2, 0])
        self.assertEqual(int(labels.min()), 0)

    def test_class_order_follows_event_id_not_sorted_codes(self):
        codes = np.array([3, 1])
        labels = codes_to_labels(codes, {"right": 3, "left": 1})
        self.assertEqual(labels.tolist(), [0, 1])

    def test_unknown_code_raises(self):
        with self.assertRaises(KeyError):
            codes_to_labels(np.array([1, 9]), {"left": 1})

    def test_empty_labels_raise(self):
        with self.assertRaises(ValueError):
            majority_chance(np.array([]))


if __name__ == "__main__":
    unittest.main()
