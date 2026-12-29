import json
import unittest

import numpy as np

from utils.bias_closure import injection_closure


class BiasClosureTest(unittest.TestCase):
    def test_reproducible_identical_and_shared_signal(self):
        seen = []
        def fit(counts):
            seen.append(counts.copy())
            return counts.sum() - 7, 2

        args = ([3, 4], [3, 4], [1, 2], fit)
        result = injection_closure(*args, injected=5, toys=50, seed=42)
        repeated = injection_closure(*args, injected=5, toys=50, seed=42)
        self.assertEqual(result, repeated)
        json.dumps(result, allow_nan=False)
        for mode in ('injection', 'zero_injection'):
            self.assertEqual(result[mode]['paired']['bias'], 0)
            self.assertEqual(result[mode]['paired']['bias_error'], 0)
            self.assertEqual(result[mode]['nominal'], result[mode]['varied'])
        for i in range(0, 200, 4):
            np.testing.assert_array_equal(seen[i], seen[i+1])
            np.testing.assert_array_equal(seen[i+2], seen[i+3])
            self.assertTrue(np.all(seen[i] >= seen[i+2]))

    def test_pairing_and_failures(self):
        calls = []
        def fit(counts):
            calls.append(counts.copy())
            return (float(counts.sum()), 1.)
        result = injection_closure([0, 10], [5, 10], [1, 1], fit,
                                   injected=3, toys=100, seed=9)
        for i in range(0, len(calls), 4):
            np.testing.assert_array_equal(calls[i] - calls[i+2], calls[i+1] - calls[i+3])
            self.assertEqual(calls[i][1], calls[i+1][1])
        self.assertAlmostEqual(result['injection']['paired']['bias'], 5, delta=0.6)
        failed = injection_closure([1], [2], [1], lambda _: None,
                                   injected=1, toys=3, seed=2)
        self.assertEqual(failed['injection']['paired']['valid'], 0)
        self.assertIsNone(failed['injection']['paired']['bias'])
        self.assertEqual(failed['zero_injection']['nominal']['failure_rate'], 1)
        json.dumps(failed, allow_nan=False)

    def test_invalid_inputs_and_single_toy(self):
        fit = lambda _: (0., 1.)
        for args in (([-1], [1], [1]), ([1], [1, 2], [1]), ([1], [1], [0]),
                     ([float('nan')], [1], [1])):
            with self.assertRaises(ValueError):
                injection_closure(*args, fit, injected=1, toys=2, seed=0)
        result = injection_closure([1], [1], [1], fit, injected=0, toys=1, seed=0)
        self.assertIsNone(result['injection']['paired']['bias_error'])
        invalid_fit = injection_closure([1], [1], [1], lambda _: (1, 0),
                                        injected=0, toys=1, seed=0)
        self.assertEqual(invalid_fit['injection']['nominal']['valid'], 0)


if __name__ == '__main__':
    unittest.main()
