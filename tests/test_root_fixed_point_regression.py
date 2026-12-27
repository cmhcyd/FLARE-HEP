import tempfile
import unittest
from pathlib import Path

import numpy as np
import uproot

from utils.evaluate import run_evaluation


class RootFixedPointRegression(unittest.TestCase):
    def test_candidate_acceptance_and_event_clustered_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path = base / 'sample.root'
            with uproot.recreate(path) as root:
                root.mktree('Events', dict(
                    event=np.array([1, 1, 2, 3, 3, 4, 5]),
                    label=np.array([1, 1, 1, 0, 0, 0, 0]),
                    score=np.array([.5, .2, .8, .5, .7, .9, .1]),
                    weight=np.array([2., 1., 3., 2., 3., 4., 1.]),
                ))
            report = run_evaluation(dict(
                samples={'held': [str(path)]}, target='label', group_by=['event'],
                evaluation_unit='candidate', weights={'nominal': 'weight'},
                models={'fixed': dict(score='score', working_point=dict(
                    objective='fixed', threshold=.5))},
                expected_yields={'signal': 60., 'background': 100.},
                run_dir=str(base / 'report'),
            ))
            row = next(row for row in report['rows'] if row['selection'] == 'fixed')
            self.assertEqual(row['threshold'], .5)
            # The threshold is inclusive; selected background event weights are 2+3 and 4.
            self.assertEqual((row['signal_count'], row['background_count']), (2, 3))
            self.assertEqual((row['signal_before'], row['signal_after']), (6., 5.))
            self.assertEqual((row['background_before'], row['background_after']), (10., 9.))
            self.assertEqual((row['signal_sumw2'], row['background_sumw2']), (13., 41.))
            self.assertAlmostEqual(row['signal_efficiency'], 5 / 6)
            self.assertAlmostEqual(row['background_efficiency'], 9 / 10)
            self.assertAlmostEqual(row['background_rejection'], 1 / 10)
            self.assertAlmostEqual(row['expected_signal'], 50.)
            self.assertAlmostEqual(row['expected_background'], 90.)


if __name__ == '__main__':
    unittest.main()
