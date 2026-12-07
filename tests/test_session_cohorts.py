import json
import tempfile
import unittest
from unittest.mock import patch

import polars as pl
from upath import UPath

import run_capsule as pipeline
from run_capsule import Params, sessions_with_good_fold_coverage


class SessionCohortTests(unittest.TestCase):
    def setUp(self):
        with patch('sys.argv', ['test']):
            self.params = Params()
        self.trials = pl.DataFrame({
            'session_id': ['s'] * 6, 'block_index': list(range(6)),
            'is_aud_rewarded': [True, False] * 3,
            'is_vis_rewarded': [False, True] * 3,
        })
        self.performance = pl.DataFrame({
            'session_id': ['s'] * 6, 'block_index': list(range(6)),
            'cross_modality_dprime': [0.0] * 6, 'n_contingent_rewards': [10] * 6,
        })

    def eligible(self):
        return sessions_with_good_fold_coverage(self.trials, self.performance, self.params)

    def test_cli_selects_naive_and_records_cohort(self):
        self.assertEqual(self.params.session_type, 'brainwide')
        with patch('sys.argv', ['main.py', '--session_type', 'naive',
                                '--datacube_version', 'v0.0.305']):
            params = Params()
        self.assertEqual(params.model_dump()['session_type'], 'naive')
        self.assertEqual(params.datacube_version, 'v0.0.305')

    def test_naive_keeps_low_dprime_sessions_brainwide_rejects_them(self):
        self.assertEqual(self.eligible(), [])
        self.params.session_type = 'naive'
        self.assertEqual(self.eligible(), ['s'])
        # A missing discrimination estimate must not exclude engaged naive mice.
        self.performance = self.performance.with_columns(pl.lit(None).alias('cross_modality_dprime'))
        self.assertEqual(self.eligible(), ['s'])

    def test_brainwide_still_accepts_good_behavior(self):
        self.performance = self.performance.with_columns(pl.lit(1.0).alias('cross_modality_dprime'))
        self.assertEqual(self.eligible(), ['s'])

    def test_naive_requires_engagement_in_each_context_and_fold(self):
        self.params.session_type = 'naive'
        # Five engaged blocks are insufficient if the first fold lacks visual engagement.
        self.performance = self.performance.with_columns(
            pl.when(pl.col('block_index') == 1).then(9).otherwise(10).alias('n_contingent_rewards'))
        self.assertEqual(self.eligible(), [])

    def test_naive_still_requires_complete_alternating_six_block_design(self):
        self.params.session_type = 'naive'
        self.trials = self.trials.filter(pl.col('block_index') != 5)
        self.assertEqual(self.eligible(), [])

    def test_naive_analysis_keeps_trials_and_rejects_output_reuse_by_brainwide(self):
        self.params.session_type = 'naive'
        self.params.areas_to_process = ['MOs']
        self.params.min_units_across_sessions = 0
        self.params.comparison_set = 'context'
        trials = self.trials.with_columns(
            trial_index=pl.col('block_index'), is_response=pl.lit(False), grating_phase=pl.lit(0.0))
        metadata = dict(align_to_col='stim_start_time', as_binarized_array=True,
                        pre=0.5, post=0.5, bin_size_s=0.001, session_type='naive')
        with tempfile.TemporaryDirectory() as tmp:
            root = UPath(tmp)
            (root / 'MOs.parquet').touch()
            with patch.object(pipeline, 'prepare_inputs',
                              return_value=(root, metadata, trials, self.performance)), \
                 patch.object(pipeline, 'NEURAL_TRAJ_DIR', root / 'outputs'), \
                 patch.object(pipeline, 'write_trajectory_separation_for_area') as writer:
                pipeline.main(self.params)
                self.assertEqual(writer.call_args.args[3].height, 6)
                saved = json.loads((root / 'outputs/test.json').read_text())
                self.assertEqual(saved['session_type'], 'naive')
                writer.reset_mock()
                self.params.session_type = 'brainwide'
                with self.assertRaisesRegex(ValueError, 'Trajectory input/settings changed'):
                    pipeline.main(self.params)
                writer.assert_not_called()


if __name__ == '__main__':
    unittest.main()
