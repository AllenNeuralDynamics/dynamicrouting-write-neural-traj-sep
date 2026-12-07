import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl
import upath

import run_capsule as pipeline


class CatchSeparationTests(unittest.TestCase):
    def setUp(self):
        with patch('sys.argv', ['test']):
            self.params = pipeline.Params(input_dir_name='input', comparison_set='catch',
                                          min_units_per_session_area=1, min_units_across_sessions=0,
                                          conv_kernel_s=.001, baseline_start_s=-.002, baseline_end_s=0,
                                          projection_stimulus_end_s=.004)
        self.psth_params = dict(bin_size_s=.001, pre=.002, post=.004,
                                align_to_col='stim_start_time', as_binarized_array=True)
        rows = []
        # Strong block-dependent drift and unequal trial counts. Each matched
        # block's target-catch difference is b+1 spikes/bin, regardless of drift.
        for unit in ['a', 'b']:
            index = 0
            for block in range(6):
                for kind, n_trials in [('target', block+1), ('catch', 2), ('other', 1)]:
                    for _ in range(n_trials):
                        row = {c: False for c in pipeline.condition_cols}
                        row.update(session_id='1_session', unit_id=unit, trial_index=index,
                                   block_index=block, is_aud_rewarded=block % 2 == 0,
                                   is_vis_rewarded=block % 2 == 1,
                                   is_vis_target=kind == 'target', is_catch=kind == 'catch',
                                   is_response=kind == 'target' and block % 2 == 1,
                                   is_no_response=not (kind == 'target' and block % 2 == 1),
                                   is_correct_reject=kind == 'target' and block % 2 == 0,
                                   is_hit=kind == 'target' and block % 2 == 1,
                                   stim_start_time=float(index),
                                   binarized_spike_times=[0, 0] + [10*block + (block+1 if kind == 'target' else 0)]*4)
                        rows.append(row)
                        index += 1
        self.psths = pl.DataFrame(rows)

    def compute(self, frame=None):
        c1, c2, context, _ = pipeline.CATCH_COMPARISONS['catch_visual_unrewarded']
        return pipeline.compute_trajectory_separation_for_condition_pair(
            self.psths if frame is None else frame, c1, c2, self.params, self.psth_params,
            comparison_mode='within_block', context_column=context)

    def test_block_weighting_cancels_drift_with_unequal_trial_counts(self):
        r = self.compute().row(0, named=True)
        self.assertEqual(r['fold_1_blocks'], [0, 2])
        self.assertEqual(r['fold_2_blocks'], [4])
        self.assertEqual(r['trial_count_blocks'], [0, 2, 4])
        self.assertEqual(r['n_trials_condition_1'], [1, 3, 5])
        self.assertEqual(r['n_trials_condition_2'], [2, 2, 2])
        np.testing.assert_allclose(r['traj_separation'], [0, 0] + [np.sqrt(10)*1000]*4)

    def test_missing_condition_or_entire_selected_block_is_rejected(self):
        for remove in [pl.col('is_catch'), pl.col('is_catch') | pl.col('is_vis_target')]:
            frame = self.psths.filter(~((pl.col('block_index') == 2) & remove))
            self.assertTrue(self.compute(frame).is_empty())

    def test_per_unit_coverage_and_final_threshold(self):
        frame = self.psths.filter(~((pl.col('unit_id') == 'b') & (pl.col('block_index') == 4) & pl.col('is_catch')))
        self.assertEqual(self.compute(frame)['unit_ids'].to_list(), [['a']])
        self.params.min_units_per_session_area = 2
        self.assertTrue(self.compute(frame).is_empty())

    def test_trial_minimum_is_per_condition_per_block(self):
        self.params.min_trials_per_condition_block = 2
        self.assertTrue(self.compute().is_empty())

    def test_zero_signal_and_negative_crossvalidated_signal(self):
        zero = self.psths.with_columns(pl.lit([0, 0, 1, 1, 1, 1]).alias('binarized_spike_times'))
        np.testing.assert_allclose(self.compute(zero)['traj_separation'][0], 0)
        # Opposite target-catch contrasts in the two independent folds stay negative.
        negative = self.psths.with_columns(
            pl.when(pl.col('is_vis_target') & (pl.col('block_index') < 3)
                    | pl.col('is_catch') & (pl.col('block_index') >= 3))
            .then(pl.lit([0, 0, 1, 1, 1, 1])).otherwise(pl.lit([0]*6)).alias('binarized_spike_times'))
        np.testing.assert_allclose(self.compute(negative)['traj_separation'][0], [0, 0, -1000, -1000, -1000, -1000])

    def test_disjoint_conditions_required(self):
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            pipeline.compute_trajectory_separation_for_condition_pair(
                self.psths, ['is_catch'], ['is_catch'], self.params, self.psth_params)

    def test_decoder_join_keeps_catches_and_missing_predictions_are_not_incorrect(self):
        trials = pl.DataFrame(dict(session_id=['s', 's'], trial_index=[0, 1], is_response=[True, False],
                                   grating_phase=[0., None], is_aud_rewarded=[True]*2, is_vis_rewarded=[False]*2))
        decoder = pl.DataFrame(dict(session_id=['s'], trial_index=[0], predict_proba=[.1]))
        prepared = pipeline.prepare_trial_flags(trials, decoder)
        self.assertEqual(prepared.height, 2)
        self.assertEqual(prepared['is_decoder_correct'].to_list(), [True, False])
        self.assertEqual(prepared['is_decoder_incorrect'].to_list(), [False, False])
        self.assertEqual(prepared['is_no_response'].to_list(), [False, True])
        self.assertEqual(pipeline.prepare_trial_flags(trials)['is_grating_phase_zero'][0], True)

    def test_writer_named_outputs_provenance_and_alignment_validation(self):
        trials = self.psths.drop('unit_id', 'binarized_spike_times').unique()
        spikes = self.psths.select('session_id', 'unit_id', 'trial_index', 'binarized_spike_times')
        with tempfile.TemporaryDirectory() as directory:
            root = upath.UPath(directory)
            pipeline.write_trajectory_separation_for_population(spikes, 'area', root, self.params, self.psth_params, trials)
            self.assertTrue((root / 'area_catch_visual_unrewarded.parquet').exists())
            self.assertFalse((root / 'area_0.parquet').exists())
            manifest = json.loads((root / 'catch_analysis.json').read_text())
            self.assertEqual(manifest['comparisons']['catch_visual_unrewarded']['reference_condition_id'], 3)
            # Existing brainwide outputs predate the explicit cohort parameter.
            manifest['params'].pop('session_type')
            (root / 'catch_analysis.json').write_text(json.dumps(manifest))
            pipeline.write_trajectory_separation_for_population(spikes, 'area', root, self.params, self.psth_params, trials)
            self.params.session_type = 'naive'
            with self.assertRaisesRegex(ValueError, 'settings changed'):
                pipeline.write_trajectory_separation_for_population(spikes, 'area', root, self.params, self.psth_params, trials)
            self.params.session_type = 'brainwide'
            self.params.conv_kernel_s = .002
            with self.assertRaisesRegex(ValueError, 'settings changed'):
                pipeline.write_trajectory_separation_for_population(spikes, 'area', root, self.params, self.psth_params, trials)
            bad = trials.with_columns(pl.when(pl.col('is_catch')).then(None).otherwise(pl.col('stim_start_time')).alias('stim_start_time'))
            with self.assertRaisesRegex(ValueError, 'alignment timestamps'):
                pipeline.write_trajectory_separation_for_population(spikes, 'area', root, self.params, self.psth_params, bad)


if __name__ == '__main__':
    unittest.main()
