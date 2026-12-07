from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
import upath

import run_capsule as pipeline


class UnitGroupTests(unittest.TestCase):
    def setUp(self) -> None:
        with patch('sys.argv', ['test']):
            self.params = pipeline.Params(
                input_dir_name='input', output_dir_name='output',
                min_units_per_session_area=1, min_units_across_sessions=0,
                conv_kernel_s=0.02, baseline_start_s=-0.02, baseline_end_s=0,
                projection_stimulus_start_s=0, projection_stimulus_end_s=0.02,
            )
        self.psth_params = {'bin_size_s': 0.01, 'pre': 0.02}
        self.psths = pl.DataFrame([
            {
                'session_id': session, 'unit_id': unit, 'trial_index': block,
                'block_index': block, 'condition_a': block % 2 == 0,
                'condition_b': block % 2 == 1,
                'binarized_spike_times': [0, 0, response, response],
            }
            for session, unit, active in [('s1', 'a', True), ('s1', 'b', False),
                                          ('s2', 'c', True)]
            for block in range(6)
            for response in [int(active and block % 2 == 0)]
        ])

    def compute(self, psths=None, **kwargs):
        return pipeline.compute_trajectory_separation_for_condition_pair(
            self.psths if psths is None else psths, ['condition_a'], ['condition_b'],
            self.params, self.psth_params, **kwargs,
        )

    def test_explicit_selection_matches_manual_filter_and_keeps_sessions_separate(self):
        actual = self.compute(unit_ids=['a', 'a', 'c'])
        expected = self.compute(self.psths.filter(pl.col('unit_id').is_in(['a', 'c'])))
        assert_frame_equal(actual, expected)
        self.assertEqual(actual['session_id'].to_list(), ['s1', 's2'])
        self.assertEqual(actual['n_units'].to_list(), [1, 1])
        np.testing.assert_allclose(actual['traj_separation'].to_list(),
                                   [[0, 0, 50, 100], [0, 0, 50, 100]])
        # Including the silent unit changes the population's RMS normalization.
        np.testing.assert_allclose(self.compute()['traj_separation'][0].to_list(),
                                   [0, 0, 50 / np.sqrt(2), 100 / np.sqrt(2)])

    def test_threshold_counts_only_selected_units(self):
        self.params.min_units_per_session_area = 2
        result = self.compute(unit_ids=['a'])
        self.assertTrue(result.is_empty())
        self.assertEqual(result.schema, self.compute().schema)

    def test_invalid_or_missing_ids_are_rejected(self):
        for ids in ([], 'a', [''], ['a', 'missing']):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.compute(unit_ids=ids)

    def test_group_configuration_validates_names_and_records_selection(self):
        with patch('sys.argv', ['test']):
            params = pipeline.Params(input_dir_name='input', unit_groups={'mixed': ['b', 'a', 'a']})
            self.assertEqual(params.model_dump()['unit_groups'], {'mixed': ['a', 'b']})
            for groups in ({'../bad': ['a']}, {'empty': []}, {'bad': ['']}):
                with self.subTest(groups=groups), self.assertRaises(ValueError):
                    pipeline.Params(input_dir_name='input', unit_groups=groups)

    def test_cli_accepts_unit_groups_without_area_processing(self):
        with patch('sys.argv', ['run_capsule.py', '--input_dir_name', 'input',
                                '--areas_to_process', '[]', '--unit_groups',
                                '{"mixed": ["a", "c"]}']):
            params = pipeline.Params()
        self.assertEqual(params.areas_to_process, [])
        self.assertEqual(params.unit_groups, {'mixed': ['a', 'c']})

    def test_load_across_areas_deduplicates_repeated_unit_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = upath.UPath(directory)
            self.psths.filter(pl.col('unit_id').is_in(['a', 'b'])).write_parquet(root / 'area1.parquet')
            self.psths.filter(pl.col('unit_id').is_in(['a', 'c'])).write_parquet(root / 'area2.parquet')
            loaded = pipeline.load_unit_group_psths(['a', 'c', 'a'], root)
            self.assertEqual(loaded.height, 12)
            assert_frame_equal(self.compute(loaded), self.compute(unit_ids=['a', 'c']))
            with self.assertRaisesRegex(ValueError, 'missing'):
                pipeline.load_unit_group_psths(['a', 'missing'], root)

    def test_group_writer_output_and_skip_protection(self):
        self.params.comparison_set = 'context'
        with tempfile.TemporaryDirectory() as directory:
            root = upath.UPath(directory)
            (root / 'input').mkdir()
            self.psths.filter(pl.col('unit_id').is_in(['a', 'b'])).drop(
                'condition_a', 'condition_b', 'block_index'
            ).write_parquet(root / 'input' / 'area1.parquet')
            self.psths.filter(pl.col('unit_id') == 'c').drop(
                'condition_a', 'condition_b', 'block_index'
            ).write_parquet(root / 'input' / 'area2.parquet')
            trials = self.psths.select('session_id', 'trial_index', 'block_index',
                                       'condition_a', 'condition_b').unique()
            with patch.object(pipeline, 'PSTH_DIR', root), \
                 patch.object(pipeline, 'NEURAL_TRAJ_DIR', root), \
                 patch.object(pipeline, 'condition_cols', ['condition_a', 'condition_b']), \
                 patch.object(pipeline, 'conditions_to_compare', [(['condition_a'], ['condition_b'])]):
                def write(ids, selected_trials=trials):
                    pipeline.write_trajectory_separation_for_unit_group(
                        'mixed', ids, self.params, self.psth_params, selected_trials
                    )

                write(['a', 'b', 'c'])
                output_dir = root / 'output' / 'unit_groups' / 'mixed'
                path = output_dir / 'mixed_0.parquet'
                expected = self.compute().with_columns(pl.lit(0).alias('condition_pair_id'))
                assert_frame_equal(pl.read_parquet(path), expected)
                pipeline.write_trajectory_separation_for_area(
                    'area1', self.params, self.psth_params, trials
                )
                area_output = root / 'output' / 'area1_0.parquet'
                assert_frame_equal(
                    pl.read_parquet(area_output),
                    expected.filter(pl.col('session_id') == 's1'),
                )
                self.assertEqual(json.loads((output_dir / 'unit_ids.json').read_text()), ['a', 'b', 'c'])
                previous_mtime = path.stat().st_mtime_ns
                write(['c', 'b', 'a', 'a'])
                self.assertEqual(path.stat().st_mtime_ns, previous_mtime)
                with self.assertRaisesRegex(ValueError, 'has changed'):
                    write(['a'])

                # Missing IDs are checked against source PSTHs; ineligible sessions
                # are then dropped normally, without reporting their units as missing.
                self.params.skip_existing = False
                write(['a', 'c'], trials.filter(pl.col('session_id') == 's1'))
                actual = pl.read_parquet(path)
                self.assertEqual(actual['session_id'].to_list(), ['s1'])
                self.assertEqual(actual['n_units'].to_list(), [1])

    def test_group_total_threshold_uses_eligible_selected_units(self):
        with tempfile.TemporaryDirectory() as directory:
            root = upath.UPath(directory)
            (root / 'input').mkdir()
            self.psths.write_parquet(root / 'input' / 'area.parquet')
            self.params.min_units_across_sessions = 2
            with patch.object(pipeline, 'PSTH_DIR', root), \
                 patch.object(pipeline, 'NEURAL_TRAJ_DIR', root):
                pipeline.write_trajectory_separation_for_unit_group(
                    'small', ['a', 'c'], self.params, self.psth_params,
                    pl.DataFrame({'session_id': ['s1']}),
                )
            self.assertFalse((root / 'output').exists())


if __name__ == '__main__':
    unittest.main()
