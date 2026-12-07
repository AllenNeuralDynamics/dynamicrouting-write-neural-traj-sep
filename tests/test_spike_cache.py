from dataclasses import asdict, replace
from concurrent.futures import ProcessPoolExecutor
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
from upath import UPath

import spike_cache as cache
import run_capsule as pipeline


def _install_process_fixture(source_dir, checkpoint):
    """Replace only remote input access inside real spawned worker processes."""
    source = Path(source_dir)

    def get_lf(name, session_id=None, session_type='brainwide', with_behavior_filter=True):
        from dr_datacube.settings import _get_config
        if name != 'units':
            raise AssertionError(name)
        config = _get_config()
        (source / f'{session_id}.audit.json').write_text(json.dumps({
            'pid': os.getpid(), 'version': config.version,
            'anon': config.anon, 'use_cache': config.use_cache,
            'storage_options': config.storage_options,
            'session_type': session_type, 'with_behavior_filter': with_behavior_filter,
        }))
        if (source / 'barrier').exists():
            deadline = time.monotonic() + 20
            while not all((source / f'{s}.audit.json').exists() for s in ('s1', 's2')):
                if time.monotonic() >= deadline:
                    raise RuntimeError('Session workers did not overlap')
                time.sleep(0.01)
        if session_id == 's2' and (source / 'fail_s2').exists():
            deadline = time.monotonic() + 20
            while not Path(checkpoint).exists():
                if time.monotonic() >= deadline:
                    raise RuntimeError('Successful session did not finish its checkpoint')
                time.sleep(0.01)
            raise RuntimeError('Injected spike read failure')
        return pl.scan_parquet(source / f'{session_id}.parquet')

    cache.dr_datacube.get_lf = get_lf


class SpikeCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = UPath(self.tmp.name)
        self.settings = cache.SpikeSettings('0.0.301', pre=0.25, post=0.25, bin_size_s=0.125)
        self.trials = pl.DataFrame({
            'session_id': ['s1', 's1', 's2'], 'trial_index': [2, 5, 7],
            'stim_start_time': [1., 2., 3.], 'is_catch': [False, True, True],
        })
        self.units = pl.DataFrame({
            'session_id': ['s1', 's1', 's1', 's2'], 'unit_id': ['a', 'b', 'bad', 'c'],
            'structure': ['MOs', 'SCm', 'MOs', 'MOs'], 'is_qc_pass': [True, True, False, True],
            'obs_intervals': [[[0., 4.]], [[0., 1.5]], [[0., 4.]], [[0., 4.]]],
        })
        self.spikes = pl.DataFrame({
            'session_id': ['s1', 's1', 's1', 's2'], 'unit_id': ['a', 'b', 'bad', 'c'],
            'spike_times': [[1., 1.01, 2.], [], [1.], [3.]],
        })
        self.fetch = patch.object(cache.dr_datacube, 'get_lf', side_effect=self.get_lf).start()
        self.addCleanup(patch.stopall)

    def get_lf(self, name, session_id=None, session_type='brainwide', with_behavior_filter=True):
        self.assertEqual(name, 'units')
        self.assertEqual(session_type, self.settings.session_type)
        self.assertTrue(with_behavior_filter)
        return self.spikes.filter(pl.col('session_id') == session_id).lazy()

    def build(self, **kwargs):
        return cache.ensure_spike_cache(self.settings, self.trials, self.units, cache_dir=self.root, **kwargs)

    def test_bins_are_half_open_binary_and_preserve_silence(self):
        # Internal boundaries belong to the following bin; final boundary is excluded.
        spikes = [0.75, 0.875, 0.88, 1.0, 1.125, 1.25]
        actual = cache.binary_spikes(spikes, [1., 2.], self.settings)
        np.testing.assert_array_equal(actual, [[1, 1, 1, 1], [0, 0, 0, 0]])
        with self.assertRaises(ValueError):
            cache.binary_spikes(spikes, [float('nan')], self.settings)

    def test_build_preserves_catches_qc_and_observation_gaps(self):
        root = self.build()
        mos = pl.read_parquet(root / 'MOs.parquet')
        scm = pl.read_parquet(root / 'SCm.parquet')
        self.assertEqual(mos['unit_id'].to_list(), ['a', 'a', 'c'])
        self.assertEqual(mos['trial_index'].to_list(), [2, 5, 7])
        self.assertEqual(mos['binarized_spike_times'].to_list(), [[False, False, True, False]] * 3)
        self.assertEqual(scm['is_observed'].to_list(), [True, False])
        self.assertEqual(scm['binarized_spike_times'].to_list(), [[False] * 4, None])
        self.assertEqual(self.fetch.call_count, 2)  # One spike read per session, across areas.
        self.assertEqual(cache.read_settings(root), self.settings)

    def test_cache_hit_does_not_load_spikes_or_write(self):
        root = self.build()
        self.fetch.reset_mock()
        with patch.object(cache, '_publish', side_effect=AssertionError('Unexpected write')):
            self.assertEqual(self.build(), root)
        self.fetch.assert_not_called()

    def test_naive_cache_is_separate_and_cannot_reuse_brainwide_cache(self):
        brainwide = self.build()
        original = (brainwide / 'MOs.parquet').read_bytes()
        self.settings = replace(self.settings, session_type='naive')
        naive = self.build()
        self.assertNotEqual(naive, brainwide)
        self.assertEqual(cache.read_settings(naive).session_type, 'naive')
        self.assertEqual((brainwide / 'MOs.parquet').read_bytes(), original)
        self.fetch.reset_mock()
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            self.build(input_dir_name=brainwide.name)
        self.fetch.assert_not_called()

    def test_old_brainwide_cache_identity_and_sidecar_remain_compatible(self):
        old_settings = asdict(self.settings)
        old_settings.pop('session_type')
        self.assertEqual(self.settings.cache_name,
                         f'{self.settings.datacube_version}_spikes_{cache.digest(old_settings)[:12]}')
        root = self.build()
        legacy = self.root / 'legacy'
        legacy.mkdir()
        cache.sidecar(legacy).write_text(json.dumps(old_settings))
        for area in ('MOs', 'SCm'):
            (legacy / f'{area}.parquet').write_bytes((root / f'{area}.parquet').read_bytes())
        self.assertEqual(cache.read_settings(legacy), self.settings)
        self.assertEqual(self.build(), legacy)
        self.settings = replace(self.settings, session_type='naive')
        self.assertNotEqual(self.build(), legacy)

    def test_source_tables_use_selected_cohort_for_every_read(self):
        tables = {'trials': self.trials, 'performance': pl.DataFrame(), 'unit_metrics': self.units}
        for cohort in ('brainwide', 'naive'):
            with patch.object(cache.dr_datacube, 'get_lf',
                              side_effect=lambda name, **kwargs: tables[name].lazy()) as fetch:
                trials, _, units = cache.load_source_tables(session_type=cohort)
            assert_frame_equal(trials, self.trials)
            assert_frame_equal(units, self.units)
            self.assertEqual([c.args[0] for c in fetch.call_args_list],
                             ['trials', 'performance', 'unit_metrics'])
            for call in fetch.call_args_list:
                self.assertEqual(call.kwargs, dict(session_type=cohort, with_behavior_filter=True))

    def test_prepare_inputs_rejects_wrong_cohort_even_for_legacy_cache(self):
        root = self.root / 'legacy'
        metadata = asdict(self.settings)
        metadata.pop('session_type')
        cache.sidecar(root).write_text(json.dumps(metadata))
        with patch('sys.argv', ['test']):
            params = pipeline.Params(input_dir_name=root.name, session_type='naive')
        with patch.object(pipeline, 'PSTH_DIR', self.root), \
             patch.object(cache, 'load_source_tables') as loader:
            with self.assertRaisesRegex(ValueError, 'session_type does not match'):
                pipeline.prepare_inputs(params)
        loader.assert_not_called()

    def test_missing_area_can_be_added_without_rebuilding_existing_area(self):
        root = self.build(areas=['MOs'])
        original = (root / 'MOs.parquet').read_bytes()
        self.fetch.reset_mock()
        self.build(areas=['SCm'])
        self.assertEqual(self.fetch.call_count, 1)
        self.assertEqual((root / 'MOs.parquet').read_bytes(), original)

    def test_interrupted_publication_resumes_from_session_checkpoints(self):
        with patch.object(cache, '_combine_area', side_effect=RuntimeError('interrupted')):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                self.build()
        self.fetch.reset_mock()
        root = self.build()
        self.fetch.assert_not_called()
        self.assertEqual(pl.read_parquet(root / 'MOs.parquet').height, 3)

    def test_missing_checkpoint_rebuilds_only_affected_session(self):
        root = self.build()
        cache.sidecar(root / 'MOs.parquet').unlink()
        cache.sidecar(root / '_sessions/s1/MOs.parquet').unlink()
        self.fetch.reset_mock()
        self.build()
        self.assertEqual(self.fetch.call_count, 1)
        self.assertEqual(self.fetch.call_args.kwargs['session_id'], 's1')

    def test_truncated_area_is_reassembled_without_refetching_spikes(self):
        root = self.build()
        (root / 'MOs.parquet').write_bytes(b'truncated')
        self.fetch.reset_mock()
        self.build()
        self.fetch.assert_not_called()
        self.assertEqual(pl.read_parquet(root / 'MOs.parquet').height, 3)

    def test_changed_alignment_invalidates_cache(self):
        root = self.build()
        self.trials = self.trials.with_columns((pl.col('stim_start_time') + 0.01).alias('stim_start_time'))
        self.fetch.reset_mock()
        self.assertEqual(self.build(), root)
        self.assertEqual(self.fetch.call_count, 2)

    def test_matching_legacy_cache_is_reused_but_incomplete_one_is_not(self):
        root = self.build()
        legacy = self.root / '2026-08-20'
        legacy.mkdir()
        cache.sidecar(legacy).write_text(json.dumps(asdict(self.settings)))
        for area in ('MOs', 'SCm'):
            (legacy / f'{area}.parquet').write_bytes((root / f'{area}.parquet').read_bytes())
        self.fetch.reset_mock()
        self.assertEqual(self.build(), legacy)
        self.fetch.assert_not_called()
        frame = pl.read_parquet(legacy / 'MOs.parquet').filter(pl.col('trial_index') != 5)
        frame.write_parquet(legacy / 'MOs.parquet')
        self.assertEqual(self.build(), root)  # A cache missing catch trials is not adopted.

    def test_custom_population_builds_its_source_areas(self):
        root = self.build(areas=[], unit_groups={'mixed': ['a', 'b']})
        self.assertTrue((root / 'MOs.parquet').exists())
        self.assertTrue((root / 'SCm.parquet').exists())
        with self.assertRaisesRegex(ValueError, 'absent'):
            self.build(areas=[], unit_groups={'missing': ['bad']})

    def test_colliculus_subdivisions_use_existing_area_names(self):
        self.units = self.units.with_columns(pl.col('structure').replace({'SCm': 'SCig'}))
        root = self.build(areas=['SCm'])
        self.assertEqual(pl.read_parquet(root / 'SCm.parquet')['unit_id'].unique().to_list(), ['b'])
        self.assertFalse((root / 'SCig.parquet').exists())

    def test_missing_spike_train_fails_before_publishing_area(self):
        self.spikes = self.spikes.filter(pl.col('unit_id') != 'b')
        with self.assertRaisesRegex(ValueError, 'Missing or duplicate'):
            self.build()
        self.assertFalse((self.root / self.settings.cache_name / 'MOs.parquet').exists())

    def test_disjoint_observation_intervals_do_not_cover_gap(self):
        np.testing.assert_array_equal(
            cache.observed_windows([[0., 1.], [1.5, 3.]], np.array([0.5, 1., 2.]), self.settings),
            [True, False, True],
        )

    def test_conflicting_named_settings_fail_without_modifying_cache(self):
        root = self.build(input_dir_name='explicit')
        original = cache.sidecar(root).read_bytes()
        self.settings = cache.SpikeSettings('v0.0.302')
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            self.build(input_dir_name='explicit')
        self.assertEqual(cache.sidecar(root).read_bytes(), original)

    def test_invalid_and_missing_source_data_do_not_publish_area(self):
        for bad in (None, float('nan')):
            self.trials = self.trials.with_columns(pl.lit(bad).alias('stim_start_time'))
            with self.assertRaisesRegex(ValueError, 'finite'):
                self.build()
        self.assertFalse(list(self.root.glob('**/*.parquet')))

    def test_latest_release_reads_published_default_without_executing_code(self):
        source = b'raise RuntimeError("never execute")\nclass DatacubeConfig:\n    version: str = "v0.0.301"\n'
        with patch.object(cache, 'urlopen', return_value=io.BytesIO(source)):
            self.assertEqual(cache.latest_datacube_version(), 'v0.0.301')
        with patch.object(cache, 'urlopen', return_value=io.BytesIO(b'class DatacubeConfig: pass')):
            with self.assertRaisesRegex(RuntimeError, 'pin'):
                cache.latest_datacube_version()

    def test_prepare_inputs_pins_all_reads_and_restores_configuration(self):
        with patch('sys.argv', ['test']):
            params = pipeline.Params(cache_only=True, areas_to_process=['MOs'], session_workers=1)
        original = cache.dr_datacube.config.version
        def tables(session_type):
            from dr_datacube.settings import _get_config
            self.assertEqual(_get_config().version, self.settings.datacube_version)
            self.assertEqual(session_type, params.session_type)
            return self.trials, pl.DataFrame(), self.units
        # Use the tiny windows while exercising the same orchestration as main.
        params.psth_pre_s, params.psth_post_s, params.psth_bin_size_s = 0.25, 0.25, 0.125
        with patch.object(pipeline, 'PSTH_DIR', self.root), \
             patch.object(cache, 'latest_datacube_version', return_value='v0.0.301') as latest, \
             patch.object(cache, 'load_source_tables', side_effect=tables):
            root = pipeline.main(params)
            latest.assert_called_once()
            self.assertEqual(params.datacube_version, 'v0.0.301')
            self.assertEqual(params.input_dir_name, root.name)
            # An explicit existing cache uses its recorded release.
            pipeline.prepare_inputs(params)
            latest.assert_called_once()
        self.assertEqual(cache.dr_datacube.config.version, original)

    def process_pool(self, source, checkpoint):
        def factory(**kwargs):
            kwargs['initializer'] = _install_process_fixture
            kwargs['initargs'] = (str(source), str(checkpoint))
            return ProcessPoolExecutor(**kwargs)
        return patch.object(cache, 'ProcessPoolExecutor', side_effect=factory)

    def process_sources(self):
        source = Path(self.tmp.name) / 'fixtures'
        source.mkdir()
        for session in ('s1', 's2'):
            self.spikes.filter(pl.col('session_id') == session).write_parquet(source / f'{session}.parquet')
        return source

    def test_spawned_sessions_overlap_and_match_serial_output(self):
        self.settings = replace(self.settings, session_type='naive')
        serial = self.build(input_dir_name='serial')
        source = self.process_sources()
        (source / 'barrier').touch()
        original_version = cache.dr_datacube.config.version
        with self.process_pool(source, ''), cache.dr_datacube.config.override(
                version='v0.0.301', use_cache=True, anon=True, storage_options={'region': 'us-west-2'}):
            parallel = self.build(input_dir_name='parallel', session_workers=2)
        audits = [json.loads((source / f'{s}.audit.json').read_text()) for s in ('s1', 's2')]
        self.assertEqual(len({a['pid'] for a in audits}), 2)
        self.assertNotIn(os.getpid(), {a['pid'] for a in audits})
        for audit in audits:
            self.assertEqual(audit['version'], 'v0.0.301')
            self.assertTrue(audit['anon'])
            self.assertTrue(audit['use_cache'])
            self.assertEqual(audit['session_type'], 'naive')
            self.assertTrue(audit['with_behavior_filter'])
            self.assertEqual(audit['storage_options']['skip_signature'], 'true')
        self.assertEqual(cache.dr_datacube.config.version, original_version)
        for area in ('MOs', 'SCm'):
            assert_frame_equal(pl.read_parquet(serial / f'{area}.parquet'),
                               pl.read_parquet(parallel / f'{area}.parquet'))
            self.assertEqual(cache.sidecar(serial / f'{area}.parquet').read_text(),
                             cache.sidecar(parallel / f'{area}.parquet').read_text())
        with patch.object(cache, 'ProcessPoolExecutor', side_effect=AssertionError('Pool on cache hit')):
            self.assertEqual(self.build(input_dir_name='parallel', session_workers=4), parallel)

    def test_worker_failure_preserves_completed_sessions_for_resume(self):
        source = self.process_sources()
        (source / 'fail_s2').touch()
        (source / 'barrier').touch()
        root = self.root / self.settings.cache_name
        checkpoint = cache.sidecar(root / '_sessions/s1/SCm.parquet')
        with self.process_pool(source, checkpoint), self.assertRaisesRegex(RuntimeError, 'session s2'):
            self.build(session_workers=2)
        self.assertTrue(checkpoint.exists())
        self.assertFalse((root / 'MOs.parquet').exists())
        self.assertFalse((root / 'SCm.parquet').exists())
        self.fetch.reset_mock()
        self.build(session_workers=1)
        self.assertEqual(self.fetch.call_count, 1)
        self.assertEqual(self.fetch.call_args.kwargs['session_id'], 's2')
        self.assertEqual(pl.read_parquet(root / 'MOs.parquet').height, 3)

    def test_worker_setting_validation_and_cli(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(workers=value), self.assertRaisesRegex(ValueError, 'positive integer'):
                self.build(session_workers=value)
        with patch('sys.argv', ['run_capsule.py', '--session_workers', '3']):
            params = pipeline.Params()
        self.assertEqual(params.session_workers, 3)
        self.assertNotIn('session_workers', params.model_dump())
        with patch('sys.argv', ['test']), self.assertRaises(ValueError):
            pipeline.Params(session_workers=0)


if __name__ == '__main__':
    unittest.main()
