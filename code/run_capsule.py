from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Sequence
from typing import Literal

import polars as pl
import polars_ds as pds
import polars_vec_ops as vec
import numpy as np
import pydantic_settings
import pydantic
import upath

from trajectory_metrics import (
    compute_condition_projections,
    compute_trajectory_metrics,
    fixed_block_folds,
    has_good_block_coverage,
    normalize_by_baseline_rate,
    signed_rms,
    time_bin_centers,
    window_mask,
)

PSTH_DIR = upath.UPath('s3://aind-scratch-data/dynamic-routing/psths')
NEURAL_TRAJ_DIR = upath.UPath('s3://aind-scratch-data/dynamic-routing/neural_trajectory_separation_all_conditions')
decoding_parquet_path = '/root/capsule/data/all_trials_with_predict_proba.parquet'

# Minimum number of unique neurons required for a session/area to be included.
MIN_UNITS_PER_SESSION_AREA = 10

# Keep disabled entries as None to preserve condition IDs. To re-enable one,
# replace its None entry with the commented condition pair.
conditions_to_compare = (

    # aud targets
    [['is_aud_target', 'is_aud_rewarded', 'is_hit'], ['is_aud_target', 'is_vis_rewarded', 'is_correct_reject']],
    [['is_aud_target', 'is_aud_rewarded', 'is_hit'], ['is_aud_target', 'is_vis_rewarded', 'is_false_alarm']],
    #[['is_aud_target', 'is_aud_rewarded', 'is_hit', 'is_decoder_correct', 'is_decoder_confident'], ['is_aud_target', 'is_vis_rewarded', 'is_false_alarm', 'is_decoder_correct', 'is_decoder_confident']],
    None,  # Disabled decoder comparison; reserve historical condition ID 2.


    # vis targets
    [['is_vis_target', 'is_vis_rewarded', 'is_hit'], ['is_vis_target', 'is_aud_rewarded', 'is_correct_reject']],
    [['is_vis_target', 'is_vis_rewarded', 'is_hit'], ['is_vis_target', 'is_aud_rewarded', 'is_false_alarm']],
    #[['is_vis_target', 'is_vis_rewarded', 'is_hit', 'is_decoder_correct', 'is_decoder_confident'], ['is_vis_target', 'is_aud_rewarded', 'is_false_alarm', 'is_decoder_correct', 'is_decoder_confident']],
    None,  # Disabled decoder comparison; reserve historical condition ID 5.

    [['is_vis_target', 'is_vis_rewarded', 'is_hit', 'is_grating_phase_half'], ['is_vis_target', 'is_aud_rewarded', 'is_correct_reject', 'is_grating_phase_half']],
    [['is_vis_target', 'is_vis_rewarded', 'is_hit', 'is_grating_phase_half'], ['is_vis_target', 'is_aud_rewarded', 'is_false_alarm', 'is_grating_phase_half']],
    #[['is_vis_target', 'is_vis_rewarded', 'is_hit', 'is_decoder_correct', 'is_decoder_confident', 'is_grating_phase_half'], ['is_vis_target', 'is_aud_rewarded', 'is_false_alarm', 'is_decoder_correct', 'is_decoder_confident', 'is_grating_phase_half']],
    None,  # Disabled decoder comparison; reserve historical condition ID 8.

    [['is_vis_target', 'is_vis_rewarded', 'is_hit', 'is_grating_phase_zero'], ['is_vis_target', 'is_aud_rewarded', 'is_correct_reject', 'is_grating_phase_zero']],
    [['is_vis_target', 'is_vis_rewarded', 'is_hit', 'is_grating_phase_zero'], ['is_vis_target', 'is_aud_rewarded', 'is_false_alarm', 'is_grating_phase_zero']],
    #[['is_vis_target', 'is_vis_rewarded', 'is_hit', 'is_decoder_correct', 'is_decoder_confident', 'is_grating_phase_zero'], ['is_vis_target', 'is_aud_rewarded', 'is_false_alarm', 'is_decoder_correct', 'is_decoder_confident', 'is_grating_phase_zero']],
    None,  # Disabled decoder comparison; reserve historical condition ID 11.
    

    # aud nontargets
    [['is_aud_nontarget', 'is_aud_rewarded', 'is_correct_reject'], ['is_aud_nontarget', 'is_vis_rewarded', 'is_correct_reject']],


    # vis nontargets
    [['is_vis_nontarget', 'is_grating_phase_zero', 'is_vis_rewarded', 'is_correct_reject'], ['is_vis_nontarget', 'is_grating_phase_zero', 'is_aud_rewarded', 'is_correct_reject']],
    [['is_vis_nontarget', 'is_grating_phase_half', 'is_vis_rewarded', 'is_correct_reject'], ['is_vis_nontarget', 'is_grating_phase_half', 'is_aud_rewarded', 'is_correct_reject']],    
)

    
condition_cols = set()
for conds in conditions_to_compare:
    if conds is None:
        continue
    for cond in conds:
        condition_cols.update(cond)
condition_cols = sorted(condition_cols)

#Create mapping of null_condition_pairs to integers for easy storage and lookup
integer_to_condition = {i: cond for i, cond in enumerate(conditions_to_compare) if cond is not None}

# Keep historical numeric condition IDs stable. Catch comparisons have named files.
CATCH_COMPARISONS = {
    'catch_visual_unrewarded': (['is_vis_target', 'is_aud_rewarded', 'is_correct_reject'],
                                ['is_catch', 'is_aud_rewarded', 'is_no_response'], 'is_aud_rewarded', 3),
    'catch_visual_rewarded': (['is_vis_target', 'is_vis_rewarded', 'is_hit'],
                              ['is_catch', 'is_vis_rewarded', 'is_no_response'], 'is_vis_rewarded', 3),
    'catch_auditory_unrewarded': (['is_aud_target', 'is_vis_rewarded', 'is_correct_reject'],
                                  ['is_catch', 'is_vis_rewarded', 'is_no_response'], 'is_vis_rewarded', 0),
    'catch_auditory_rewarded': (['is_aud_target', 'is_aud_rewarded', 'is_hit'],
                                ['is_catch', 'is_aud_rewarded', 'is_no_response'], 'is_aud_rewarded', 0),
}


class Params(pydantic_settings.BaseSettings):
    input_dir_name: str | None = None
    datacube_version: str | None = None
    session_type: Literal['brainwide', 'naive'] = pydantic.Field(
        'brainwide', description='Cohort: naive uses engagement without a d-prime requirement.'
    )
    cache_only: bool = pydantic.Field(False, exclude=True)
    session_workers: int = pydantic.Field(default_factory=lambda: min(4, os.cpu_count() or 1),
                                         ge=1, exclude=True)
    psth_pre_s: float = pydantic.Field(0.5, ge=0)
    psth_post_s: float = pydantic.Field(0.5, gt=0)
    psth_bin_size_s: float = pydantic.Field(0.001, gt=0)
    datacube_use_cache: bool = True
    datacube_anon: bool = True
    decoding_parquet_path: str = decoding_parquet_path
    output_dir_name: str = pydantic.Field('test', exclude=True)
    skip_existing: bool = pydantic.Field(True, exclude=True)
    areas_to_process: list[str] | None = pydantic.Field(None, exclude=True)
    unit_groups: dict[str, list[str]] = pydantic.Field(default_factory=dict)
    comparison_set: Literal['context', 'catch', 'all'] = 'all'
    min_trials_per_condition_block: int = pydantic.Field(1, ge=1)

    @pydantic.field_validator('areas_to_process')
    @classmethod
    def normalize_empty_area_list(cls, areas: list[str] | None) -> list[str] | None:
        # CliSettingsSource can parse the JSON argument '[]' as [''].
        return [] if areas == [''] else areas

    @pydantic.field_validator('unit_groups')
    @classmethod
    def validate_unit_groups(cls, groups: dict[str, list[str]]) -> dict[str, list[str]]:
        for name, unit_ids in groups.items():
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
                raise ValueError(f"Invalid unit group name: {name!r}")
            groups[name] = _validate_unit_ids(unit_ids)
        return groups

    conv_kernel_s: float = 0.01
    decoder_areas_to_average: list[str] = pydantic.Field(default_factory=lambda: sorted(['ACAd', 'AId', 'AIp', 'FRP', 'ILA', 'MOs', 'MOp', 'ORBl', 'ORBvl', 'PL', 'SSp', 'SSs', 'MRN', 'SCm', 'CP']))
    baseline_start_s: float = -0.5
    baseline_end_s: float = -0.01
    baseline_rate_floor_hz: float = pydantic.Field(1.0, gt=0)
    projection_stimulus_start_s: float = 0.0
    projection_stimulus_end_s: float = 0.1
    good_block_dprime_threshold: float = 1.0
    good_block_min_contingent_rewards: int = 10
    min_units_per_session_area: int = pydantic.Field(
        MIN_UNITS_PER_SESSION_AREA
    )
    min_units_across_sessions: int = pydantic.Field(500, exclude=True)
    integer_id_to_condition_mapping: dict[int, list[list[str], list[str]]] = pydantic.Field(default_factory=lambda: integer_to_condition)

    # set the priority of the input sources:
    @classmethod  
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        *args,
        **kwargs,
    ):
        # instantiating the class will use arguments passed directly, or provided via the command line/app panel
        # the order of the sources below defines the priority (highest to lowest):
        # - for each field in the class, the first source that contains a value will be used
        return (
            init_settings,
            pydantic_settings.sources.JsonConfigSettingsSource(settings_cls, json_file='parameters.json'),
            pydantic_settings.CliSettingsSource(settings_cls, cli_parse_args=True),
        )


def sessions_with_good_fold_coverage(
    trials: pl.DataFrame, performance: pl.DataFrame, params: Params
) -> list[str]:
    """Return sessions with an eligible block of each context in both fixed folds.

    This is a session-level eligibility check. It does not remove any trials or blocks
    from sessions that pass. Naive sessions require engagement only; brainwide
    sessions additionally require the configured cross-modality d-prime.
    """
    good_blocks_by_session: dict[str, set[int]] = {}
    good_block_rows = (
        performance
        .filter(
            (pl.col('cross_modality_dprime') >= params.good_block_dprime_threshold)
            if params.session_type == 'brainwide' else pl.lit(True),
            pl.col('n_contingent_rewards')
            >= params.good_block_min_contingent_rewards,
        )
        .select('session_id', 'block_index')
        .unique()
    )
    for session_id, block_index in good_block_rows.iter_rows():
        good_blocks_by_session.setdefault(str(session_id), set()).add(int(block_index))

    block_contexts = (
        trials
        .select('session_id', 'block_index', 'is_aud_rewarded', 'is_vis_rewarded')
        .unique()
        .sort('session_id', 'block_index')
    )
    eligible_sessions = []
    for session_blocks in block_contexts.partition_by('session_id', maintain_order=True):
        session_id = str(session_blocks['session_id'][0])
        block_indices = [int(v) for v in session_blocks['block_index']]
        context_ids = []
        for is_aud, is_vis in session_blocks.select(
            'is_aud_rewarded', 'is_vis_rewarded'
        ).iter_rows():
            if bool(is_aud) == bool(is_vis):
                context_ids = []
                break
            context_ids.append(1 if is_aud else 2)
        if context_ids and has_good_block_coverage(
            block_indices,
            context_ids,
            good_blocks_by_session.get(session_id, set()),
        ):
            eligible_sessions.append(session_id)
    return eligible_sessions


def _validate_unit_ids(unit_ids: Sequence[str]) -> list[str]:
    if isinstance(unit_ids, (str, bytes)) or len(unit_ids) == 0:
        raise ValueError('unit_ids must be a nonempty sequence of unit ID strings')
    if any(not isinstance(unit_id, str) or not unit_id.strip() for unit_id in unit_ids):
        raise ValueError('unit_ids must contain nonempty strings')
    return sorted(set(unit_ids))


def select_unit_psths(psths: pl.DataFrame, unit_ids: Sequence[str]) -> pl.DataFrame:
    """Select explicit datacube unit IDs, rejecting IDs absent from the input."""
    requested = _validate_unit_ids(unit_ids)
    selected = psths.filter(pl.col('unit_id').is_in(requested))
    missing = set(requested) - set(selected['unit_id'].unique().to_list())
    if missing:
        raise ValueError(f"Requested unit IDs not found in PSTHs: {sorted(missing)}")
    return selected


def compute_trajectory_separation_for_condition_pair(
    area_psth_df: pl.DataFrame,
    condition_1: list[str],
    condition_2: list[str],
    params: Params,
    psth_params: dict,
    *,
    unit_ids: Sequence[str] | None = None,
    comparison_mode: Literal['alternating_blocks', 'within_block'] = 'alternating_blocks',
    context_column: str | None = None,
) -> pl.DataFrame:
    """Compute per-session metrics for an area or an explicit population.

    ``unit_ids`` selects from the supplied PSTHs before applying unit thresholds.
    IDs must be the full datacube unit IDs; duplicates are counted only once.
    With ``None``, all supplied units are used, preserving area-based behavior.

    ``within_block`` requires both conditions in every selected-context block,
    with complete coverage for each retained unit. Pass the full session table
    and include the context flag in both condition lists when specifying
    ``context_column``. Folds retain the full session's chronological boundary.
    """
    if unit_ids is not None:
        area_psth_df = select_unit_psths(area_psth_df, unit_ids)
    if comparison_mode not in {'alternating_blocks', 'within_block'}:
        raise ValueError(f'Unknown comparison mode: {comparison_mode}')
    if context_column not in {None, 'is_aud_rewarded', 'is_vis_rewarded'}:
        raise ValueError('context_column must be a rewarded-context flag or None')
    if context_column and comparison_mode != 'within_block':
        raise ValueError('context_column is only supported for within_block comparisons')
    condition_1_expr = pl.all_horizontal([pl.col(c) for c in condition_1])
    condition_2_expr = pl.all_horizontal([pl.col(c) for c in condition_2])
    if area_psth_df.filter(condition_1_expr & condition_2_expr).height:
        raise ValueError('Comparison conditions must select disjoint trials')

    bin_size_s = float(psth_params['bin_size_s'])
    kernel_bins_float = params.conv_kernel_s / bin_size_s
    kernel_bins = round(kernel_bins_float)
    if kernel_bins < 1 or not np.isclose(kernel_bins_float, kernel_bins):
        raise ValueError(
            f"conv_kernel_s ({params.conv_kernel_s}) must be a positive integer "
            f"multiple of bin_size_s ({bin_size_s})"
        )
    # Binary spike counts convolved with this kernel are expressed in spikes/s (Hz).
    convolution_kernel = np.full(
        kernel_bins, 1.0 / (kernel_bins * bin_size_s), dtype=np.float64
    )

    empty_schema = {
        'session_id': pl.String,
        # Primary output: baseline-corrected cross-validated signed RMS distance.
        'traj_separation': pl.List(pl.Float64),
        'traj_separation_rate_normalized': pl.List(pl.Float64),
        'traj_separation_raw': pl.List(pl.Float64),
        'baseline_separation': pl.Float64,
        'median_baseline_rate_hz': pl.Float64,
        'n_units_below_rate_floor': pl.Int64,
        'baseline_axis_projection': pl.List(pl.Float64),
        'baseline_axis_projection_condition_1': pl.List(pl.Float64),
        'baseline_axis_projection_condition_2': pl.List(pl.Float64),
        'orthogonal_stimulus_projection': pl.List(pl.Float64),
        'baseline_axis_alignment': pl.Float64,
        'orthogonal_axis_alignment': pl.Float64,
        'n_units': pl.Int64,
        'unit_ids': pl.List(pl.String),
        'fold_1_blocks': pl.List(pl.Int64),
        'fold_2_blocks': pl.List(pl.Int64),
    }
    if comparison_mode == 'within_block':
        empty_schema.update({
            'comparison_mode': pl.String,
            'trial_count_blocks': pl.List(pl.Int64),
            'n_trials_condition_1': pl.List(pl.Int64),
            'n_trials_condition_2': pl.List(pl.Int64),
        })

    results = []
    n_omitted = 0
    session_unit_counts = (
        area_psth_df
        .select('session_id', 'unit_id')
        .unique()
        .group_by('session_id')
        .agg(pl.col('unit_id').n_unique().alias('n_area_units'))
    )
    session_unit_count_by_id = dict(session_unit_counts.iter_rows())
    session_list = area_psth_df['session_id'].unique().sort()
    for isess, session in enumerate(session_list):
        print(f"\rSession: {isess + 1} of {len(session_list)}", end="", flush=True)
        if (
            params.min_units_per_session_area
            and session_unit_count_by_id.get(session, 0)
            < params.min_units_per_session_area
        ):
            n_omitted += 1
            continue
        binned = (
            area_psth_df
            .filter(pl.col('session_id') == session)
            .with_columns(
                pl.when(condition_1_expr).then(pl.lit(1))
                .when(condition_2_expr).then(pl.lit(2))
                .otherwise(pl.lit(None))
                .alias('condition_id')
            )
            .drop_nulls(subset=['binarized_spike_times', 'condition_id'])
            .with_columns(pl.col('binarized_spike_times').cast(pl.List(pl.Float32)))
            .select(
                'unit_id', 'condition_id', 'binarized_spike_times', 'trial_index',
                'block_index', 'session_id'
            )
            .explode('binarized_spike_times')
            .group_by(
                'unit_id', 'trial_index', 'condition_id', 'block_index', 'session_id',
                maintain_order=True,
            )
            .agg(
                (pds.convolve(
                    x='binarized_spike_times',
                    kernel=convolution_kernel,
                    mode='same',
                    method='direct',
                ) if kernel_bins > 1 else pl.col('binarized_spike_times') / bin_size_s).alias('firing_rate')
            )
            .sort('unit_id', 'trial_index')
        )

        if binned.height == 0:
            n_omitted += 1
            continue

        block_info = (
            binned
            .select('block_index', 'condition_id', 'trial_index')
            .unique()
            .group_by('block_index', 'condition_id')
            .agg(pl.len().alias('n_trials'))
            .sort('block_index')
        )
        block_indices = [int(v) for v in block_info['block_index']]
        condition_ids = [int(v) for v in block_info['condition_id']]
        if comparison_mode == 'alternating_blocks':
            folds = fixed_block_folds(block_indices, condition_ids)
        else:
            # Determine chronological folds from ALL session blocks, before the
            # condition filter. A missing catch block must not move the boundary.
            context_rows = (
                area_psth_df.filter(pl.col('session_id') == session)
                .select('block_index', 'is_aud_rewarded', 'is_vis_rewarded')
                .unique().sort('block_index')
            )
            full_blocks = context_rows['block_index'].to_list()
            contexts = [1 if aud and not vis else 2 if vis and not aud else 0
                        for aud, vis in context_rows.select('is_aud_rewarded', 'is_vis_rewarded').iter_rows()]
            full_folds = fixed_block_folds(full_blocks, contexts)
            expected_blocks = set(context_rows.filter(pl.col(context_column))['block_index'].to_list()
                                  if context_column else full_blocks)
            counts = {(b, c): n for b, c, n in block_info.iter_rows()}
            complete = (set(counts) == {(b, c) for b in expected_blocks for c in [1, 2]}
                        and all(n >= params.min_trials_per_condition_block for n in counts.values()))
            folds = (tuple(frozenset(f & expected_blocks) for f in full_folds)
                     if full_folds and complete else None)
            if folds and not all(folds):
                folds = None
        if folds is None:
            n_omitted += 1
            continue

        # Context contrasts use XYX | YXY to balance block-index centroids.
        # Within-block contrasts instead give both conditions identical blocks
        # and weights; subtracting fold means averages their matched differences.
        fold_1_blocks, fold_2_blocks = folds
        block_means = (
            binned
            .group_by('unit_id', 'block_index', 'condition_id')
            .agg(vec.mean('firing_rate').alias('block_mean'))
        )
        if comparison_mode == 'within_block':
            # Both conditions must use identical blocks for EVERY retained unit.
            # Otherwise differing block weights could turn drift into separation.
            complete_units = (
                binned.group_by('unit_id', 'block_index', 'condition_id')
                .agg(pl.col('trial_index').n_unique().alias('n'))
                .group_by('unit_id')
                .agg(pl.len().alias('n_cells'), pl.col('n').min().alias('min_n'))
                .filter(pl.col('n_cells') == 2 * len(expected_blocks),
                        pl.col('min_n') >= params.min_trials_per_condition_block)
                .select('unit_id')
            )
            block_means = block_means.join(complete_units, on='unit_id', how='semi')
            if block_means.is_empty():
                n_omitted += 1
                continue

        def fold_condition_means(
            fold_blocks: frozenset[int], fold_name: str
        ) -> pl.DataFrame:
            return (
                block_means
                .filter(pl.col('block_index').is_in(list(fold_blocks)))
                .group_by('unit_id', 'condition_id')
                .agg(vec.mean('block_mean').alias('condition_mean'))
                .pivot(on='condition_id', values='condition_mean')
                .drop_nulls(subset=['1', '2'])
                .select(
                    'unit_id',
                    pl.col('1').alias(f'condition_1_{fold_name}'),
                    pl.col('2').alias(f'condition_2_{fold_name}'),
                    pl.col('1').sub('2').alias(f'delta_{fold_name}'),
                )
            )

        joined = (
            fold_condition_means(fold_1_blocks, 'fold_1')
            .join(
                fold_condition_means(fold_2_blocks, 'fold_2'),
                on='unit_id',
                how='inner',
            )
            .sort('unit_id')
        )
        if joined.height == 0 or joined.height < params.min_units_per_session_area:
            n_omitted += 1
            continue

        delta_fold_1 = np.asarray(joined['delta_fold_1'].to_list(), dtype=np.float64)
        delta_fold_2 = np.asarray(joined['delta_fold_2'].to_list(), dtype=np.float64)
        if delta_fold_1.ndim != 2 or delta_fold_1.shape != delta_fold_2.shape:
            raise ValueError(f"invalid fold arrays for session {session}")

        time_s = time_bin_centers(
            n_timepoints=delta_fold_1.shape[1],
            bin_size_s=bin_size_s,
            pre_s=float(psth_params['pre']),
        )
        baseline_mask = window_mask(
            time_s, params.baseline_start_s, params.baseline_end_s
        )
        stimulus_mask = window_mask(
            time_s,
            params.projection_stimulus_start_s,
            params.projection_stimulus_end_s,
        )
        metrics = compute_trajectory_metrics(
            delta_fold_1, delta_fold_2, baseline_mask, stimulus_mask
        )

        # Estimate one operating-rate scale per unit from the qualifying trials in
        # all six blocks. Trial means are formed within block above, so averaging
        # these baseline rates gives every block equal weight and pools conditions.
        block_baseline_rates_by_unit: dict[object, list[float]] = {}
        for unit_id, block_mean in block_means.select(
            'unit_id', 'block_mean'
        ).iter_rows():
            block_trace = np.asarray(block_mean, dtype=np.float64)
            if block_trace.ndim != 1 or block_trace.size != baseline_mask.size:
                raise ValueError(
                    f"invalid block mean for session {session}, unit {unit_id}"
                )
            block_baseline_rates_by_unit.setdefault(unit_id, []).append(
                float(block_trace[baseline_mask].mean())
            )
        baseline_rate_hz = np.asarray(
            [
                np.mean(block_baseline_rates_by_unit[unit_id])
                for unit_id in joined['unit_id'].to_list()
            ],
            dtype=np.float64,
        )
        normalized_delta_fold_1, normalized_delta_fold_2, _ = (
            normalize_by_baseline_rate(
                delta_fold_1,
                delta_fold_2,
                baseline_rate_hz,
                params.baseline_rate_floor_hz,
            )
        )
        normalized_metrics = compute_trajectory_metrics(
            normalized_delta_fold_1,
            normalized_delta_fold_2,
            baseline_mask,
            stimulus_mask,
        )
        condition_projections = compute_condition_projections(
            np.asarray(joined['condition_1_fold_1'].to_list(), dtype=np.float64),
            np.asarray(joined['condition_2_fold_1'].to_list(), dtype=np.float64),
            np.asarray(joined['condition_1_fold_2'].to_list(), dtype=np.float64),
            np.asarray(joined['condition_2_fold_2'].to_list(), dtype=np.float64),
            baseline_mask,
        )
        n_units = joined.height

        results.append(
            pl.DataFrame(
                {
                    'session_id': [session],
                    'traj_separation': [
                        signed_rms(metrics.baseline_corrected_d2, n_units).tolist()
                    ],
                    'traj_separation_rate_normalized': [
                        signed_rms(
                            normalized_metrics.baseline_corrected_d2, n_units
                        ).tolist()
                    ],
                    'traj_separation_raw': [
                        signed_rms(metrics.raw_d2, n_units).tolist()
                    ],
                    'baseline_separation': [
                        signed_rms(metrics.baseline_d2, n_units)
                    ],
                    'median_baseline_rate_hz': [
                        float(np.median(baseline_rate_hz))
                    ],
                    'n_units_below_rate_floor': [
                        int(np.sum(baseline_rate_hz < params.baseline_rate_floor_hz))
                    ],
                    'baseline_axis_projection': [
                        metrics.baseline_axis_projection.tolist()
                    ],
                    'baseline_axis_projection_condition_1': [
                        condition_projections.condition_1.tolist()
                    ],
                    'baseline_axis_projection_condition_2': [
                        condition_projections.condition_2.tolist()
                    ],
                    'orthogonal_stimulus_projection': [
                        metrics.orthogonal_stimulus_projection.tolist()
                    ],
                    'baseline_axis_alignment': [metrics.baseline_axis_alignment],
                    'orthogonal_axis_alignment': [metrics.orthogonal_axis_alignment],
                    'n_units': [n_units],
                    'unit_ids': [joined['unit_id'].to_list()],
                    'fold_1_blocks': [sorted(fold_1_blocks)],
                    'fold_2_blocks': [sorted(fold_2_blocks)],
                    **({
                        'comparison_mode': [comparison_mode],
                        'trial_count_blocks': [sorted(expected_blocks)],
                        'n_trials_condition_1': [[counts[b, 1] for b in sorted(expected_blocks)]],
                        'n_trials_condition_2': [[counts[b, 2] for b in sorted(expected_blocks)]],
                    } if comparison_mode == 'within_block' else {}),
                },
                schema=empty_schema,
            )
        )

    if n_omitted:
        print(
            f"\n  omitted {n_omitted}/{len(session_list)} sessions; each condition "
            "pair requires at least "
            f"{params.min_units_per_session_area} selected units and qualifying trials "
            + ("in all six consecutive alternating blocks" if comparison_mode == 'alternating_blocks'
               else "with both conditions in every selected-context block of a complete six-block session")
        )
    return pl.concat(results, how='diagonal') if results else pl.DataFrame(schema=empty_schema)


def write_trajectory_separation_for_area(
    area: str, params: Params, psth_params: dict, trials: pl.DataFrame
):
    psth_dir = PSTH_DIR / params.input_dir_name
    psth_path = psth_dir / f"{area}.parquet"
    area_traj_directory = NEURAL_TRAJ_DIR / params.output_dir_name

    area_psths = pl.read_parquet(psth_path.as_posix())
    write_trajectory_separation_for_population(
        area_psths, area, area_traj_directory, params, psth_params, trials
    )


def write_trajectory_separation_for_population(
    population_psths: pl.DataFrame,
    population_name: str,
    output_directory: upath.UPath,
    params: Params,
    psth_params: dict,
    trials: pl.DataFrame,
) -> None:
    """Write the same condition-pair metrics for any supplied population."""
    output_directory.mkdir(parents=True, exist_ok=True)

    run_catch = params.comparison_set in {'catch', 'all'}
    required_columns = set(condition_cols) if params.comparison_set != 'catch' else set()
    if run_catch:
        trials = trials.with_columns((~pl.col('is_response')).alias('is_no_response'))
        catch_trials = trials.filter(pl.col('is_catch'))
        if catch_trials.is_empty():
            raise ValueError('No catch trials in the eligible trial table')
        if 'stim_start_time' not in trials.columns or catch_trials.filter(
            pl.col('stim_start_time').is_null() | ~pl.col('stim_start_time').is_finite()
        ).height:
            raise ValueError('Catch trials require finite nominal stim_start_time alignment timestamps')
        for c1, c2, _, _ in CATCH_COMPARISONS.values():
            required_columns.update(c1 + c2)
        required_columns.update(['is_aud_rewarded', 'is_vis_rewarded'])
        # Record the actual inputs/settings next to the named outputs, including
        # for direct Python callers that do not use the capsule entry point.
        manifest = dict(version=1, psth_params=psth_params,
                        params=params.model_dump(),
                        min_units_per_session_area=params.min_units_per_session_area,
                        min_units_across_sessions=params.min_units_across_sessions,
                        comparisons={name: dict(condition_1=c1, condition_2=c2,
                                                context_column=context, reference_condition_id=reference)
                                     for name, (c1, c2, context, reference) in CATCH_COMPARISONS.items()})
        manifest_path = output_directory / 'catch_analysis.json'
        if params.skip_existing and not manifest_path.exists() and any(output_directory.glob('*.parquet')):
            raise ValueError('Existing outputs have no catch analysis provenance; use a fresh output directory '
                             'or skip_existing=False to recompute with matching settings')
        if params.skip_existing and manifest_path.exists():
            # JSON roundtrip normalizes integer keys in the historical ID map.
            previous_manifest = json.loads(manifest_path.read_text())
            previous_manifest.get('params', {}).setdefault('session_type', 'brainwide')
            if previous_manifest != json.loads(json.dumps(manifest)):
                raise ValueError('Catch analysis settings changed; use a new output directory or skip_existing=False')
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')

    ### identify trials columns that are missing from psths df and must be added
    cols_to_add = (required_columns | {'block_index'}) - set(population_psths.columns)
    cols_to_add = list(cols_to_add) + ['session_id', 'trial_index']

    ### join with trials
    population_psths = (
        population_psths
        .join(trials.select(cols_to_add), on=['session_id', 'trial_index'])
    )
    if run_catch and population_psths.filter(pl.col('is_catch')).is_empty():
        raise ValueError(f'No catch PSTHs found for {population_name}; regenerate the source PSTHs with catch trials')
    
    def get_parquet_path(condition_id) -> upath.UPath:
        return output_directory / f"{population_name}_{condition_id}.parquet"

    context_comparisons = conditions_to_compare if params.comparison_set != 'catch' else ()
    for icond, cond_pair in enumerate(context_comparisons):
        if cond_pair is None:
            continue
        if (path := get_parquet_path(icond)).exists() and params.skip_existing:
            print(f"\nSkipping: {path.as_posix()} already exists.")
            continue

        condition_1, condition_2 = cond_pair
        traj_df = compute_trajectory_separation_for_condition_pair(
            population_psths, condition_1, condition_2, params, psth_params
        )
        traj_df = traj_df.with_columns(pl.lit(icond).alias('condition_pair_id'))
        print(f"\nWriting {path.as_posix()}")
        (
            traj_df
            .sort('session_id')
            .write_parquet(path.as_posix())  # one row per session (cross-validated estimate)
        )

    if run_catch:
        for name, (c1, c2, context, _) in CATCH_COMPARISONS.items():
            path = get_parquet_path(name)
            if path.exists() and params.skip_existing:
                print(f'\nSkipping: {path.as_posix()} already exists.')
                continue
            result = compute_trajectory_separation_for_condition_pair(
                population_psths, c1, c2, params, psth_params,
                comparison_mode='within_block', context_column=context,
            ).with_columns(pl.lit(name).alias('comparison_name'))
            result.write_parquet(path.as_posix())


def load_decoder_results(params: Params) -> pl.DataFrame | None:
    """Load optional predictions only when an enabled comparison uses them."""
    needs_decoder = any(
        column.startswith('is_decoder_')
        for pair in conditions_to_compare if pair is not None
        for condition in pair for column in condition
    )
    if (params.cache_only or params.comparison_set == 'catch'
            or not params.decoder_areas_to_average or not needs_decoder):
        return None
    path = upath.UPath(params.decoding_parquet_path)
    if not path.exists():
        logging.warning('Decoder results not found at %s; continuing without decoder predictions.', path)
        return None
    try:
        decoding = pl.read_parquet(path.as_posix())
    except FileNotFoundError:
        logging.warning('Decoder results disappeared at %s; continuing without decoder predictions.', path)
        return None
    if decoding.is_empty():
        logging.warning('Decoder results at %s are empty; continuing without decoder predictions.', path)
        return None
    area_columns = [f'{area}_predict_proba' for area in params.decoder_areas_to_average]
    missing = {'session_id', 'trial_index', *area_columns} - set(decoding.columns)
    if missing:
        logging.warning('Decoder results at %s lack columns %s; continuing without decoder predictions.',
                        path, sorted(missing))
        return None
    return (
        decoding
        .with_columns(pl.col(area_columns).fill_nan(None))
        .with_columns(pl.mean_horizontal(area_columns).alias('predict_proba'))
        .with_columns(predict_proba_quintile=pl.col('predict_proba').cut(
            [0.2, 0.4, 0.6, 0.8], include_breaks=False))
        .select('session_id', 'trial_index', 'predict_proba', 'predict_proba_quintile')
    )


def prepare_trial_flags(trials: pl.DataFrame, decoding_df: pl.DataFrame | None = None) -> pl.DataFrame:
    """Add condition flags without dropping catches absent from decoder outputs."""
    trials = trials.with_columns(
        is_no_response=~pl.col('is_response'),
        is_grating_phase_zero=pl.col('grating_phase').eq(0),
        is_grating_phase_half=pl.col('grating_phase').eq(0.5),
    )
    if decoding_df is not None:
        decoding_df = decoding_df.with_columns(pl.col('predict_proba').fill_nan(None))
        trials = trials.join(decoding_df, on=['trial_index', 'session_id'], how='left', validate='m:1')
        trials = trials.with_columns(
            is_decoder_confident=pl.col('predict_proba').sub(0.5).abs().gt(0.1).fill_null(False),
            is_decoder_correct=(((pl.col('predict_proba') < 0.5) & pl.col('is_aud_rewarded'))
                                | ((pl.col('predict_proba') > 0.5) & pl.col('is_vis_rewarded'))).fill_null(False),
        ).with_columns(
            is_decoder_incorrect=(pl.col('predict_proba').is_not_null() & ~pl.col('is_decoder_correct')),
        )
    else:
        trials = trials.with_columns(is_decoder_confident=pl.lit(False),
                                     is_decoder_correct=pl.lit(False),
                                     is_decoder_incorrect=pl.lit(False))
    return trials


def load_unit_group_psths(
    unit_ids: Sequence[str], psth_directory: upath.UPath
) -> pl.DataFrame:
    """Load selected units across area files without materializing other units.

    Repeated unit/trial rows across area files are counted once. Missing IDs are
    checked before session/trial eligibility filtering.
    """
    requested = _validate_unit_ids(unit_ids)
    paths = sorted(psth_directory.glob('*.parquet'), key=str)
    if not paths:
        raise FileNotFoundError(f"No PSTH area files found in {psth_directory}")
    selected = pl.concat(
        [
            pl.scan_parquet(path.as_posix()).filter(pl.col('unit_id').is_in(requested))
            for path in paths
        ],
        how='diagonal_relaxed',
    ).collect()
    return select_unit_psths(selected, requested).unique(
        subset=['session_id', 'unit_id', 'trial_index'], maintain_order=True
    )


def write_trajectory_separation_for_unit_group(
    group_name: str,
    unit_ids: Sequence[str],
    params: Params,
    psth_params: dict,
    trials: pl.DataFrame,
) -> None:
    """Write a named unit list under ``unit_groups/<name>/`` in the output run."""
    groups = Params.validate_unit_groups({group_name: _validate_unit_ids(unit_ids)})
    requested = groups[group_name]
    output_directory = NEURAL_TRAJ_DIR / params.output_dir_name / 'unit_groups' / group_name
    manifest_path = output_directory / 'unit_ids.json'
    if params.skip_existing and manifest_path.exists():
        if json.loads(manifest_path.read_text()) != requested:
            raise ValueError(
                f"Unit group {group_name!r} has changed; use a new group/output name "
                "or set skip_existing=False to recompute"
            )
    psths = load_unit_group_psths(requested, PSTH_DIR / params.input_dir_name)
    psths = psths.join(trials.select('session_id').unique(), on='session_id', how='semi')
    n_units = psths['unit_id'].n_unique()
    if n_units < params.min_units_across_sessions:
        print(
            f"Skipping unit group {group_name}: {n_units} units found across eligible "
            f"sessions (min required is {params.min_units_across_sessions})"
        )
        return
    output_directory.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(requested, indent=2))
    write_trajectory_separation_for_population(
        psths, group_name, output_directory, params, psth_params, trials
    )


def prepare_inputs(params: Params):
    """Resolve one release and ensure its reusable single-trial spike cache."""
    import dr_datacube
    from spike_cache import (SpikeSettings, ensure_spike_cache, latest_datacube_version,
                             load_source_tables, normalize_version, read_settings, sidecar)

    if params.input_dir_name and sidecar(PSTH_DIR / params.input_dir_name).exists():
        settings = read_settings(PSTH_DIR / params.input_dir_name)
        if params.datacube_version and normalize_version(params.datacube_version) != settings.datacube_version:
            raise ValueError('Explicit datacube_version does not match the selected spike cache')
        if params.session_type != settings.session_type:
            raise ValueError('session_type does not match the selected spike cache; '
                             'omit input_dir_name to build a cache for this cohort')
    else:
        settings = SpikeSettings(
            params.datacube_version or latest_datacube_version(), pre=params.psth_pre_s,
            post=params.psth_post_s, bin_size_s=params.psth_bin_size_s,
            session_type=params.session_type,
        )
    params.datacube_version = settings.datacube_version
    # Record effective settings, including those supplied by an explicit legacy cache.
    params.psth_pre_s, params.psth_post_s = settings.pre, settings.post
    params.psth_bin_size_s = settings.bin_size_s
    with dr_datacube.config.override(version=settings.datacube_version,
                                    use_cache=params.datacube_use_cache, anon=params.datacube_anon):
        trials, performance, units = load_source_tables(session_type=params.session_type)
        root = ensure_spike_cache(
            settings, trials, units, cache_dir=PSTH_DIR, input_dir_name=params.input_dir_name,
            areas=params.areas_to_process, unit_groups=params.unit_groups,
            session_workers=params.session_workers,
        )
    params.input_dir_name = root.name
    return root, json.loads(sidecar(root).read_text()), trials, performance


def main(params: Params | None = None):
    params = params if params is not None else Params()
    print(f'Preparing {params.session_type} spike inputs for datacube {params.datacube_version or "latest"}')
    psth_root, psth_params_json, trials, performance = prepare_inputs(params)
    print(f'Datacube {params.datacube_version}; spike cache: {psth_root}')
    if params.cache_only:
        return psth_root

    if params.areas_to_process is None:
        areas = [d.stem for d in (psth_root).glob('*.parquet')]
    else:
        areas = params.areas_to_process

    if len(areas) == 0 and not params.unit_groups:
        raise FileNotFoundError(f"No valid PSTH areas found in {psth_root}")

    required_psth_params = {
        'align_to_col', 'pre', 'post', 'bin_size_s', 'as_binarized_array'
    }
    missing_psth_params = required_psth_params - psth_params_json.keys()
    if missing_psth_params:
        raise ValueError(f"PSTH sidecar is missing fields: {sorted(missing_psth_params)}")
    if (
        psth_params_json['align_to_col'] != 'stim_start_time'
        or not psth_params_json['as_binarized_array']
    ):
        raise ValueError(
            "analysis requires stimulus-aligned PSTHs stored as binarized spike arrays"
        )
    available_start_s = -float(psth_params_json['pre'])
    available_end_s = float(psth_params_json['post'])
    if not (
        available_start_s <= params.baseline_start_s
        < params.baseline_end_s <= 0
        <= params.projection_stimulus_start_s
        < params.projection_stimulus_end_s <= available_end_s
    ):
        raise ValueError(
            "baseline and projection stimulus windows must lie within the PSTH: "
            f"available=[{available_start_s}, {available_end_s}], "
            f"baseline=[{params.baseline_start_s}, {params.baseline_end_s}), "
            "projection_stimulus="
            f"[{params.projection_stimulus_start_s}, "
            f"{params.projection_stimulus_end_s})"
        )
    traj_params_json_path = NEURAL_TRAJ_DIR / f'{params.output_dir_name}.json'
    current_metadata = json.loads(json.dumps(psth_params_json | params.model_dump()))
    if params.skip_existing and traj_params_json_path.exists():
        previous_metadata = json.loads(traj_params_json_path.read_text())
        previous_metadata.setdefault('session_type', 'brainwide')
        if previous_metadata != current_metadata:
            raise ValueError('Trajectory input/settings changed; use a new output_dir_name '
                             'or skip_existing=False to recompute')
    traj_params_json_path.parent.mkdir(parents=True, exist_ok=True)
    traj_params_json_path.write_text(json.dumps(current_metadata, indent=4))

    n_sessions_before_block_filter = trials['session_id'].n_unique()
    eligible_sessions = sessions_with_good_fold_coverage(
        trials, performance, params
    )
    trials = trials.filter(pl.col('session_id').is_in(eligible_sessions))
    print(
        f"{'Engaged' if params.session_type == 'naive' else 'Good'}-block fold coverage: retained "
        f"{len(eligible_sessions)}/{n_sessions_before_block_filter} sessions"
    )

    decoding_df = load_decoder_results(params)
    trials = prepare_trial_flags(trials, decoding_df)

    for i, area in enumerate(areas):
        print(f"{i+1}/{len(areas)} | {area}")
        psth_path = psth_root / f"{area}.parquet"
        if not psth_path.exists():
            raise FileNotFoundError(f"PSTH path does not exist: {psth_path}")
        if (m := params.min_units_across_sessions):
            n_units = (
                pl.scan_parquet(psth_path.as_posix())
                .select('session_id', 'unit_id')
                .unique('unit_id')
                .collect()
                .join(trials.select('session_id'), on='session_id', how='inner')
                .select(pl.col('unit_id').n_unique())
                .item()
            )
            if n_units < m:
                print(f"Skipping {area}: {n_units} units found across sessions (min required is {m})")
                continue
        t0 = time.time()
        write_trajectory_separation_for_area(area, params, psth_params_json, trials)
        print(f"Finished {area} in {time.time() - t0:.1f} s")

    for group_name, unit_ids in params.unit_groups.items():
        t0 = time.time()
        print(f"Unit group: {group_name} ({len(unit_ids)} requested units)")
        write_trajectory_separation_for_unit_group(
            group_name, unit_ids, params, psth_params_json, trials
        )
        print(f"Finished {group_name} in {time.time() - t0:.1f} s")

    print(f"\nAll finished")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    main()
