# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Verify compiler/application/analyzer handoffs and semantic replay in both environments."""

import argparse
import json
from pathlib import Path
import subprocess
import struct
import sys

from cell_selection_oracle import CELL_CASES, check_cell_analysis, expected_pairs
from group_flat_width_oracle import (
    FLAT_WIDTH_CASES,
    assert_flat_width_findings,
    flat_width_pairs,
)
from consan_runtime_e2e import (
    Driver,
    HardwareUnavailable,
    PUBLICATION_CASES,
    REPEATED_RECORDING_SECOND_LANES,
    SITE_SELECTION,
    TENSOR_TILES,
    WORKGROUP_SELECTION,
    build_root,
    identity,
    parse_target_arguments,
    recording_group_count,
    recording_peer_offset,
    uniform_store_masks,
    uniform_store_width,
)


def clear_examples(result):
    """Normalize a result for comparison with --examples 0."""
    for execution in result['executions']:
        execution['cross_wave_examples'] = []
        execution['collision_examples'] = []
        execution['ordered_examples'] = []
        execution['unresolved_examples'] = []


class AnalysisDriver(Driver):
    def prepare_original(self, fixture, original):
        self.entry = super().prepare_original(fixture, original)
        if self.args.utf8_entry:
            data = original.read_bytes()
            old = self.entry.encode('utf-8')
            new = old[:-2] + '\u00e9'.encode('utf-8')
            assert len(old) == len(new) and data.count(old) == 6
            renamed = data.replace(old, new)
            shoff = struct.unpack_from('<Q', data, 40)[0]
            shnum = struct.unpack_from('<H', data, 60)[0]
            for index in range(shnum):
                section = struct.unpack_from('<IIQQQQIIQQ', data, shoff + 64 * index)
                if section[2] & 6 == 6:
                    offset, length = section[4:6]
                    assert (
                        data[offset : offset + length]
                        == renamed[offset : offset + length]
                    )
            original.write_bytes(renamed)
            self.entry = new.decode('utf-8')
            self.inputs['utf8-original'] = identity(original)
        return self.entry

    def assert_uniform_store_policy(self, capture, raw, default):
        case = self.args.case
        enabled_command = [
            self.args.analyze,
            capture,
            '--fail-on-findings',
            '--suppress-uniform-store-collisions',
        ]
        enabled = json.loads(self.run('analyze-uniform-store', enabled_command, 1))
        width = uniform_store_width(case)
        store_site = 2 if width < 4 else 0
        peer_site = 4 if width < 4 else (2 if width > 4 else 1)
        for policy, result in ((False, default), (True, enabled)):
            assert result['suppress_uniform_store_collisions'] is policy
            (entry,) = result['entries']
            proofs = [
                proof
                for proof in entry.get('uniform_store_proofs', [])
                if proof['site'] == store_site
            ]
            proven = not case.endswith('_varying')
            assert len(proofs) == int(proven)
            if proven:
                assert proofs[0]['source'] == 'block_local_broadcast'
                assert (
                    proofs[0]['original_offset']
                    == raw['sites'][store_site]['original_offset']
                )
            (execution,) = result['executions']
            suppressed = int(policy and proven)
            for row in (result, execution):
                for count in ('collision_groups', 'collision_lane_pairs'):
                    assert (
                        row['raw_' + count],
                        row['suppressed_' + count],
                        row[count],
                    ) == (1, suppressed, 1 - suppressed)
                assert row['cross_wave_pairs'] == 1
            assert execution['valid_observations'] == (
                7 if width < 4 else peer_site + 1
            )
            assert execution['cross_wave_lane_pairs'] == 2
            assert len(execution['collision_examples']) == 1 - suppressed
            (pair,) = execution['cross_wave_examples']
            assert pair['ordering'] == 'unordered'
            writer, peer = sorted(
                (pair['first'], pair['second']), key=lambda endpoint: endpoint['wave']
            )
            writer_mask, peer_mask = uniform_store_masks(self.args.wave_size)
            for endpoint, wave, site, mask, offset, size, access in (
                (writer, 0, store_site, writer_mask, 0, width, 'write'),
                (
                    peer,
                    1,
                    peer_site,
                    peer_mask,
                    max(0, width - 4),
                    4,
                    'write' if case == 'uniform_store_write' else 'read',
                ),
            ):
                assert (
                    endpoint['workgroup_x'],
                    endpoint['wave'],
                    endpoint['site'],
                ) == (0, wave, site)
                assert (
                    endpoint['mask'],
                    endpoint['offset'],
                    endpoint['width'],
                    endpoint['access'],
                ) == (mask, offset, size, access)
        hidden = json.loads(
            self.run(
                'analyze-uniform-store-no-examples',
                [*enabled_command, '--examples', 0],
                1,
            )
        )
        clear_examples(enabled)
        assert enabled == hidden

    def assert_unproven_store_collision(self, capture, default):
        enabled = json.loads(
            self.run(
                'analyze-unproven-store',
                [
                    self.args.analyze,
                    capture,
                    '--fail-on-findings',
                    '--suppress-uniform-store-collisions',
                ],
                1,
            )
        )
        assert default['suppress_uniform_store_collisions'] is False
        assert enabled == default | {'suppress_uniform_store_collisions': True}
        (entry,) = default['entries']
        assert not entry.get('uniform_store_proofs')
        (execution,) = default['executions']
        for row in (default, execution):
            for count in ('collision_groups', 'collision_lane_pairs'):
                assert (
                    row['raw_' + count],
                    row['suppressed_' + count],
                    row[count],
                ) == (1, 0, 1)
        (collision,) = execution['collision_examples']
        assert collision['lane_pairs'] == 1
        if self.args.case == 'wide_dual_b32_normal_collision':
            first, second = sorted(
                (collision['first'], collision['second']),
                key=lambda endpoint: endpoint['mask'],
            )
            assert (first['offset'], first['range_id'], first['mask']) == (28, 1, 1)
            assert (second['offset'], second['range_id'], second['mask']) == (28, 0, 2)
            assert first['site'] == second['site'] == 0
        else:
            (peer,) = execution['cross_wave_examples']
            assert collision['first'] in (peer['first'], peer['second'])
            assert execution['cross_wave_lane_pairs'] == peer['lane_pairs'] == 2

    def execute(self):
        assert build_root(self.args.analyze) == build_root(self.args.prepare)
        self.inputs[str(self.args.analyze)] = identity(self.args.analyze)
        super().execute()
        capture = self.directory / 'capture.bin'
        if not capture.exists():
            # The base driver already asserted the precise pre-submit failure
            # and absence of a successfully published capture.
            return
        assert not (self.directory / 'artifact').exists()
        assert not (self.directory / 'original.hsaco').exists()
        case = self.args.case
        if case in PUBLICATION_CASES:
            sampled_out = case == 'publication_sampled_out'
            upper_exec = case == 'publication_upper_exec'
            unresolved = case == 'publication_earlier_ds_wait' or upper_exec
            wrong_token = case == 'publication_wrong_token'
            conflict = case == 'publication_no_release' or wrong_token
            order = {
                'publication_no_release': 'acquire',
                'publication_earlier_ds_wait': 'unknown',
            }.get(case, 'acq_rel')
            command = [self.args.analyze, capture, '--fail-on-findings']
            first = self.run('analyze', command, expected=int(conflict))
            assert first == self.run('analyze-replay', command, expected=int(conflict))
            (execution,) = json.loads(first)['executions']
            assert (
                execution['publication_isolated']
                and execution['publication_addend_proven']
                and execution['publication_outcomes_usable']
            )
            assert execution['publication_modifiers_closed'] == (not upper_exec)
            assert execution['cross_wave_pairs'] == int(conflict)
            assert execution['ordered_pairs'] == int(case == 'publication')
            assert execution['ordering_unresolved_pairs'] == int(unresolved)
            assert execution['ordering_uncertain'] is unresolved
            assert execution['coverage_complete'] == (not (unresolved or sampled_out))
            assert len(execution['possible_token_stores']) == 4
            if upper_exec:
                assert execution['publication_outcomes'] == []
                assert execution['integrity_events'] == 2
                assert {
                    issue['wave']
                    for issue in execution['issues']
                    if issue['reason'] == 'invalid_publication_outcome'
                } == {0, 1}
                return
            if sampled_out:
                assert execution['workgroup_selection'] == {
                    'stride': 2,
                    'offset': 0,
                    'selected_x': [],
                    'observed_x': [],
                }
            (observed,) = json.loads((self.directory / 'inspect.stdout').read_text())[
                'executions'
            ]
            expected_by_wave = {
                row['wave']: tuple(row['publication'][2:6]) for row in observed['rows']
            }
            outcomes = execution['publication_outcomes']
            assert len(outcomes) == len(expected_by_wave)
            assert {
                event['wave']: (
                    event['address'],
                    event['old'],
                    event['new'],
                    event['preceding_sequence'],
                )
                for event in outcomes
            } == expected_by_wave
            assert sorted((e['old'], e['new']) for e in outcomes) == [(0, 1), (1, 2)]
            assert outcomes[1]['address'] == outcomes[0]['address'] + (
                4 if wrong_token else 0
            )
            assert all(e['order'] == order for e in outcomes)
            assert {e['wave'] for e in outcomes} == {0, 1}
            return
        quota = self.args.address_groups_per_site or 4
        second_lane = REPEATED_RECORDING_SECOND_LANES.get(case)
        repeated_recording = second_lane is not None
        second_write_retained = repeated_recording and 0 < second_lane < quota
        recording_drops = repeated_recording and not second_write_retained
        group_count = recording_group_count(case, self.args.wave_size)
        recording_exhaustion = quota < group_count and case in (
            'recording_fourth_address',
            'recording_fifth_address',
            'recording_full_wave',
            'recording_groups_disjoint',
        )
        recording_loss = recording_exhaustion or recording_drops
        pairs = (
            self.args.workgroups
            if case == 'grouped_race'
            else (
                1
                if (
                    case in ('recording_fifth_address', 'recording_full_wave')
                    and not recording_exhaustion
                )
                or (case == 'recording_fourth_address' and quota >= 4)
                or second_write_retained
                or case
                in (
                    'race',
                    'high_lane',
                    'wide_b8_overlap',
                    'wide_b96_overlap',
                    'flat_load_helper',
                    'flat_store_helper',
                    'flat_load_overlap',
                    'flat_load_likely',
                    'flat_load_provenstrict',
                    'flat_load_offset',
                    'flat_store_overlap',
                    'flat_store_tail',
                    'flat_load_scalar',
                    'flat_store_scalar',
                    'flat_load_backward',
                    'flat_store_backward',
                    'mixed_overlap',
                    'mixed_b16',
                    'barrier_missing_second',
                )
                else (2 if case == 'repeat_race' else 0)
            )
        )
        collisions = (
            (self.args.threads // self.args.wave_size)
            if case == 'wide_collision'
            else (1 if case == 'collision' else 0)
        )
        transfer_case = case.startswith(
            ('direct_lds_', 'async_to_lds_', 'async_from_lds_')
        )
        if transfer_case:
            transfer_count = {'gfx942': 1, 'gfx950': 2, 'gfx1250': 4}[self.args.target]
            scenario = case.rsplit('_', 1)[1]
            pairs = transfer_count * {'racy': self.args.wave_size, 'overlap': 1}.get(
                scenario, 0
            )
        pipeline = case.startswith('tensor_pipeline_')
        tensor = case.startswith('tensor_')
        tensor_two_writers = case == 'tensor_load_b32_two_writers'
        if tensor:
            pairs = int(case.endswith(('_overlap', '_no_a', '_no_b')))
        if case.startswith('uniform_'):
            pairs = collisions = 1
        if case.startswith('atomic_') and case.endswith(('_read', '_write')):
            pairs = 1
        transpose = case.startswith('transpose_')
        transpose_overlap = transpose and case.endswith('_overlap')
        rejected = int(
            transpose and self.args.target == 'gfx950' and case.endswith('_partial')
        )
        if case == 'async_to_lds_bounds':
            rejected = 1
            pairs = 3
        transpose_loss = 0
        if transpose and case.endswith(('_full', '_empty', '_partial')):
            transpose_loss = (
                1 if self.args.target == 'gfx950' and not case.endswith('_full') else 2
            )
        if transpose_overlap:
            pairs = 1
        if case == 'wide_d16_overlap':
            pairs = 8
        if case in FLAT_WIDTH_CASES:
            pairs = flat_width_pairs(case)
        dual = case.startswith('wide_dual_')
        if dual:
            pairs = 2 if case.endswith('_overlap') else 0
        flat_collision = case in ('flat_store_overlap', 'flat_store_helper')
        if flat_collision or case == 'wide_dual_b32_normal_collision':
            collisions = 1
        if case.startswith('loop_'):
            pairs = 2 * {
                'loop_no_b0': 3,
                'loop_no_b1': 2,
                'loop_no_b0_full_journal': 4,
                'loop_no_b0_sync_loss': 4,
            }.get(case, 0)
        raw = json.loads((self.directory / 'inspect.stdout').read_text())
        if tensor_two_writers:
            (execution,) = raw['executions']
            writer, peer = execution['rows']
            pairs = len(
                {r['offset'] for r in writer['records']}
                & {r['offset'] for r in peer['records']}
            )
        if case == 'flat_load_alternate':
            low = raw['executions'][0]['rows'][1]['records'][0]['offset']
            rejected = int(low + 4 > 1024 or low % 4 != 0)
            pairs = int(not rejected and low == 1020)
        if case in CELL_CASES:
            pairs = expected_pairs(case)
        status = 1 if pairs or collisions or tensor_two_writers else 0
        # The dynamic loader's own trace records the analyzer's actual modules
        # without linking a runtime or adding a live-registry input to the tool.
        environment = self.environment | {'LD_DEBUG': 'files'}
        analysis_command = [self.args.analyze, capture, '--fail-on-findings']
        if case in FLAT_WIDTH_CASES and pairs:
            analysis_command += ['--examples', pairs]
        if case.startswith('grouped_'):
            analysis_command += ['--examples', 64]
        first = self.run('analyze', analysis_command, status, environment)
        replay = self.run('analyze-replay', analysis_command, status)
        assert first == replay, 'semantic replay changed'
        dependencies = (self.directory / 'analyze.stderr').read_text()
        for forbidden in (
            'librocjitsu.so',
            'libhsa-runtime',
            'libhsa_consan',
            'libhsa_dbt',
            'libamdhip',
        ):
            assert forbidden not in dependencies, f'analyzer loaded {forbidden}'
        result = json.loads(first)
        assert result['target'] == int(self.args.target[3:])
        assert result['wave_size'] == self.args.wave_size
        if case in CELL_CASES:
            check_cell_analysis(case, result, raw)
            return
        assert result['entry'] == self.entry, (result['entry'], self.entry)
        if transpose:
            assert 'transpose_' in result['scope']
        assert result['cross_wave_pairs'] == pairs
        assert result['ordered_pairs'] == sum(
            execution['ordered_pairs'] for execution in result['executions']
        )
        if case == 'loop_three':
            assert result['ordered_pairs'] == 9 * len(result['executions']), (
                'loop_three total ordered pairs',
                result['ordered_pairs'],
            )
        assert result['collision_groups'] == collisions
        if case in SITE_SELECTION:
            selection = result['entries'][0]['site_selection']
            stride, residue = SITE_SELECTION[case]
            assert (selection['stride'], selection['offset']) == (stride, residue)
            offsets = sorted(
                selection['selected_offsets'] + selection['excluded_offsets']
            )
            eligible = 2 if case == 'barrier_site_none' else 3
            assert len(set(offsets)) == selection['eligible_sites'] == eligible
            assert selection['selected_offsets'] == offsets[residue::stride]
            assert selection['selected_offsets'] == [
                s['original_offset'] for s in raw['sites']
            ]
        assert result['coverage_complete'] == (
            (case not in SITE_SELECTION or case == 'site_dense')
            and case not in WORKGROUP_SELECTION
            and (not tensor or case == 'tensor_store_b32_masked')
            and not recording_loss
            and not transpose_loss
            and not rejected
            and case
            not in (
                'flat_load_strict',
                'flat_load_helperstrict',
                'flat_store_helperstrict',
                'flat_load_unknown',
                'flat_load_unknownstrict',
                'exhausted',
                'loop_access_loss',
                'loop_sync_loss',
                'loop_late',
                'loop_no_b0_full_journal',
                'loop_no_b0_sync_loss',
            )
        )
        assert result['verdict'] == ('findings' if status else 'no_observed_findings')
        assert result['execution_conditions'] == raw['execution_conditions'] == 15
        assert len(raw['executions']) == len(result['executions'])
        for observed, analyzed in zip(raw['executions'], result['executions']):
            assert analyzed['serial'] == observed['serial']
            assert analyzed['valid_observations'] + rejected == sum(
                len(raw['sites'][record['site']].get('range_offsets', [0]))
                for row in observed['rows']
                for record in row['records']
            )
            assert analyzed['rejected_records'] == rejected
            if rejected:
                reason, site = {
                    'flat_load_alternate': (
                        'invalid_or_out_of_bounds_effective_range',
                        1,
                    ),
                    'async_to_lds_bounds': (
                        'invalid_or_out_of_bounds_effective_range',
                        3,
                    ),
                }.get(case, ('partial_exec_lds_transpose', 1))
                assert any(
                    issue['reason'] == reason and issue['site'] == site
                    for issue in analyzed['issues']
                )
            assert analyzed['lost_occurrences'] == (
                {
                    'exhausted': 1,
                    'loop_access_loss': 4,
                    'loop_sync_loss': 32,
                    'loop_no_b0_full_journal': 24,
                    'loop_no_b0_sync_loss': 32,
                }.get(
                    case,
                    transpose_loss + int(recording_loss or case == 'tensor_load_multi'),
                )
            )
            assert analyzed['ordering_uncertain'] == (
                bool(transpose_loss)
                or case in ('tensor_load_multi', 'tensor_load_b32_extent')
                or recording_loss
                or bool(rejected)
                or case
                in (
                    'exhausted',
                    'loop_access_loss',
                    'loop_sync_loss',
                    'loop_late',
                    'loop_no_b0_full_journal',
                    'loop_no_b0_sync_loss',
                )
            )
            # Each repeat-race or loop fixture replays two identical launches.
            per_launch_pairs = (
                pairs // 2
                if case == 'repeat_race' or case.startswith('loop_')
                else pairs
            )
            assert analyzed['cross_wave_pairs'] == per_launch_pairs
            assert analyzed['collision_groups'] == collisions
            if pipeline:
                assert analyzed['tensor_element_sampling'] and not analyzed['issues']
                assert (
                    analyzed['required_barrier_waves']
                    == analyzed['completed_barrier_waves']
                    == 3
                )
                assert analyzed['ordered_pairs'] == 2 - pairs
                assert (
                    analyzed['ordering_unresolved_pairs']
                    == analyzed['synchronization_loss']
                    == 0
                )
                for offset, missing in (
                    (32, case.endswith('_no_a')),
                    (64, case.endswith('_no_b')),
                ):
                    examples = analyzed[
                        'cross_wave_examples' if missing else 'ordered_examples'
                    ]
                    (edge,) = [
                        item for item in examples if item['first']['offset'] == offset
                    ]
                    assert edge['ordering'] == ('unordered' if missing else 'ordered')
                    first, second = edge['first'], edge['second']
                    assert first['offset'] == second['offset'] == offset
                    assert first['width'] == second['width'] == 4
                    assert (first['access'], second['access']) == ('write', 'read')
                    assert (first['wave'], second['wave']) == (
                        (0, 1) if offset == 32 else (1, 2)
                    )
                    dma = first if offset == 32 else second
                    assert dma['origin'] == (
                        'tensor_to_lds' if offset == 32 else 'tensor_from_lds'
                    )
                    assert dma['mask_role'] == 'tensor_samples'
            elif tensor:
                if case == 'tensor_load_b32_extent':
                    assert not analyzed.get('tensor_element_sampling')
                    assert [i['reason'] for i in analyzed['issues']] == [
                        'tensor_lds_extent_out_of_bounds'
                    ]
                elif case == 'tensor_store_b32_masked':
                    assert not analyzed.get('tensor_element_sampling')
                else:
                    assert analyzed['tensor_element_sampling']
                    if case in TENSOR_TILES:
                        assert not analyzed['issues']
                assert (
                    analyzed['ordered_pairs']
                    == analyzed['ordering_unresolved_pairs']
                    == 0
                )
                assert (
                    analyzed['collision_groups']
                    == analyzed['collision_lane_pairs']
                    == 0
                )
                if tensor_two_writers:
                    assert analyzed['cross_wave_lane_pairs'] == pairs > 0
                    assert analyzed['cross_wave_examples']
                    for finding in analyzed['cross_wave_examples']:
                        assert finding['ordering'] == 'unordered'
                        assert finding['lane_pairs'] == 1
                        left, right = finding['first'], finding['second']
                        assert left['offset'] == right['offset']
                        assert {left['wave'], right['wave']} == {0, 1}
                        for participant in (left, right):
                            assert participant['origin'] == 'tensor_to_lds'
                            assert participant['mask_role'] == 'tensor_samples'
                            assert participant['access'] == 'write'
                            assert participant['width'] == 4
                elif pairs:
                    (finding,) = analyzed['cross_wave_examples']
                    dma, peer = sorted(
                        (finding['first'], finding['second']), key=lambda p: p['wave']
                    )
                    store = case.startswith('tensor_store_')
                    base = 136 if store else 128
                    assert dma['origin'] == (
                        'tensor_from_lds' if store else 'tensor_to_lds'
                    )
                    assert dma['mask_role'] == 'tensor_samples'
                    assert (dma['offset'], dma['access'], dma['mask']) == (
                        base,
                        'read' if store else 'write',
                        0xFFFFFFFF,
                    )
                    width = int(case.split('_')[2][1:]) // 8
                    assert (
                        dma['width'],
                        peer['width'],
                        peer['offset'],
                        peer['access'],
                        peer['mask'],
                    ) == (
                        width,
                        1,
                        base + width - 1,
                        'write' if store else 'read',
                        1 << 29,
                    )
                    assert finding['lane_pairs'] == 1
            if transfer_case:
                ordered = case.endswith('_correct')
                assert analyzed['ordered_pairs'] == (
                    self.args.wave_size * transfer_count if ordered else 0
                )
                assert analyzed['ordering_unresolved_pairs'] == 0
                assert (
                    analyzed['required_barrier_waves']
                    == analyzed['completed_barrier_waves']
                    == (2 if ordered else 0)
                )
                from_lds = case.startswith('async_from_lds_')
                if from_lds:
                    expected = ('async_from_lds', 'read', 'write')
                elif case.startswith('async_to_lds_'):
                    expected = ('async_to_lds', 'write', 'read')
                else:
                    expected = ('direct_to_lds', 'write', 'read')
                observed_endpoints = set()
                for finding in (
                    analyzed['ordered_examples'] + analyzed['cross_wave_examples']
                ):
                    transfer, peer = finding['first'], finding['second']
                    if transfer['wave'] != int(from_lds):
                        transfer, peer = peer, transfer
                    assert (
                        transfer['origin'],
                        transfer['access'],
                        peer['access'],
                    ) == expected
                    observed_endpoints.add(
                        (
                            transfer['offset'],
                            transfer['width'],
                            peer['offset'],
                            peer['width'],
                        )
                    )
                    assert (
                        transfer['original_offset']
                        == raw['sites'][transfer['site']]['original_offset']
                    )
                if case.endswith('_overlap'):
                    endpoints = {(148, 4, 148, 4)}
                    if transfer_count == 2:
                        endpoints.add((848, 16, 860, 4))
                    if case.startswith(('async_to_lds_', 'async_from_lds_')):
                        endpoints = {
                            (116, 1, 116, 1),
                            (244, 4, 247, 1),
                            (488, 8, 495, 1),
                            (976, 16, 991, 1),
                        }
                    assert observed_endpoints == endpoints
            if case.startswith('recording_'):
                assert result['entries'][0]['address_groups_per_site'] == quota
                complete = not recording_loss
                expected_records = (
                    (3 if complete else 2)
                    if repeated_recording
                    else min(group_count, quota) + 1
                )
                assert analyzed['valid_observations'] == expected_records
                assert analyzed['address_group_exhaustion'] == int(recording_exhaustion)
                assert analyzed['dropped_representatives'] == int(recording_drops)
                assert analyzed['synchronization_loss'] == 0
                assert analyzed['integrity_events'] == 0
                assert analyzed['coverage_complete'] is complete
                assert (
                    analyzed['ordered_pairs']
                    == analyzed['ordering_unresolved_pairs']
                    == 0
                )
                assert len(analyzed['cross_wave_examples']) == pairs
                if pairs:
                    (finding,) = analyzed['cross_wave_examples']
                    assert finding['ordering'] == 'unordered'
                    assert finding['first']['access'] == 'write'
                    assert finding['second']['access'] == 'read'
                    peer = recording_peer_offset(case, self.args.wave_size)
                    assert (
                        finding['first']['offset']
                        == finding['second']['offset']
                        == peer
                    )
                    writer_lane = second_lane if repeated_recording else peer // 4
                    assert finding['first']['mask'] == 1 << writer_lane
                    assert finding['second']['mask'] == 1
                    assert (
                        finding['first']['phase']
                        == finding['second']['phase']
                        == int(repeated_recording)
                    )
            if case in FLAT_WIDTH_CASES:
                assert (
                    result['scope']
                    == 'native_and_group_flat_lds_single_range_no_sync_bounded_1d'
                )
                assert_flat_width_findings(
                    raw['sites'], analyzed, case, self.args.wave_size
                )
            elif case.startswith('flat_'):
                ordered = case.endswith('ordered')
                suffix = 'epoch_workgroup_barriers' if ordered else 'no_sync_bounded_1d'
                excludes = {
                    'flat_load_helperstrict': 'strict_excludes_likely',
                    'flat_store_helperstrict': 'strict_excludes_likely',
                    'flat_load_strict': 'strict_excludes_likely',
                    'flat_load_unknown': 'unresolved',
                    'flat_load_unknownstrict': 'unresolved',
                    'flat_load_nongroup': 'non_group',
                    'flat_load_nongroupstrict': 'non_group',
                }
                assert result['flat_policy'] == (
                    'strict' if case.endswith('strict') else 'likely'
                )
                method = (
                    'lds_store_at' if case.startswith('flat_store_') else 'lds_load_at'
                )
                if case in excludes:
                    (omission,) = result['flat_exclusions']
                    assert (omission['site'], omission['reason']) == (1, excludes[case])
                    if case.endswith('helperstrict'):
                        assert omission['confidence'] == 'conservative'
                        assert (
                            f'hip_moi::context::{method}<unsigned>'
                            in omission['assumption']
                        )
                    elif case == 'flat_load_strict':
                        assert omission['confidence'] == 'conservative'
                        assert (
                            omission['assumption']
                            == "the selected pointer high word belongs to this workgroup's shared aperture"
                        )
                    assert (
                        omission['original_offset'] > raw['sites'][0]['original_offset']
                    ) == (not case.startswith('flat_store_'))
                    assert omission['original_size'] == (
                        12 if self.args.target in ('gfx1201', 'gfx1250') else 8
                    )
                else:
                    assert (
                        result['scope']
                        == 'native_and_group_flat_lds_single_range_' + suffix
                    )
                    (site,) = result['flat_sites']
                    if '_helper' in case:
                        assert site['confidence'] == 'conservative'
                        assert (
                            f'hip_moi::context::{method}<unsigned>'
                            in site['assumption']
                        )
                    elif case in ('flat_load_likely', 'flat_load_alternate'):
                        assert site['confidence'] == 'conservative'
                        assert (
                            site['assumption']
                            == "the selected pointer high word belongs to this workgroup's shared aperture"
                        )
                    else:
                        assert site['confidence'] == 'exact'
                assert analyzed['ordered_pairs'] == int(ordered)
                assert analyzed['ordering_unresolved_pairs'] == 0
                assert (
                    analyzed['required_barrier_waves']
                    == analyzed['completed_barrier_waves']
                    == (2 if ordered else 0)
                )
                if pairs or ordered:
                    (finding,) = analyzed[
                        'ordered_examples' if ordered else 'cross_wave_examples'
                    ]
                    assert finding['ordering'] == (
                        'ordered' if ordered else 'unordered'
                    )
                    assert finding['lane_pairs'] == (2 if flat_collision else 1)
                    first, second = sorted(
                        (finding['first'], finding['second']),
                        key=lambda endpoint: endpoint['wave'],
                    )
                    flat = first if case.startswith('flat_store_') else second
                    assert (
                        first['site'],
                        first['access'],
                        second['site'],
                        second['access'],
                    ) == (0, 'write', 1, 'read')
                    assert flat['origin'] == 'group_flat'
                    if '_helper' in case:
                        assert flat['confidence'] == 'conservative'
                        method = (
                            'lds_store_at'
                            if case.startswith('flat_store_')
                            else 'lds_load_at'
                        )
                        assert (
                            f'hip_moi::context::{method}<unsigned>'
                            in flat['assumption']
                        )
                    elif case in ('flat_load_likely', 'flat_load_alternate'):
                        assert flat['confidence'] == 'conservative'
                        assert (
                            flat['assumption']
                            == "the selected pointer high word belongs to this workgroup's shared aperture"
                        )
                    else:
                        assert (
                            flat['confidence'] == 'exact' and 'assumption' not in flat
                        )
                    for endpoint in (first, second):
                        tail = endpoint['wave'] == 1 and case.endswith('_tail')
                        assert (endpoint['offset'], endpoint['width']) == (
                            (1016, 8) if tail else (1020, 4)
                        )
                        high = 1 << (self.args.wave_size - 1)
                        assert endpoint['mask'] == (
                            high | (high >> 1)
                            if flat_collision and endpoint['wave'] == 0
                            else high
                        )
                        assert (
                            endpoint['original_offset']
                            == raw['sites'][endpoint['site']]['original_offset']
                        )
            if case.startswith('atomic_'):
                assert (
                    analyzed['ordered_pairs']
                    == analyzed['ordering_unresolved_pairs']
                    == 0
                )
                assert (
                    analyzed['completed_barrier_waves']
                    == analyzed['required_barrier_waves']
                    == 0
                )
                if pairs:
                    (finding,) = analyzed['cross_wave_examples']
                    assert (
                        finding['ordering'] == 'unordered'
                        and finding['lane_pairs'] == 1
                    )
                    endpoints = sorted(
                        (finding['first'], finding['second']), key=lambda e: e['wave']
                    )
                    _, form, peer = case.split('_')
                    width = 8 if form in ('u64', 'f64') else 4
                    for wave, (endpoint, role) in enumerate(
                        zip(endpoints, ('atomic', peer))
                    ):
                        assert endpoint['site'] == endpoint['wave'] == wave
                        assert endpoint['access'] == role
                        assert endpoint['mask'] == 1 << (self.args.wave_size - 1)
                        assert (
                            endpoint['offset'] == 1024 - 2 * width + (width - 4) * wave
                        )
                        assert endpoint['width'] == (4 if wave else width)
            if case == 'wide_d16_overlap':
                endpoints = set()
                for finding in analyzed['cross_wave_examples']:
                    a, b = sorted(
                        (finding['first'], finding['second']),
                        key=lambda endpoint: endpoint['wave'],
                    )
                    assert finding['ordering'] == 'unordered'
                    assert (a['wave'], b['wave'], b['site'], b['offset']) == (
                        0,
                        1,
                        8,
                        0,
                    )
                    assert a['mask'] == b['mask'] == 1
                    endpoints.add(a['site'])
                assert endpoints == set(range(8))
            if transpose_overlap:
                width = raw['sites'][0]['width']
                (finding,) = analyzed['cross_wave_examples']
                a, b = sorted(
                    (finding['first'], finding['second']),
                    key=lambda endpoint: endpoint['wave'],
                )
                assert finding['ordering'] == 'unordered'
                assert (a['wave'], a['site'], a['access'], a['offset'], a['width']) == (
                    0,
                    0,
                    'read',
                    2112,
                    width,
                )
                assert (
                    b['wave'],
                    b['site'],
                    b['access'],
                    b['offset'],
                    b['width'],
                    b['mask'],
                ) == (1, 1, 'write', 2112 + width - 4, 4, 1)
                assert (
                    a['mask_role'] == 'transpose_source_lanes'
                    and a['anchor_exec'] == (1 << self.args.wave_size) - 1
                )
                assert a['mask'] == sum(
                    1 << lane for lane in range(2, self.args.wave_size, 4)
                )
                assert (
                    analyzed['cross_wave_lane_pairs']
                    == finding['lane_pairs']
                    == self.args.wave_size // 4
                )
            if dual and pairs:
                width = 4 if '_b32_' in case else 8
                second_offset = 8 + 5 * width * (64 if '_stride64_' in case else 1)
                examples = analyzed['cross_wave_examples']
                assert len(examples) == 2
                dual_accesses = set()
                for finding in examples:
                    first, second = sorted(
                        (finding['first'], finding['second']),
                        key=lambda item: item['wave'],
                    )
                    assert finding['ordering'] == 'unordered'
                    assert (first['wave'], first['range_id'], first['width']) == (
                        0,
                        1,
                        width,
                    )
                    assert (
                        second['wave'],
                        second['site'],
                        second['range_id'],
                        second['width'],
                    ) == (1, 2, 0, 4)
                    assert first['offset'] == second['offset'] == second_offset
                    assert first['mask'] == second['mask'] == 1
                    dual_accesses.add((first['site'], first['access']))
                assert dual_accesses == {(0, 'write'), (1, 'read')}
            if case in ('race', 'repeat_race', 'high_lane'):
                finding = analyzed['cross_wave_examples'][0]
                assert finding['ordering'] == 'unordered'
                mask = (1 << (self.args.wave_size - 1)) if case == 'high_lane' else 1
                assert (
                    finding['first']['wave'] == 0 and finding['first']['mask'] == mask
                )
                assert finding['first']['access'] == 'write'
                assert (
                    finding['second']['wave'] == 1 and finding['second']['mask'] == mask
                )
                assert finding['second']['access'] == 'read'
                assert finding['first']['offset'] == finding['second']['offset'] == 0
                for participant in (finding['first'], finding['second']):
                    site = raw['sites'][participant['site']]
                    assert participant['original_offset'] == site['original_offset']
            if case.startswith('grouped_'):
                groups = self.args.workgroups
                waves = (
                    self.args.threads + self.args.wave_size - 1
                ) // self.args.wave_size
                assert (
                    analyzed['workgroup_count'] == groups
                    and analyzed['waves_per_workgroup'] == waves
                )
                if case == 'grouped_race':
                    examples = analyzed['cross_wave_examples']
                    assert {
                        finding['first']['workgroup_x'] for finding in examples
                    } == set(range(groups))
                    for finding in examples:
                        assert (
                            finding['first']['workgroup_x']
                            == finding['second']['workgroup_x']
                        )
                        assert (
                            finding['first']['wave'] == 0
                            and finding['second']['wave'] == 1
                        )
                        assert finding['ordering'] == 'unordered'
                selected = sorted(
                    {row['workgroup_x'] for row in observed['rows'] if row['records']}
                )
                if case in WORKGROUP_SELECTION:
                    stride, offset = WORKGROUP_SELECTION[case]
                    assert analyzed['workgroup_selection'] == {
                        'stride': stride,
                        'offset': offset,
                        'selected_x': selected,
                        'observed_x': selected,
                    }
                    assert (
                        analyzed['integrity_events']
                        == analyzed['synchronization_loss']
                        == 0
                    )
                    groups = len(selected)
                if case in (
                    'grouped_barrier',
                    'grouped_empty',
                    'grouped_repeat',
                    *WORKGROUP_SELECTION,
                ):
                    assert analyzed['ordered_pairs'] == groups * (waves - 1)
                    assert (
                        analyzed['required_barrier_waves']
                        == analyzed['completed_barrier_waves']
                        == groups * waves
                    )
                    examples = analyzed['ordered_examples']
                    assert {
                        finding['first']['workgroup_x'] for finding in examples
                    } == set(selected)
                    for finding in examples:
                        assert (
                            finding['first']['workgroup_x']
                            == finding['second']['workgroup_x']
                        )
                        assert (
                            finding['first']['wave'] == 0
                            and finding['second']['wave'] > 0
                        )
                        assert finding['ordering'] == 'ordered'
                else:
                    assert analyzed['ordered_pairs'] == 0
                    assert analyzed['required_barrier_waves'] == 0
                    assert analyzed['completed_barrier_waves'] == 0
                    assert (
                        result['scope'] == 'native_lds_single_range_no_sync_bounded_1d'
                    )
            if case.startswith('loop_'):
                assert analyzed['integrity_events'] == 0
                if case == 'loop_three':
                    assert analyzed['ordered_pairs'] == 9, (
                        'loop_three dispatch ordered pairs',
                        analyzed['serial'],
                        analyzed['ordered_pairs'],
                    )
                if case.startswith('loop_no_b0_'):
                    # The same first four endpoints remain confirmed on either
                    # side of the journal limit, despite later access/sync loss.
                    examples = analyzed['cross_wave_examples']
                    assert len(examples) == 4
                    assert {finding['first']['phase'] for finding in examples} == set(
                        range(4)
                    )
                    for finding in examples:
                        assert finding['ordering'] == 'unordered'
                        assert finding['first']['phase'] == finding['second']['phase']
                        assert (
                            finding['first']['sequence']
                            == finding['second']['sequence']
                            == finding['first']['phase'] + 1
                        )
                assert analyzed['ordering_unresolved_pairs'] == (
                    1 if case == 'loop_late' else 0
                )
                assert analyzed['synchronization_loss'] == {
                    'loop_sync_loss': 48,
                    'loop_no_b0_sync_loss': 8,
                    'loop_late': 8,
                }.get(case, 0)
            if case == 'mixed_barrier':
                assert analyzed['ordered_pairs'] == 1
                assert (
                    analyzed['required_barrier_waves']
                    == analyzed['completed_barrier_waves']
                    == len(observed['rows'])
                )
                finding = analyzed['ordered_examples'][0]
                assert finding['ordering'] == 'ordered'
                assert (finding['first']['offset'], finding['first']['width']) == (0, 8)
                assert (finding['second']['offset'], finding['second']['width']) == (
                    4,
                    4,
                )
            if case == 'barrier_site_none':
                assert (
                    analyzed['ordered_pairs']
                    == analyzed['ordering_unresolved_pairs']
                    == 0
                )
                assert (
                    analyzed['valid_observations'] == analyzed['integrity_events'] == 0
                )
                assert analyzed['required_barrier_waves'] == 2
                assert analyzed['completed_barrier_waves'] == 2
                assert not analyzed['coverage_complete']
            elif case.startswith('barrier'):
                assert (
                    result['scope']
                    == 'native_lds_single_range_epoch_workgroup_barriers'
                )
                assert analyzed['ordered_pairs'] == (
                    2 if case == 'barrier_multiple' else 1
                )
                assert analyzed['ordering_unresolved_pairs'] == 0
                assert analyzed['required_barrier_waves'] == len(observed['rows'])
                assert analyzed['completed_barrier_waves'] == len(observed['rows'])
                certificate = analyzed['ordered_examples'][0]
                assert certificate['ordering'] == 'ordered'
                assert certificate['first']['wave'] == 0
                assert certificate['second']['wave'] == 1
                mask = (1 << (self.args.wave_size - 1)) if case == 'barrier_high' else 1
                assert (
                    certificate['first']['mask']
                    == certificate['second']['mask']
                    == mask
                )
                assert (
                    certificate['first']['offset']
                    == certificate['second']['offset']
                    == 0
                )
            if case in ('barrier_multiple', 'barrier_missing_second'):
                assert [
                    (finding['first']['site'], finding['second']['site'])
                    for finding in analyzed['ordered_examples']
                ] == ([(0, 1), (2, 1)] if case == 'barrier_multiple' else [(0, 1)])
                assert [
                    (finding['first']['site'], finding['second']['site'])
                    for finding in analyzed['cross_wave_examples']
                ] == ([(2, 1)] if case == 'barrier_missing_second' else [])
                if case == 'barrier_missing_second':
                    reuse = analyzed['cross_wave_examples'][0]
                    assert reuse['ordering'] == 'unordered'
                    assert reuse['first']['access'] == 'write'
                    assert reuse['first']['wave'] == 0 and reuse['first']['phase'] == 1
                    assert reuse['second']['access'] == 'read'
                    assert (
                        reuse['second']['wave'] == 1 and reuse['second']['phase'] == 1
                    )
            if case == 'collision':
                finding = analyzed['collision_examples'][0]
                assert finding['first']['mask'] == 3 and finding['lane_pairs'] == 1
                assert analyzed['valid_observations'] == 1
        if case.startswith('uniform_'):
            self.assert_uniform_store_policy(capture, raw, result)
        if flat_collision or case == 'wide_dual_b32_normal_collision':
            self.assert_unproven_store_collision(capture, result)
        hidden = json.loads(
            self.run(
                'analyze-no-examples',
                [self.args.analyze, capture, '--examples', 0, '--fail-on-findings'],
                status,
            )
        )
        clear_examples(result)
        assert (
            result == hidden
        ), 'example limit changed full semantic counts or coverage'
        self.run(
            'analysis-reject-unknown-option',
            [self.args.analyze, capture, '--unknown-analysis-option'],
            2,
        )
        if case == 'disjoint':
            for name in ('truncated.bin', 'missing-facts.bin'):
                self.run(
                    f'analyze-reject-{name}',
                    [self.args.analyze, self.directory / name],
                    2,
                )
            command = [str(self.args.analyze), str(capture)]
            with open('/dev/full', 'wb') as sink:
                failed = subprocess.run(
                    command,
                    env=self.environment,
                    stdout=sink,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=60,
                    check=False,
                )
            self.commands.append(
                {
                    'label': 'analysis-output-failure',
                    'argv': command,
                    'stdout': '/dev/full',
                    'exit_status': failed.returncode,
                }
            )
            (self.directory / 'analysis-output-failure.stderr').write_text(
                failed.stderr
            )
            assert (
                failed.returncode == 3
            ), 'output failure was confused with input/finding status'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        'prepare',
        'runner',
        'inspect',
        'plugin',
        'fixtures',
        'source',
        'root',
        'analyze',
    ):
        parser.add_argument(
            f'--{name}', type=lambda value: Path(value).resolve(), required=True
        )
    parser.add_argument('--utf8-entry', action='store_true')
    driver = AnalysisDriver(parse_target_arguments(parser))
    status = 1
    try:
        driver.execute()
        status = 0
    except HardwareUnavailable:
        status = 77
        print(
            f'{driver.args.target}/ROCm unavailable; physical coverage skipped',
            file=sys.stderr,
        )
    except Exception as error:
        status = 1
        print(str(error), file=sys.stderr)
    finally:
        (driver.directory / 'result.json').write_text(
            json.dumps(
                {
                    'status': status,
                    'case': driver.args.case,
                    'commands': driver.commands,
                    'identities': driver.inputs,
                },
                indent=2,
            )
            + '\n'
        )
        print(f'evidence: {driver.directory}')
    return status


if __name__ == '__main__':
    sys.exit(main())
