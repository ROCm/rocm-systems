# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Starting-cell controls on existing guest workloads."""

# case: original fixture, cell stride, cell offset
CELL_CASES = {
    'preset_higher': ('recording_fourth_address', 4, 3),
    'preset_high_empty': ('recording_fourth_address', 16, 0),
    'cell_fifth': ('recording_fifth_address', 8, 4),
    'cell_even': ('recording_fourth_address', 2, 0),
    'cell_odd': ('recording_fourth_address', 2, 1),
    'cell_ordered': ('grouped_barrier', 2, 0),
    'cell_overlap': ('wide_b96_overlap', 2, 0),
    'cell_dual': ('wide_dual_b32_normal_overlap', 8, 7),
    'cell_dual_both': ('wide_dual_b32_normal_overlap', 2, 1),
    'cell_loop': ('loop_access_loss', 2, 1),
    'cell_transpose': ('transpose_4_overlap', 32, 16),
    'cell_transpose_empty': ('transpose_4_empty', 128, 16),
    'cell_transpose_loss': ('transpose_4_full', 8, 0),
    'cell_flat_signed': ('flat_load_backward', 8, 7),
    'cell_flat_scalar': ('flat_load_scalar', 8, 7),
}


def expected_pairs(case):
    return {
        'preset_higher': 1,
        'cell_fifth': 1,
        'cell_odd': 1,
        'cell_overlap': 1,
        'cell_dual': 2,
        'cell_dual_both': 2,
        'cell_flat_signed': 1,
        'cell_flat_scalar': 1,
    }.get(case, 0)


def expected_address_group_exhaustion(case, wave_size, quota):
    # The two transpose sites each select one distinct base per even lane.
    return 2 if case == 'cell_transpose_loss' and quota < wave_size // 2 else 0


def check_cell_records(case, execution, wave_size, quota):
    assert execution['address_groups_per_site'] == quota
    # Site, stored base byte, physical source mask. Replay expands dual bases.
    high = 1 << (wave_size - 1)
    selected_transpose = sum(1 << lane for lane in range(2, wave_size, 4))
    expected = {
        'preset_higher': [[(0, 12, 8)], [(1, 12, 1)]],
        'preset_high_empty': [[], []],
        'cell_fifth': [[(0, 16, 16)], [(1, 16, 1)]],
        'cell_even': [[(0, 0, 1), (0, 8, 4), (0, 16, 16)], []],
        'cell_odd': [[(0, 4, 2), (0, 12, 8)], [(1, 12, 1)]],
        'cell_ordered': [[], [], [(0, 0, 1), (1, 0, 1)], [(1, 0, 1)]],
        'cell_overlap': [[(0, 16, 1)], [(1, 24, 1)]],
        'cell_dual': [[(0, 8, 1), (1, 8, 1)], [(2, 28, 1)]],
        'cell_dual_both': [[(0, 8, 1), (1, 8, 1)], [(2, 28, 1)]],
        'cell_loop': [[(2, 4, 1)], []],
        'cell_transpose': [[(0, 2112, selected_transpose)], []],
        'cell_transpose_empty': [[(0, 2112, 16), (1, 2112, 16)]],
        'cell_transpose_loss': [
            [
                (site, 2048 + 16 * lane, 1 << lane)
                for site in (0, 1)
                for lane in range(0, min(wave_size, 2 * quota), 2)
            ]
        ],
        'cell_flat_signed': [[(0, 1020, high)], [(1, 1020, high)]],
        'cell_flat_scalar': [[(0, 1020, high)], [(1, 1020, high)]],
    }[case]
    assert len(execution['rows']) == len(expected)
    for row, want in zip(execution['rows'], expected):
        records = row['records']
        assert [(r['site'], r['offset'], r['mask']) for r in records] == want
        assert row['loss'] == expected_address_group_exhaustion(case, wave_size, quota)
        assert row['status'] == (7 if row['loss'] else 3)
        assert row['sync_loss'] == 0
        assert row['final_sequence'] == len({site for site, _, _ in want})
        barrier = case == 'cell_ordered' and row['workgroup_x'] == 1
        completions = 12 if case == 'cell_loop' else int(barrier)
        assert row['final_phase'] == len(row['completions']) == completions
        if case == 'cell_loop':
            for slot, witness in enumerate(row['completions']):
                assert witness['commit'] == 0x43534243
                assert witness['group'] == slot % 2
                assert witness['occurrence'] == slot // 2 + 1
                assert witness['sequence'] == 0
                assert witness['phase'] == slot + 1
                assert witness['participants'] == 2
            for record in records:
                assert record['sequence'] == 1 and record['phase'] == 12
        elif barrier:
            assert row['completions'][0]['participants'] == 2
        for record in records:
            assert record['commit'] == 0x43534143
            if 'anchor_exec' in record:
                if case == 'cell_transpose_empty':
                    assert record['anchor_exec'] == 0
                    assert record['selected_request_mask'] == (1 << 4)
                else:
                    assert record['anchor_exec'] == (1 << wave_size) - 1
                    assert record['selected_request_mask'] == (
                        selected_transpose
                        if case == 'cell_transpose'
                        else sum(1 << lane for lane in range(0, wave_size, 2))
                    )
        if case == 'cell_transpose_empty':
            assert 'anchor_exec' in records[1]


def check_cell_analysis(case, result, raw):
    _, stride, offset = CELL_CASES[case]
    execution = raw['executions'][0]
    quota = execution['address_groups_per_site']
    assert result['entries'][0]['address_groups_per_site'] == quota
    exhaustion = expected_address_group_exhaustion(case, result['wave_size'], quota)
    assert result['entries'][0]['cell_selection'] == {
        'stride': stride,
        'offset': offset,
    }
    assert not result['coverage_complete']
    (analyzed,) = result['executions']
    if case == 'cell_even':
        # The fixture reserves 128 bytes and the runner requests 4 more.
        assert analyzed['lds_extent_bytes'] == 132
        assert analyzed['addressable_cells_per_workgroup'] == 33
        assert analyzed['selected_addressable_cells_per_workgroup'] == 17
    if case in ('preset_higher', 'preset_high_empty'):
        groups = [0] if case == 'preset_higher' else []
        assert analyzed['workgroup_selection'] == {
            'stride': 1 if groups else 16,
            'offset': 0,
            'selected_x': groups,
            'observed_x': groups,
        }
    cells = range((analyzed['lds_extent_bytes'] + 3) // 4)
    assert analyzed['addressable_cells_per_workgroup'] == len(cells)
    assert analyzed['selected_addressable_cells_per_workgroup'] == len(
        cells[offset::stride]
    )
    records = [r for row in execution['rows'] for r in row['records']]
    if case == 'cell_dual_both':
        assert len(records) == 3 and analyzed['valid_observations'] == 5
    else:
        assert analyzed['valid_observations'] == len(records)
    assert (
        analyzed['lost_occurrences']
        == analyzed['address_group_exhaustion']
        == exhaustion
    )
    assert analyzed['synchronization_loss'] == analyzed['rejected_records'] == 0
    assert analyzed['integrity_events'] == analyzed['ordering_unresolved_pairs'] == 0
    assert analyzed['cross_wave_pairs'] == expected_pairs(case)
    assert analyzed['ordered_pairs'] == int(case == 'cell_ordered')
    assert (
        analyzed['required_barrier_waves']
        == analyzed['completed_barrier_waves']
        == (2 if case in ('cell_ordered', 'cell_loop') else 0)
    )
    assert analyzed['ordering_uncertain'] == bool(exhaustion)
    if case == 'cell_ordered':
        assert analyzed['workgroup_selection']['selected_x'] == [1]
    for finding in analyzed['cross_wave_examples']:
        a, b = sorted((finding['first'], finding['second']), key=lambda p: p['wave'])
        assert a['wave'] == 0 and b['wave'] == 1
        if case in ('cell_dual', 'cell_dual_both'):
            assert (a['range_id'], b['range_id'], a['offset'], b['offset']) == (
                1,
                0,
                28,
                28,
            )
        if case == 'cell_overlap':
            assert (a['offset'], a['width'], b['offset'], b['width']) == (16, 12, 24, 4)
        if case == 'cell_fifth':
            assert a['offset'] == b['offset'] == 16
            assert finding['ordering'] == 'unordered'
