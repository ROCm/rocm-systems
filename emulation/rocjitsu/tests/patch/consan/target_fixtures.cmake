# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set(_target_fixtures)
set(_recording_cases
    recording_distinct_lanes
    recording_repeated_lane_four
    recording_repeated_disjoint
    recording_repeated_same_lane
    recording_fourth_address
    recording_fifth_address
    recording_groups_disjoint
)
set(_uniform_store_cases
    uniform_store_read
    uniform_store_write
    uniform_store_varying
)
foreach(_bits IN ITEMS 8 16)
    foreach(_half IN ITEMS low high)
        list(
            APPEND _uniform_store_cases
            uniform_b${_bits}_${_half}_read
            uniform_b${_bits}_${_half}_varying
        )
    endforeach()
endforeach()
foreach(_bits IN ITEMS 64 96 128)
    list(
        APPEND _uniform_store_cases
        uniform_b${_bits}_read
        uniform_b${_bits}_varying
    )
endforeach()
foreach(
    _gpu
    IN
    ITEMS gfx942 gfx950 gfx1100 gfx1201 gfx1250
)
    foreach(_wave_size IN ITEMS 32 64)
        set(_legacy 0)
        set(_gfx12 0)
        if(_gpu STREQUAL "gfx942" OR _gpu STREQUAL "gfx950")
            if(_wave_size EQUAL 32)
                continue()
            endif()
            set(_legacy 1)
        elseif(_gpu STREQUAL "gfx1250" AND _wave_size EQUAL 64)
            continue()
        endif()
        if(_gpu STREQUAL "gfx1201" OR _gpu STREQUAL "gfx1250")
            set(_gfx12 1)
        endif()
        set(_directory ${_fixture_dir}/targets/${_gpu}/wave${_wave_size})
        file(MAKE_DIRECTORY ${_directory})
        set(_wave_size_options)
        if(NOT _legacy)
            if(_wave_size EQUAL 64)
                set(_wave_size_options -mwavefrontsize64)
            else()
                set(_wave_size_options -mno-wavefrontsize64)
            endif()
        endif()
        math(EXPR _barrier_max_below "${_wave_size} - 1")
        math(EXPR _barrier_max_above "${_wave_size} + 1")
        set(_barrier_cases
            15
            16
            17
            18
            19
            20
            21
            22
            23
            24
            25
            26
            27
            28
            29
            30
            31
            32
            33
            34
            35
            36
            37
            38
            39
            42
            43
            44
            45
            46
            barrier-max${_barrier_max_below}
            barrier-max${_wave_size}
            barrier-max${_barrier_max_above}
            no-barrier-max${_wave_size}
        )
        if(_gpu STREQUAL "gfx1250")
            list(
                APPEND _barrier_cases
                9
                40
                41
                47
                48
                49
                50
            )
        endif()
        set(_target_recording_cases ${_recording_cases})
        if(_gpu STREQUAL "gfx942")
            list(APPEND _target_recording_cases recording_full_wave)
        endif()
        set(_publication_cases
            publication
            publication_no_release
            publication_wrong_token
            publication_vcc_store
        )
        if(_gfx12 OR _legacy)
            list(APPEND _publication_cases publication_earlier_ds_wait)
        endif()
        if(_gfx12)
            list(
                APPEND _publication_cases
                publication_addend_load
                publication_outcome_load
            )
        endif()
        if(_gpu STREQUAL "gfx1201" AND _wave_size EQUAL 64)
            list(APPEND _publication_cases publication_upper_exec)
        endif()
        set(_pipeline_cases)
        set(_tensor_cases)
        set(_transfer_cases)
        if(_legacy)
            set(_transfer_cases
                direct_lds_correct
                direct_lds_racy
                direct_lds_overlap
                direct_lds_adjacent
            )
        elseif(_gpu STREQUAL "gfx1250")
            list(
                APPEND _publication_cases
                publication_wmma_addend
                publication_wmma_addend_spaced
            )
            set(_pipeline_cases
                tensor_pipeline_full
                tensor_pipeline_partial
                tensor_pipeline_zero
                tensor_pipeline_no_a
                tensor_pipeline_no_b
                tensor_pipeline_loop
            )
            set(_tensor_cases
                tensor_load_b8_overlap
                tensor_load_b16_overlap
                tensor_load_b32_overlap
                tensor_load_b32_two_writers
                tensor_load_b64_adjacent
                tensor_load_multi
                tensor_load_b32_rank2
                tensor_store_b32_rank2
                tensor_load_b32_padding
                tensor_load_b32_gather
                tensor_store_b32_scatter
                tensor_load_b32_iterate
                tensor_store_b32_iterate
                tensor_load_b32_iterate_alias
                tensor_load_b32_extent
                tensor_store_b8_readread
                tensor_store_b16_overlap
                tensor_store_b32_mixed
                tensor_store_b32_masked
                tensor_store_b64_adjacent
            )
            set(_transfer_cases
                async_to_lds_correct
                async_to_lds_racy
                async_to_lds_overlap
                async_to_lds_adjacent
                async_to_lds_bounds
                async_from_lds_correct
                async_from_lds_racy
                async_from_lds_overlap
                async_from_lds_adjacent
                async_from_lds_readread
            )
        endif()
        foreach(
            _case
            IN
            ITEMS
                1
                2
                3
                4
                6
                11
                12
                13
                14
                unknown-environment
                distant-entry
                site-stores
                dense-sites
                ${_names}
                ${_barrier_cases}
                ${_transfer_cases}
                ${_publication_cases}
                ${_pipeline_cases}
                ${_tensor_cases}
                ${_target_recording_cases}
                ${_uniform_store_cases}
        )
            set(_case_number ${_case})
            set(_layout_options)
            set(_source fixtures/native_lds.s)
            set(_includes)
            set(_metadata_option)
            set(_fixture_name native-${_case})
            set(_group_options -DCONSAN_GROUP_BYTES=128)
            list(FIND _names ${_case} _named_index)
            if(NOT _named_index EQUAL -1)
                if(_case STREQUAL "barrier" OR _case STREQUAL "wide")
                    # These rejection-only inputs are not executable scenarios.
                    continue()
                endif()
                math(EXPR _case_number "${_named_index} + 1")
                set(_fixture_name ${_case})
                # Preserve the named controls' original LDS extents and code,
                # including accesses at the end of the eight-byte allocation.
                set(_group_options)
            endif()
            if(_case STREQUAL "unknown-environment")
                set(_case_number 1)
                set(_metadata_option
                    -DCONSAN_METADATA_TARGET="amdgcn-amd-amdhsa-unknown-${_gpu}"
                )
            endif()
            if(_case IN_LIST _publication_cases)
                set(_case_number 1)
                set(_includes fixtures/lds_fixture_macros.s)
                set(_fixture_name ${_case})
                set(_source fixtures/publication.s)
                if(_case STREQUAL "publication_no_release")
                    set(_case_number 2)
                elseif(_case STREQUAL "publication_wrong_token")
                    set(_case_number 3)
                elseif(_case STREQUAL "publication_vcc_store")
                    set(_case_number 4)
                elseif(_case STREQUAL "publication_earlier_ds_wait")
                    set(_case_number 5)
                elseif(_case STREQUAL "publication_addend_load")
                    set(_case_number 6)
                elseif(_case STREQUAL "publication_wmma_addend")
                    set(_case_number 7)
                elseif(_case STREQUAL "publication_wmma_addend_spaced")
                    set(_case_number 8)
                elseif(_case STREQUAL "publication_outcome_load")
                    set(_case_number 9)
                elseif(_case STREQUAL "publication_upper_exec")
                    set(_case_number 10)
                endif()
            elseif(_case IN_LIST _pipeline_cases)
                set(_case_number 1)
                set(_includes fixtures/lds_fixture_macros.s)
                set(_fixture_name ${_case})
                set(_source fixtures/tensor_pipeline.s)
                if(_case STREQUAL "tensor_pipeline_full")
                    set(_layout_options -DCONSAN_TENSOR_EXEC=-1)
                elseif(_case STREQUAL "tensor_pipeline_partial")
                    set(_layout_options -DCONSAN_TENSOR_EXEC=0x81000009)
                else()
                    string(REPLACE "tensor_pipeline_" "" _variant ${_case})
                    string(TOUPPER "${_variant}" _variant)
                    set(_layout_options
                        -DCONSAN_TENSOR_EXEC=0
                        -DCONSAN_PIPELINE_${_variant}=1
                    )
                endif()
            elseif(_case IN_LIST _tensor_cases)
                set(_case_number 1)
                set(_includes fixtures/lds_fixture_macros.s)
                set(_fixture_name ${_case})
                set(_source fixtures/tensor.s)
                if(_case STREQUAL "tensor_load_b32_two_writers")
                    set(_layout_options -DCONSAN_TENSOR_TWO_WRITERS=1)
                    set(_exec 0x81000009)
                elseif(_case STREQUAL "tensor_load_multi")
                    set(_layout_options
                        -DCONSAN_TENSOR_MULTI=1
                        -DCONSAN_TENSOR_PEER=32
                    )
                    set(_exec 0)
                elseif(
                    _case
                        MATCHES
                        "^tensor_(load|store)_b32_(rank2|padding|gather|scatter|iterate|iterate_alias)$"
                )
                    string(TOUPPER "${CMAKE_MATCH_2}" _layout)
                    set(_layout_options
                        -DCONSAN_DESCRIPTOR_LAYOUT=1
                        -DCONSAN_TENSOR_${_layout}=1
                        -DCONSAN_TENSOR_PEER=32
                    )
                    set(_exec 0x81000009)
                elseif(_case STREQUAL "tensor_load_b32_extent")
                    set(_layout_options
                        -DCONSAN_TENSOR_EXTENT=1
                        -DCONSAN_TENSOR_PEER=4
                    )
                    set(_exec 0x81000009)
                elseif(_case MATCHES "^tensor_store_b32_(mixed|masked)$")
                    set(_layout_options -DCONSAN_TENSOR_PEER=8)
                    set(_exec 0x81000009)
                    if(_case MATCHES "_mixed$")
                        list(APPEND _layout_options -DCONSAN_TENSOR_MIXED=1)
                    else()
                        list(APPEND _layout_options -DCONSAN_TENSOR_MASKED=1)
                    endif()
                elseif(_case MATCHES "_b64_adjacent$")
                    set(_layout_options -DCONSAN_TENSOR_PEER=8)
                    set(_exec 0)
                else()
                    string(REGEX MATCH "b([0-9]+)" _bits "${_case}")
                    math(EXPR _peer "${CMAKE_MATCH_1} / 8 - 1")
                    set(_layout_options -DCONSAN_TENSOR_PEER=${_peer})
                    set(_exec 0x81000009)
                    if(_peer EQUAL 0)
                        set(_exec -1)
                    endif()
                endif()
                if(_case MATCHES "^tensor_store_")
                    list(APPEND _layout_options -DCONSAN_TENSOR_STORE=1)
                    if(_case MATCHES "_readread$")
                        list(APPEND _layout_options -DCONSAN_TENSOR_READ_PEER=1)
                    elseif(_case MATCHES "_b64_adjacent$")
                        list(
                            APPEND _layout_options
                            -DCONSAN_TENSOR_HIGH_BOUND=1
                        )
                    endif()
                endif()
                list(APPEND _layout_options -DCONSAN_TENSOR_EXEC=${_exec})
            elseif(_case IN_LIST _transfer_cases)
                set(_case_number 1)
                set(_includes fixtures/lds_fixture_macros.s)
                set(_fixture_name ${_case})
                if(_case MATCHES "^async_from_lds_")
                    set(_source fixtures/async_from_lds.s)
                elseif(_gpu STREQUAL "gfx1250")
                    set(_source fixtures/async_to_lds.s)
                else()
                    set(_source fixtures/direct_lds.s)
                    set(_group_options -DCONSAN_DIRECT_LDS_BYTES=256)
                endif()
                if(_gpu STREQUAL "gfx950")
                    set(_group_options
                        -DCONSAN_DIRECT_LDS_BYTES=1280
                        -DCONSAN_DIRECT_B128=1
                    )
                endif()
                if(_case MATCHES "_correct$")
                    set(_layout_options -DCONSAN_ORDERED=1)
                elseif(_case MATCHES "_(overlap|adjacent|bounds|readread)$")
                    set(_layout_options -DCONSAN_SPARSE=1)
                    if(_case MATCHES "_adjacent$")
                        list(APPEND _layout_options -DCONSAN_ADJACENT=1)
                    elseif(_case MATCHES "_readread$")
                        list(APPEND _layout_options -DCONSAN_READ_PEER=1)
                    elseif(_case MATCHES "_bounds$")
                        list(APPEND _layout_options -DCONSAN_ASYNC_BOUNDS=1)
                    endif()
                endif()
            elseif(_case IN_LIST _target_recording_cases)
                set(_case_number 1)
                set(_fixture_name ${_case})
                if(_case MATCHES "^recording_(distinct_lanes|repeated_)")
                    set(_layout_options -DCONSAN_RECORD_REPEATED=1)
                else()
                    set(_layout_options -DCONSAN_RECORD_GROUPS=1)
                endif()
                if(_case STREQUAL "recording_repeated_same_lane")
                    list(APPEND _layout_options -DCONSAN_RECORD_SAME_LANE=1)
                elseif(_case STREQUAL "recording_repeated_lane_four")
                    list(APPEND _layout_options -DCONSAN_RECORD_LANE_FOUR=1)
                elseif(_case STREQUAL "recording_fifth_address")
                    list(APPEND _layout_options -DCONSAN_RECORD_FIFTH=1)
                elseif(_case STREQUAL "recording_full_wave")
                    list(APPEND _layout_options -DCONSAN_RECORD_FULL_WAVE=1)
                    set(_group_options -DCONSAN_GROUP_BYTES=256)
                endif()
                if(_case MATCHES "_disjoint$")
                    list(APPEND _layout_options -DCONSAN_RECORD_DISJOINT=1)
                endif()
            elseif(_case MATCHES "^uniform_")
                set(_case_number 1)
                set(_fixture_name ${_case})
                set(_layout_options -DCONSAN_UNIFORM_STORE=1)
                if(_case MATCHES "^uniform_b([0-9]+)_")
                    set(_source fixtures/uniform_multiword.s)
                    set(_includes fixtures/lds_fixture_macros.s)
                    set(_layout_options -DCONSAN_WIDTH=${CMAKE_MATCH_1})
                    if(_case MATCHES "^uniform_b(8|16)_")
                        set(_source fixtures/uniform_subword.s)
                        if(_case MATCHES "_high_")
                            list(APPEND _layout_options -DCONSAN_STORE_HIGH=1)
                        endif()
                    endif()
                endif()
                if(_case MATCHES "_varying$")
                    list(APPEND _layout_options -DCONSAN_VARYING_VALUE=1)
                elseif(_case STREQUAL "uniform_store_write")
                    list(APPEND _layout_options -DCONSAN_PEER_WRITE=1)
                endif()
            elseif(_case STREQUAL "distant-entry")
                set(_case_number 2)
                set(_layout_options -DCONSAN_PREFIX_NOPS=33000)
            elseif(_case STREQUAL "site-stores")
                set(_case_number 2)
                set(_layout_options -DCONSAN_SITE_STORES=1)
            elseif(_case STREQUAL "dense-sites")
                set(_case_number 2)
                set(_layout_options -DCONSAN_LDS_ACCESS_PAIRS=256)
            elseif(_case MATCHES "^barrier-max([0-9]+)$")
                set(_case_number 15)
                set(_layout_options -DCONSAN_MAX_WORKGROUP=${CMAKE_MATCH_1})
            elseif(_case STREQUAL "no-barrier-max${_wave_size}")
                set(_case_number 1)
                set(_layout_options -DCONSAN_MAX_WORKGROUP=${_wave_size})
            endif()
            set(_object ${_directory}/${_fixture_name}.o)
            set(_image ${_directory}/${_fixture_name}.hsaco)
            add_custom_command(
                OUTPUT ${_object}
                COMMAND
                    ${CMAKE_CXX_COMPILER_LAUNCHER} ${AMDCXX} -x
                    assembler-with-cpp -P -target amdgcn-amd-amdhsa
                    -mcpu=${_gpu} -mcode-object-version=5 ${_wave_size_options}
                    -DCONSAN_TARGET="amdgcn-amd-amdhsa--${_gpu}"
                    ${_metadata_option} -DCONSAN_WAVE_SIZE=${_wave_size}
                    -DCONSAN_LEGACY=${_legacy} -DCONSAN_GFX12=${_gfx12}
                    -DCONSAN_CASE=${_case_number} ${_group_options}
                    ${_layout_options} -c ${CMAKE_CURRENT_SOURCE_DIR}/${_source}
                    -o ${_object}
                DEPENDS ${_source} ${_includes} ${AMDCXX}
                VERBATIM
            )
            add_custom_command(
                OUTPUT ${_image}
                COMMAND
                    ${ROCM_PATH}/lib/llvm/bin/ld.lld -shared ${_object} -o
                    ${_image}
                DEPENDS ${_object}
                VERBATIM
            )
            list(APPEND _target_fixtures ${_image})
        endforeach()
        foreach(_case IN ITEMS 1 2 3)
            set(_bundle ${_directory}/hip-${_case}.bundle)
            set(_image ${_directory}/hip-${_case}.hsaco)
            add_custom_command(
                OUTPUT ${_bundle}
                COMMAND
                    ${CMAKE_CXX_COMPILER_LAUNCHER} ${AMDCXX} -x hip
                    --offload-arch=${_gpu} --rocm-path=${ROCM_PATH}
                    --cuda-device-only -O2 -mcode-object-version=5 -mllvm
                    -amdgpu-enable-vopd=0 ${_wave_size_options}
                    -DCONSAN_CASE=${_case} -fno-exceptions
                    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/native_lds.hip -o
                    ${_bundle}
                DEPENDS fixtures/native_lds.hip ${AMDCXX}
                VERBATIM
            )
            add_custom_command(
                OUTPUT ${_image}
                COMMAND
                    ${ROCM_PATH}/lib/llvm/bin/clang-offload-bundler --type=o
                    --unbundle --targets=hipv4-amdgcn-amd-amdhsa--${_gpu}
                    --input=${_bundle} --output=${_image}
                DEPENDS ${_bundle}
                VERBATIM
            )
            list(APPEND _target_fixtures ${_image})
        endforeach()
        set(_flat_specs)
        foreach(_direction IN ITEMS load store)
            if(_direction STREQUAL "load")
                set(_scenarios
                    overlap
                    adjacent
                    empty
                    ordered
                    oob
                    offset
                    readread
                    likely
                    alternate
                    unknown
                    nongroup
                )
                if(_gfx12)
                    list(APPEND _scenarios underflow overflow)
                endif()
            else()
                set(_scenarios overlap adjacent ordered tail)
            endif()
            if(_gpu STREQUAL "gfx1250")
                list(APPEND _scenarios scalar backward)
            endif()
            string(TOUPPER "${_direction}" _direction_define)
            foreach(_scenario IN LISTS _scenarios)
                set(_name flat-${_direction}-${_scenario})
                string(TOUPPER "${_scenario}" _scenario_define)
                list(APPEND _flat_specs "${_name}:32:0:0:0:0")
                set(_flat_options_${_name}
                    -DFLAT_${_direction_define}=1
                    -DFLAT_${_scenario_define}=1
                )
                if(NOT _scenario MATCHES "^(oob|underflow|overflow)$")
                    list(APPEND _flat_cases_${_gpu}_${_wave_size} ${_name})
                endif()
            endforeach()
        endforeach()
        list(
            APPEND _flat_cases_${_gpu}_${_wave_size}
            flat-load-strict
            flat-load-provenstrict
            flat-load-unknownstrict
            flat-load-nongroupstrict
        )
        foreach(_scenario IN ITEMS values overlap adjacent)
            set(_name flat-half-${_scenario})
            string(TOUPPER "${_scenario}" _scenario_define)
            list(APPEND _flat_specs "${_name}:16:0:0:0:0")
            set(_flat_options_${_name} -DFLAT_${_scenario_define}=1)
            list(APPEND _flat_cases_${_gpu}_${_wave_size} ${_name})
        endforeach()
        foreach(_bits IN ITEMS 64 128)
            foreach(_scenario IN ITEMS values overlap adjacent)
                set(_name flat-b${_bits}-${_scenario})
                string(TOUPPER "${_scenario}" _scenario_define)
                list(APPEND _flat_specs "${_name}:${_bits}:0:0:0:0")
                set(_flat_options_${_name} -DFLAT_${_scenario_define}=1)
                list(APPEND _flat_cases_${_gpu}_${_wave_size} ${_name})
            endforeach()
        endforeach()
        if(_gpu STREQUAL "gfx1250")
            foreach(_form IN ITEMS half b64 b128)
                foreach(_scenario IN ITEMS values overlap adjacent)
                    set(_name flat-saddr${_form}-${_scenario})
                    set(_source flat-${_form}-${_scenario})
                    if(_form STREQUAL "half")
                        set(_width 16)
                    else()
                        string(SUBSTRING "${_form}" 1 -1 _width)
                    endif()
                    list(APPEND _flat_specs "${_name}:${_width}:0:0:0:0")
                    set(_flat_options_${_name}
                        ${_flat_options_${_source}}
                        -DFLAT_SCALAR_WIDTH=1
                    )
                    list(APPEND _flat_cases_${_gpu}_${_wave_size} ${_name})
                endforeach()
            endforeach()
        endif()
        foreach(_direction IN ITEMS load store)
            string(TOUPPER "${_direction}" _direction_define)
            foreach(_scenario IN ITEMS helper helperordered)
                set(_name flat-${_direction}-${_scenario})
                list(APPEND _flat_specs "${_name}:32:0:0:0:0")
                set(_flat_options_${_name}
                    -DFLAT_HELPER=1
                    -DFLAT_${_direction_define}=1
                    -DFLAT_UNKNOWN=1
                )
                if(_scenario STREQUAL "helperordered")
                    list(APPEND _flat_options_${_name} -DFLAT_ORDERED=1)
                endif()
                list(APPEND _flat_cases_${_gpu}_${_wave_size} ${_name})
            endforeach()
            list(
                APPEND _flat_cases_${_gpu}_${_wave_size}
                flat-${_direction}-helperstrict
            )
        endforeach()
        if(_gpu STREQUAL "gfx950" OR _gpu STREQUAL "gfx1250")
            list(
                APPEND _flat_specs
                "flat-load-helper-barrier-after-call:32:0:0:0:0"
                "flat-store-helper-barrier-before-call:32:0:0:0:0"
            )
            set(_flat_options_flat-load-helper-barrier-after-call
                ${_flat_options_flat-load-helper}
                -DHELPER_BARRIER_AFTER_CALL=1
            )
            set(_flat_options_flat-store-helper-barrier-before-call
                ${_flat_options_flat-store-helper}
                -DHELPER_BARRIER_BEFORE_CALL=1
            )
        endif()
        if(_gpu STREQUAL "gfx950")
            list(APPEND _flat_specs "flat-store-helper-after-caller:32:0:0:0:0")
            set(_flat_options_flat-store-helper-after-caller
                ${_flat_options_flat-store-helper}
                -DHELPER_AFTER_CALLER=1
            )
            foreach(
                _control
                IN
                ITEMS
                    lookalike
                    other
                    width
                    earlier
                    wrong
                    private
                    global
                    alias
                    badreturn
                    clobber
            )
                string(TOUPPER "${_control}" _define)
                set(_name flat-load-helper${_control})
                list(APPEND _flat_specs "${_name}:32:0:0:0:0")
                set(_flat_options_${_name}
                    -DFLAT_HELPER=1
                    -DFLAT_LOAD=1
                    -DHELPER_${_define}=1
                )
                if(_control STREQUAL "global")
                    list(APPEND _flat_options_${_name} -DFLAT_NONGROUP=1)
                elseif(NOT _control STREQUAL "private")
                    list(APPEND _flat_options_${_name} -DFLAT_UNKNOWN=1)
                endif()
            endforeach()
        endif()
        foreach(_name IN ITEMS flat-store-overlap flat-store-helper)
            list(APPEND _flat_options_${_name} -DFLAT_COLLIDING_WRITERS=1)
        endforeach()
        set(_multi_entry_variants)
        if(_legacy)
            set(_multi_entry_variants 0 1 2 3)
        elseif(
            (_gpu STREQUAL "gfx1100" OR _gpu STREQUAL "gfx1201")
            AND _wave_size EQUAL 64
        )
            set(_multi_entry_variants 3)
        endif()
        foreach(_native_agpr IN LISTS _multi_entry_variants)
            set(_bundle ${_directory}/cdna-multi-${_native_agpr}.bundle)
            set(_image ${_directory}/cdna-multi-${_native_agpr}.hsaco)
            add_custom_command(
                OUTPUT ${_bundle}
                COMMAND
                    ${CMAKE_CXX_COMPILER_LAUNCHER} ${AMDCXX} -x hip
                    --offload-arch=${_gpu} --rocm-path=${ROCM_PATH}
                    --cuda-device-only -O2 -mcode-object-version=5 -mllvm
                    -amdgpu-enable-vopd=0 ${_wave_size_options}
                    -DCONSAN_NATIVE_AGPR=${_native_agpr}
                    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/cdna_multi_entry.hip -o
                    ${_bundle}
                DEPENDS fixtures/cdna_multi_entry.hip ${AMDCXX}
                VERBATIM
            )
            add_custom_command(
                OUTPUT ${_image}
                COMMAND
                    ${ROCM_PATH}/lib/llvm/bin/clang-offload-bundler --type=o
                    --unbundle --targets=hipv4-amdgcn-amd-amdhsa--${_gpu}
                    --input=${_bundle} --output=${_image}
                DEPENDS ${_bundle}
                VERBATIM
            )
            list(APPEND _target_fixtures ${_image})
        endforeach()
        set(_atomic_specs)
        set(_atomic_forms u32 u64 f32 cas)
        if(_legacy OR _gpu STREQUAL "gfx1250")
            list(APPEND _atomic_forms f64)
        endif()
        foreach(_form IN LISTS _atomic_forms)
            string(TOUPPER "${_form}" _form_define)
            foreach(
                _scenario
                IN
                ITEMS count read write atomic adjacent
            )
                set(_name atomic-${_form}-${_scenario})
                string(TOUPPER "${_scenario}" _scenario_define)
                list(APPEND _atomic_specs "${_name}:32:0:0:0:0")
                list(APPEND _atomic_cases_${_gpu}_${_wave_size} ${_name})
                set(_atomic_options_${_name}
                    -DCONSAN_ATOMIC=1
                    -DATOMIC_${_form_define}=1
                    -DATOMIC_${_scenario_define}=1
                )
            endforeach()
        endforeach()
        set(_dual_specs)
        foreach(_bits IN ITEMS 32 64)
            foreach(_spacing IN ITEMS normal stride64)
                set(_suffix "")
                if(_legacy)
                    if(_spacing STREQUAL "stride64")
                        set(_suffix st64)
                    endif()
                    set(_dual_read ds_read2${_suffix}_b${_bits})
                    set(_dual_write ds_write2${_suffix}_b${_bits})
                else()
                    if(_spacing STREQUAL "stride64")
                        set(_suffix _stride64)
                    endif()
                    set(_dual_read ds_load_2addr${_suffix}_b${_bits})
                    set(_dual_write ds_store_2addr${_suffix}_b${_bits})
                endif()
                math(EXPR _scale "${_bits} / 8")
                if(_spacing STREQUAL "stride64")
                    math(EXPR _scale "${_scale} * 64")
                endif()
                set(_dual_cases values-high overlap gap)
                if(_bits EQUAL 32 AND _spacing STREQUAL "normal")
                    list(APPEND _dual_cases collision)
                endif()
                foreach(_case IN LISTS _dual_cases)
                    set(_name dual-b${_bits}-${_spacing}-${_case})
                    set(_high 0)
                    set(_peer 0)
                    set(_colliding 0)
                    if(_case STREQUAL "values-high")
                        set(_high 1)
                    elseif(_case STREQUAL "collision")
                        set(_colliding 1)
                    elseif(_case STREQUAL "overlap")
                        set(_peer 5)
                    else()
                        set(_peer 4)
                    endif()
                    list(
                        APPEND _dual_specs
                        ${_name}:${_bits}:0:${_high}:0:${_colliding}
                    )
                    set(_dual_options_${_name}
                        -DCONSAN_DUAL_READ=${_dual_read}
                        -DCONSAN_DUAL_WRITE=${_dual_write}
                        -DCONSAN_DUAL_SCALE=${_scale}
                        -DCONSAN_DUAL_PEER=${_peer}
                    )
                endforeach()
                foreach(
                    _regression
                    IN
                    ITEMS values high cross-ordinal-collision
                )
                    if(
                        _regression STREQUAL "cross-ordinal-collision"
                        AND NOT _spacing STREQUAL "normal"
                    )
                        continue()
                    endif()
                    set(_name dual-b${_bits}-${_spacing}-${_regression})
                    set(_high 0)
                    set(_colliding 0)
                    if(_regression STREQUAL "high")
                        set(_high 1)
                    elseif(_regression STREQUAL "cross-ordinal-collision")
                        set(_colliding 1)
                    endif()
                    list(
                        APPEND _dual_specs
                        ${_name}:${_bits}:0:${_high}:0:${_colliding}
                    )
                    set(_dual_options_${_name}
                        -DCONSAN_DUAL_READ=${_dual_read}
                        -DCONSAN_DUAL_WRITE=${_dual_write}
                        -DCONSAN_DUAL_REGRESSION=1
                    )
                endforeach()
            endforeach()
        endforeach()
        set(_transpose_specs)
        if(_gpu STREQUAL "gfx950" OR _gpu STREQUAL "gfx1250")
            foreach(_bits IN ITEMS 4 6 8 16)
                set(_transpose_scenarios
                    full
                    partial
                    empty
                    overlap
                    adjacent
                )
                if(_gpu STREQUAL "gfx1250")
                    list(APPEND _transpose_scenarios short)
                endif()
                foreach(_scenario IN LISTS _transpose_scenarios)
                    list(
                        APPEND _transpose_specs
                        "transpose-${_bits}-${_scenario}:0:0:0:0:0"
                    )
                endforeach()
            endforeach()
        endif()
        # Keep toolchain-produced V6 inputs within the existing entry profile.
        # gfx1250 uses assembly because its HIP startup prefetch needs separate
        # instruction admission. HIP inputs disable argument preloads.
        set(_v6_directory ${_directory}/code-object-v6)
        file(MAKE_DIRECTORY ${_v6_directory})
        if(_gpu STREQUAL "gfx1250")
            set(_v6_object ${_v6_directory}/native-2.o)
            set(_v6_image ${_v6_directory}/native-2.hsaco)
            add_custom_command(
                OUTPUT ${_v6_object}
                COMMAND
                    ${CMAKE_CXX_COMPILER_LAUNCHER} ${AMDCXX} -x
                    assembler-with-cpp -P -target amdgcn-amd-amdhsa
                    -mcpu=${_gpu} -mcode-object-version=6 ${_wave_size_options}
                    -DCONSAN_TARGET="amdgcn-amd-amdhsa--${_gpu}"
                    -DCONSAN_METADATA_TARGET="amdgcn-amd-amdhsa--${_gpu}"
                    -DCONSAN_WAVE_SIZE=${_wave_size} -DCONSAN_LEGACY=0
                    -DCONSAN_GFX12=1 -DCONSAN_CASE=2 -DCONSAN_GROUP_BYTES=128 -c
                    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/native_lds.s -o
                    ${_v6_object}
                DEPENDS fixtures/native_lds.s ${AMDCXX}
                VERBATIM
            )
            add_custom_command(
                OUTPUT ${_v6_image}
                COMMAND
                    ${ROCM_PATH}/lib/llvm/bin/ld.lld -shared ${_v6_object} -o
                    ${_v6_image}
                DEPENDS ${_v6_object}
                VERBATIM
            )
        else()
            set(_v6_bundle ${_v6_directory}/hip-2.bundle)
            set(_v6_image ${_v6_directory}/hip-2.hsaco)
            add_custom_command(
                OUTPUT ${_v6_bundle}
                COMMAND
                    ${CMAKE_CXX_COMPILER_LAUNCHER} ${AMDCXX} -x hip
                    --offload-arch=${_gpu} --rocm-path=${ROCM_PATH}
                    --cuda-device-only -O2 -mcode-object-version=6 -mllvm
                    -amdgpu-enable-vopd=0 -mllvm -amdgpu-kernarg-preload=false
                    ${_wave_size_options} -DCONSAN_CASE=2 -fno-exceptions
                    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/native_lds.hip -o
                    ${_v6_bundle}
                DEPENDS fixtures/native_lds.hip ${AMDCXX}
                VERBATIM
            )
            add_custom_command(
                OUTPUT ${_v6_image}
                COMMAND
                    ${ROCM_PATH}/lib/llvm/bin/clang-offload-bundler --type=o
                    --unbundle --targets=hipv4-amdgcn-amd-amdhsa--${_gpu}
                    --input=${_v6_bundle} --output=${_v6_image}
                DEPENDS ${_v6_bundle}
                VERBATIM
            )
        endif()
        list(APPEND _target_fixtures ${_v6_image})
        foreach(
            _spec
            IN
            ITEMS
                ${_atomic_specs}
                ${_flat_specs}
                ${_transpose_specs}
                u16:16:0:0:0:0
                i16:16:1:0:0:0
                b64:64:0:0:0:0
                b128:128:0:0:0:0
                u16-high:16:0:1:0:0
                i16-high:16:1:1:0:0
                b64-high:64:0:1:0:0
                b128-high:128:0:1:0:0
                b128-alias:128:0:0:1:0
                b64-collision:64:0:0:0:1
                ${_dual_specs}
                u8:8:0:0:0:0
                i8-alias-high:8:1:1:1:0
                b8-overlap:8:0:0:0:0:0
                b8-adjacent:8:0:0:0:0:1
                b8-disjoint:8:0:0:0:0:2
                b96:96:0:0:0:0
                b96-alias-high:96:0:1:1:0
                b96-overlap:96:0:0:0:0:4
                b96-adjacent:96:0:0:0:0:8
                b96-disjoint:96:0:0:0:0:12
                d16-u8:17:0:0:0:0
                d16-i8-high:17:1:1:0:0
                d16-u16:17:0:0:0:0
                d16-overlap:17:0:0:0:0:0
                d16-adjacent:17:0:0:0:0:4
        )
            string(REPLACE ":" ";" _parts ${_spec})
            list(GET _parts 0 _name)
            if(
                NOT _gpu STREQUAL "gfx1250"
                AND (
                    _name STREQUAL "u16-high"
                    OR _name STREQUAL "i16-high"
                    OR _name STREQUAL "b128-high"
                    OR _name STREQUAL "b64-collision"
                )
            )
                continue()
            endif()
            list(GET _parts 1 _width)
            list(GET _parts 2 _signed)
            list(GET _parts 3 _high)
            list(GET _parts 4 _alias)
            list(GET _parts 5 _collision)
            set(_peer_option)
            list(LENGTH _parts _part_count)
            if(_part_count EQUAL 7)
                list(GET _parts 6 _peer_offset)
                if(_width EQUAL 8)
                    set(_peer_option -DCONSAN_B8_PEER_STRIDE=${_peer_offset})
                elseif(_width EQUAL 17)
                    set(_peer_option -DCONSAN_D16_PEER_OFFSET=${_peer_offset})
                else()
                    set(_peer_option -DCONSAN_B96_PEER_OFFSET=${_peer_offset})
                endif()
            endif()
            if(_name STREQUAL "d16-u16")
                set(_peer_option -DCONSAN_D16_HALF=1)
            endif()
            if(_name MATCHES "^transpose-([0-9]+)-(.*)$")
                set(_form ${CMAKE_MATCH_1})
                set(_scenario ${CMAKE_MATCH_2})
                set(_peer_option -DCONSAN_TRANSPOSE_BITS=${_form})
                if(
                    _scenario STREQUAL "adjacent"
                    OR _scenario STREQUAL "overlap"
                )
                    list(APPEND _peer_option -DTR_PEER=1)
                endif()
                string(TOUPPER "${_scenario}" _scenario_define)
                list(APPEND _peer_option -DTR_${_scenario_define}=1)
            endif()
            if(_name MATCHES "^flat-")
                set(_fixture_source fixtures/group_flat.s)
                set(_fixture_deps)
                if(_width EQUAL 16)
                    set(_fixture_source fixtures/group_flat_half.s)
                elseif(_width EQUAL 64 OR _width EQUAL 128)
                    set(_fixture_source fixtures/group_flat_wide.s)
                endif()
            else()
                set(_fixture_source fixtures/native_widths.s)
                set(_fixture_deps
                    fixtures/native_atomic.inc
                    fixtures/native_d16.inc
                    fixtures/native_dual.inc
                    fixtures/native_transpose.inc
                )
            endif()
            set(_object ${_directory}/width-${_name}.o)
            set(_image ${_directory}/width-${_name}.hsaco)
            add_custom_command(
                OUTPUT ${_object}
                COMMAND
                    ${CMAKE_CXX_COMPILER_LAUNCHER} ${AMDCXX} -x
                    assembler-with-cpp -P -target amdgcn-amd-amdhsa
                    -mcpu=${_gpu} -mcode-object-version=5 ${_wave_size_options}
                    -DCONSAN_TARGET="amdgcn-amd-amdhsa--${_gpu}"
                    -DCONSAN_WAVE_SIZE=${_wave_size} -DCONSAN_LEGACY=${_legacy}
                    -DCONSAN_GFX12=${_gfx12} -DCONSAN_WIDTH=${_width}
                    -DCONSAN_SIGNED=${_signed} -DCONSAN_HIGH=${_high}
                    -DCONSAN_ALIAS=${_alias} -DCONSAN_COLLISION=${_collision}
                    ${_peer_option} ${_dual_options_${_name}}
                    ${_atomic_options_${_name}} ${_flat_options_${_name}} -c
                    ${CMAKE_CURRENT_SOURCE_DIR}/${_fixture_source} -o ${_object}
                DEPENDS
                    ${_fixture_source}
                    fixtures/lds_fixture_macros.s
                    ${_fixture_deps}
                    ${AMDCXX}
                VERBATIM
            )
            add_custom_command(
                OUTPUT ${_image}
                COMMAND
                    ${ROCM_PATH}/lib/llvm/bin/ld.lld -shared ${_object} -o
                    ${_image}
                DEPENDS ${_object}
                VERBATIM
            )
            list(APPEND _target_fixtures ${_image})
        endforeach()
        foreach(
            _case
            IN
            ITEMS 1 2 3 4 5
        )
            if(NOT _gpu STREQUAL "gfx1250")
                continue()
            endif()
            set(_object ${_directory}/mixed-${_case}.o)
            set(_image ${_directory}/mixed-${_case}.hsaco)
            add_custom_command(
                OUTPUT ${_object}
                COMMAND
                    ${CMAKE_CXX_COMPILER_LAUNCHER} ${AMDCXX} -x
                    assembler-with-cpp -P -target amdgcn-amd-amdhsa
                    -mcpu=${_gpu} -mcode-object-version=5 ${_wave_size_options}
                    -DCONSAN_TARGET="amdgcn-amd-amdhsa--${_gpu}"
                    -DCONSAN_WAVE_SIZE=${_wave_size} -DCONSAN_LEGACY=${_legacy}
                    -DCONSAN_GFX12=${_gfx12} -DCONSAN_MIXED=${_case} -c
                    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/mixed_widths.s -o
                    ${_object}
                DEPENDS fixtures/mixed_widths.s ${AMDCXX}
                VERBATIM
            )
            add_custom_command(
                OUTPUT ${_image}
                COMMAND
                    ${ROCM_PATH}/lib/llvm/bin/ld.lld -shared ${_object} -o
                    ${_image}
                DEPENDS ${_object}
                VERBATIM
            )
            list(APPEND _target_fixtures ${_image})
        endforeach()
        set(_group_cases
            1
            2
            3
            4
            5
            6
        )
        foreach(_version IN ITEMS 4 5 6)
            list(
                APPEND _group_cases
                wg-xyz-v${_version}
                packed-xyz-v${_version}
            )
        endforeach()
        if(_gpu STREQUAL "gfx1100" AND _wave_size EQUAL 32)
            list(APPEND _group_cases packed-xyz-v5-user13)
        endif()
        if(_gpu STREQUAL "gfx942" OR _gpu STREQUAL "gfx1100")
            list(APPEND _group_cases wg-xyz-v3 packed-xyz-v3)
            file(MAKE_DIRECTORY ${_directory}/code-object-v3)
        endif()
        foreach(_case IN LISTS _group_cases)
            set(_group_directory ${_directory})
            set(_group_v3 OFF)
            if(_case MATCHES "^(wg|packed)-xyz-v([3456])(-user13)?$")
                set(_version ${CMAKE_MATCH_2})
                set(_assembler_version ${_version})
                if(_version EQUAL 3)
                    # AMD LLVM emits the V3 note from assembly but only emits
                    # V4 or newer ELF headers.
                    set(_assembler_version 4)
                    set(_group_v3 ON)
                    set(_group_directory ${_directory}/code-object-v3)
                endif()
                if(CMAKE_MATCH_1 STREQUAL "packed")
                    set(_workitem_mode 2)
                else()
                    set(_workitem_mode 0)
                endif()
                set(_group_options
                    -mcode-object-version=${_assembler_version}
                    -DCONSAN_CODE_OBJECT_VERSION=${_version}
                    -DCONSAN_GROUP_CASE=1
                    -DCONSAN_XYZ_WORKITEM_MODE=${_workitem_mode}
                )
                if(CMAKE_MATCH_3)
                    list(APPEND _group_options -DCONSAN_USER_SGPRS=13)
                endif()
            else()
                set(_group_options
                    -mcode-object-version=5
                    -DCONSAN_GROUP_CASE=${_case}
                )
            endif()
            set(_object ${_group_directory}/group-${_case}.o)
            set(_image ${_group_directory}/group-${_case}.hsaco)
            set(_linked_image ${_image})
            if(_group_v3)
                set(_linked_image ${_group_directory}/group-${_case}.v4.hsaco)
            endif()
            add_custom_command(
                OUTPUT ${_object}
                COMMAND
                    ${CMAKE_CXX_COMPILER_LAUNCHER} ${AMDCXX} -x
                    assembler-with-cpp -P -target amdgcn-amd-amdhsa
                    -mcpu=${_gpu} ${_group_options} ${_wave_size_options}
                    -DCONSAN_TARGET="amdgcn-amd-amdhsa--${_gpu}"
                    -DCONSAN_WAVE_SIZE=${_wave_size} -DCONSAN_LEGACY=${_legacy}
                    -DCONSAN_GFX12=${_gfx12} -c
                    ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/workgroup_lds.s -o
                    ${_object}
                DEPENDS fixtures/workgroup_lds.s ${AMDCXX}
                VERBATIM
            )
            add_custom_command(
                OUTPUT ${_linked_image}
                COMMAND
                    ${ROCM_PATH}/lib/llvm/bin/ld.lld -shared ${_object} -o
                    ${_linked_image}
                DEPENDS ${_object}
                VERBATIM
            )
            if(_group_v3)
                add_custom_command(
                    OUTPUT ${_image}
                    COMMAND
                        ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/set_xyz_v3_header.py
                        ${_linked_image} ${_image}
                    DEPENDS ${_linked_image} fixtures/set_xyz_v3_header.py
                    VERBATIM
                )
            endif()
            list(APPEND _target_fixtures ${_image})
        endforeach()
        set(_object ${_directory}/native-no-workgroup-id.o)
        set(_image ${_directory}/native-no-workgroup-id.hsaco)
        add_custom_command(
            OUTPUT ${_object}
            COMMAND
                ${CMAKE_CXX_COMPILER_LAUNCHER} ${AMDCXX} -x assembler-with-cpp
                -P -target amdgcn-amd-amdhsa -mcpu=${_gpu}
                -mcode-object-version=5 ${_wave_size_options}
                -DCONSAN_GROUP_BYTES=128 -DCONSAN_NO_WORKGROUP_ID=1
                -DCONSAN_CASE=2 -DCONSAN_LEGACY=${_legacy}
                -DCONSAN_GFX12=${_gfx12} -DCONSAN_WAVE_SIZE=${_wave_size}
                -DCONSAN_TARGET="amdgcn-amd-amdhsa--${_gpu}" -c
                ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/native_lds.s -o ${_object}
            DEPENDS fixtures/native_lds.s ${AMDCXX}
            VERBATIM
        )
        add_custom_command(
            OUTPUT ${_image}
            COMMAND
                ${ROCM_PATH}/lib/llvm/bin/ld.lld -shared ${_object} -o ${_image}
            DEPENDS ${_object}
            VERBATIM
        )
        list(APPEND _target_fixtures ${_image})
    endforeach()
endforeach()
add_custom_target(consan_target_fixtures DEPENDS ${_target_fixtures})
