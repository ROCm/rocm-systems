// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <profiler-hub/cpp/writer/api_v1.hpp>
#include <profiler-hub/cpp/writer/api_v2.hpp>

#include "writer_impl/entity_registry.hpp"

#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace profiler_hub
{

class insert_validator
{
public:
    explicit insert_validator(std::shared_ptr<entity_registry> registry);

    insert_validator& require_node(const std::optional<api::common::node_id_t>& node_id);
    insert_validator& require_node(api::common::node_id_t node_id);

    insert_validator& require_process(
        const std::optional<api::common::process_id_t>& process_id);
    insert_validator& require_process(api::common::process_id_t process_id);

    insert_validator& require_thread(
        const std::optional<api::common::thread_id_t>& thread_id);

    insert_validator& require_agent(
        const std::optional<api::common::agent_unique_id_t>& agent_id);
    insert_validator& require_agent(const api::common::agent_unique_id_t& agent_id);

    insert_validator& require_queue(
        const std::optional<api::common::queue_id_t>& queue_id);

    insert_validator& require_stream(
        const std::optional<api::common::stream_id_t>& stream_id);

    insert_validator& require_kernel_symbol(
        api::common::kernel_symbol_id_t kernel_symbol_id);

    insert_validator& require_code_object(api::common::code_object_id_t code_object_id);

    insert_validator& require_pmc(
        const api::v1::pmc_info_unique_id_t& pmc_unique_id);
    insert_validator& require_pmc(const api::v2::pmc_info_unique_id_t& pmc_unique_id);

    insert_validator& validate_optional_thread(
        const std::optional<api::common::thread_id_t>& thread_id);

    insert_validator& validate_optional_process(
        const std::optional<api::common::process_id_t>& process_id);

    insert_validator& validate_optional_agent(
        const std::optional<api::common::agent_unique_id_t>& agent_id,
        std::string_view                                      agent_role = "Agent");

    insert_validator& validate_optional_queue(
        const std::optional<api::common::queue_id_t>& queue_id);

    insert_validator& validate_optional_stream(
        const std::optional<api::common::stream_id_t>& stream_id);

    [[nodiscard]] primary_key_t resolve_process_key(
        const std::optional<api::common::process_id_t>& process_id) const;

    [[nodiscard]] primary_key_t resolve_process_key(
        api::common::process_id_t process_id) const;

    [[nodiscard]] primary_key_t resolve_thread_key(
        const std::optional<api::common::thread_id_t>& thread_id) const;

    [[nodiscard]] primary_key_t resolve_agent_key(
        const std::optional<api::common::agent_unique_id_t>& agent_id) const;

    [[nodiscard]] primary_key_t resolve_agent_key(
        const api::common::agent_unique_id_t& agent_id) const;

    [[nodiscard]] primary_key_t resolve_queue_key(
        const std::optional<api::common::queue_id_t>& queue_id) const;

    [[nodiscard]] primary_key_t resolve_stream_key(
        const std::optional<api::common::stream_id_t>& stream_id) const;

    [[nodiscard]] primary_key_t resolve_pmc_key(
        const api::v1::pmc_info_unique_id_t& pmc_unique_id) const;
    [[nodiscard]] primary_key_t resolve_pmc_key(
        const api::v2::pmc_info_unique_id_t& pmc_unique_id) const;

    [[nodiscard]] std::optional<primary_key_t> resolve_optional_process_key(
        const std::optional<api::common::process_id_t>& process_id) const;

    [[nodiscard]] std::optional<primary_key_t> resolve_optional_thread_key(
        const std::optional<api::common::thread_id_t>& thread_id) const;

    [[nodiscard]] std::optional<primary_key_t> resolve_optional_agent_key(
        const std::optional<api::common::agent_unique_id_t>& agent_id) const;

    [[nodiscard]] std::optional<primary_key_t> resolve_optional_queue_key(
        const std::optional<api::common::queue_id_t>& queue_id) const;

    [[nodiscard]] std::optional<primary_key_t> resolve_optional_stream_key(
        const std::optional<api::common::stream_id_t>& stream_id) const;

    [[nodiscard]] std::optional<primary_key_t> resolve_optional_string_key(
        const std::optional<std::string>& str) const;

    [[nodiscard]] entity_registry& registry() const;

private:
    std::shared_ptr<entity_registry> m_registry;
};

}  // namespace profiler_hub
