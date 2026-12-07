// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "counter_name_fixtures.hpp"
#include "library/pmc/collectors/nic/counter_selection.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <ranges>
#include <string_view>
#include <vector>

using rocprofsys::pmc::collectors::nic::counter_selection;
using rocprofsys::pmc::collectors::nic::testing::k_salina_counters;
using rocprofsys::pmc::collectors::nic::testing::k_thor2_counters;
using rocprofsys::pmc::collectors::nic::testing::k_vulcano_counters;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::IsEmpty;

namespace
{
template <typename Names>
std::vector<std::string_view>
selected(const counter_selection& selection, const Names& names)
{
    auto kept = names | std::views::filter([&selection](std::string_view name) {
                    return selection.selects(name);
                });
    return { kept.begin(), kept.end() };
}

// The counters the collector recorded on Pensando before the defaults existed.
constexpr auto k_pensando_defaults = std::to_array<std::string_view>({
    "req_rx_impl_nak_seq_err",
    "req_rx_pkt_seq_err",
    "resp_tx_pkt_seq_err",
    "rx_rdma_cnp_pkts",
    "rx_rdma_ucast_bytes",
    "rx_rdma_ucast_pkts",
    "tx_rdma_cnp_pkts",
    "tx_rdma_ucast_bytes",
    "tx_rdma_ucast_pkts",
});
}  // namespace

TEST(counter_selection, defaults_select_ten_thor2_counters)
{
    const auto selection = counter_selection::parse("");

    EXPECT_THAT(selected(selection, k_thor2_counters),
                ElementsAre("implied_nak_seq_err", "local_ack_timeout_err", "np_cnp_pkts",
                            "out_of_sequence", "packet_seq_err", "rp_cnp_handled",
                            "rx_bytes", "rx_pkts", "tx_bytes", "tx_pkts"));
}

TEST(counter_selection, defaults_select_the_pensando_counters_on_salina)
{
    const auto selection = counter_selection::parse("");

    EXPECT_THAT(selected(selection, k_salina_counters),
                ElementsAreArray(k_pensando_defaults));
}

TEST(counter_selection, defaults_select_the_pensando_counters_on_vulcano)
{
    const auto selection = counter_selection::parse("");

    EXPECT_THAT(selected(selection, k_vulcano_counters),
                ElementsAreArray(k_pensando_defaults));
}

TEST(counter_selection, only_separators_select_the_defaults)
{
    const auto selection = counter_selection::parse(" , ; ");

    EXPECT_THAT(
        selected(selection, k_thor2_counters),
        ElementsAreArray(selected(counter_selection::parse(""), k_thor2_counters)));
}

TEST(counter_selection, all_in_any_case_selects_every_counter)
{
    const auto selection = counter_selection::parse(" ALL ");

    EXPECT_THAT(selected(selection, k_vulcano_counters),
                ElementsAreArray(k_vulcano_counters));
}

TEST(counter_selection, none_selects_nothing)
{
    const auto selection = counter_selection::parse("none");

    EXPECT_TRUE(selection.selects_nothing());
    EXPECT_THAT(selected(selection, k_thor2_counters), IsEmpty());
}

TEST(counter_selection, entries_split_on_commas_and_semicolons_and_are_trimmed)
{
    const auto selection = counter_selection::parse(" tx_bytes ; rx_pkts,  *seq_err* ");

    EXPECT_THAT(
        selected(selection, k_thor2_counters),
        ElementsAre("implied_nak_seq_err", "packet_seq_err", "rx_pkts", "tx_bytes"));
}

TEST(counter_selection, bracket_glob_selects_both_directions)
{
    const auto selection = counter_selection::parse("[tr]x_pkts");

    EXPECT_THAT(selected(selection, k_thor2_counters), ElementsAre("rx_pkts", "tx_pkts"));
}

TEST(counter_selection, matching_ignores_case)
{
    const auto selection = counter_selection::parse("TX_BYTES");

    EXPECT_THAT(selected(selection, k_thor2_counters), ElementsAre("tx_bytes"));
}

TEST(counter_selection, partial_name_selects_nothing)
{
    const auto selection = counter_selection::parse("bytes");

    EXPECT_THAT(selected(selection, k_thor2_counters), IsEmpty());
    EXPECT_THAT(selection.unmatched_entries(k_thor2_counters), ElementsAre("bytes"));
}

TEST(counter_selection, unmatched_entries_are_reported_as_written)
{
    const auto selection = counter_selection::parse("TX_BYTES,*Retrans*");

    EXPECT_THAT(selected(selection, k_thor2_counters), ElementsAre("tx_bytes"));
    EXPECT_THAT(selection.unmatched_entries(k_thor2_counters), ElementsAre("*Retrans*"));
}

TEST(counter_selection, defaults_report_no_unmatched_entries)
{
    const auto selection = counter_selection::parse("");

    EXPECT_THAT(selection.unmatched_entries(k_thor2_counters), IsEmpty());
}
