// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "backends/papi/tests/fixture_interface.hpp"
#include "backends/papi/tests/mock_wrapper.hpp"

#include "backends/papi/backend.hpp"
#include "services/cpu_hw_counter/papi_service.hpp"
#include "services/cpu_hw_counter/service_interface.hpp"
#include "services/cpu_hw_counter/types.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace rocprofsys::services::cpu_hw_counter::tests
{
namespace
{
using ::testing::_;
using ::testing::AllOf;
using ::testing::AnyNumber;
using ::testing::DoAll;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::InSequence;
using ::testing::IsNull;
using ::testing::Mock;
using ::testing::NotNull;
using ::testing::Return;
using ::testing::SetArgPointee;
using ::testing::StrEq;

namespace papi = backends::papi;
using papi::tests::k_conflict;
using papi::tests::k_failure;
using papi::tests::k_handle;
using papi::tests::k_no_component;
using papi::tests::k_ok;
using papi::tests::mock_component_info_t;
using papi::tests::mock_event_info_t;
using papi::tests::mock_wrapper;
using papi::tests::two_events;

using backend_t = papi::backend<mock_wrapper>;
using sut_t     = papi_service<mock_wrapper>;

constexpr int k_perf_event = 0;  // component indices
constexpr int k_net        = 1;
constexpr int k_uncore     = 2;

constexpr int k_ins_code      = mock_wrapper::k_preset_mask | 0x32;
constexpr int k_cyc_code      = mock_wrapper::k_preset_mask | 0x3b;
constexpr int k_cycles_code   = mock_wrapper::k_native_mask | 0x10;
constexpr int k_rejected_code = mock_wrapper::k_native_mask | 0x11;
constexpr int k_net_code      = mock_wrapper::k_native_mask | 0x20;
constexpr int k_uncore_code   = mock_wrapper::k_native_mask | 0x30;

constexpr long long k_base  = 100;   // counts when the thread registered
constexpr long long k_step  = 50;    // counts between two reads
constexpr long long k_pause = 1000;  // counts while collection was paused

constexpr const char* k_cycles     = "perf::CYCLES";
constexpr const char* k_rejected   = "perf::REJECTED";  // known, but never adds to a set
constexpr const char* k_net_rx     = "net:::eth0:rx";
constexpr const char* k_uncore_cpu = "perf_event_uncore:::cpu";  // an excluded component

counter_values
raw(long long first, long long second = 0)
{
    counter_values values = {};
    values.at(0)          = first;
    values.at(1)          = second;
    return values;
}

// Action of PAPI_read / PAPI_stop writing values.
auto
write(counter_values values)
{
    return [values](int /*event_set*/, long long* out) {
        std::ranges::copy(values, out);
        return k_ok;
    };
}

// What PAPI knows: two presets and two natives on perf_event, one native on net, one on
// perf_event_uncore (which is excluded).
struct fake_papi
{
    std::vector<mock_component_info_t> components = {
        { .name                = "perf_event",
          .disabled            = 0,
          .default_granularity = mock_wrapper::k_grn_thr },
        { .name = "net", .disabled = 0 },
        { .name = "perf_event_uncore", .disabled = 0 },
    };
    std::map<int, mock_event_info_t> infos = {
        { k_ins_code,
          { .symbol          = "PAPI_TOT_INS",
            .short_descr     = "Instr completed",
            .long_descr      = "Instructions completed",
            .component_index = k_perf_event } },
        { k_cyc_code,
          { .symbol          = "PAPI_TOT_CYC",
            .short_descr     = "Total cycles",
            .long_descr      = "Total cycles",
            .component_index = k_perf_event } },
        { k_cycles_code,
          { .symbol          = "perf::CYCLES",
            .long_descr      = "Cycles, counted by the kernel",
            .component_index = k_perf_event } },
        { k_rejected_code,
          { .symbol = "perf::REJECTED", .component_index = k_perf_event } },
        { k_net_code, { .symbol = "net:::eth0:rx", .component_index = k_net } },
        { k_uncore_code,
          { .symbol = "perf_event_uncore:::cpu", .component_index = k_uncore } },
    };
    std::vector<int>                presets = { k_ins_code, k_cyc_code };
    std::map<int, std::vector<int>> natives = {
        { k_perf_event, { k_cycles_code, k_rejected_code } },
        { k_net, { k_net_code } },
        { k_uncore, { k_uncore_code } },
    };

    static int next(const std::vector<int>& codes, int* code, int modifier)
    {
        if(modifier == mock_wrapper::k_enum_first)
        {
            *code = codes.front();
            return k_ok;
        }
        const auto found = std::ranges::find(codes, *code);
        if(modifier != mock_wrapper::k_enum_events || found == codes.end() ||
           std::next(found) == codes.end())
        {
            return mock_wrapper::k_enoevnt;  // also: no unit masks
        }
        *code = *std::next(found);
        return k_ok;
    }

    int code_of(const char* name) const
    {
        const auto found = std::ranges::find_if(infos, [name](const auto& entry) {
            return entry.second.symbol == std::string{ name };
        });
        return found == infos.end() ? 0 : found->first;
    }

    // Lookups, enumeration and throwaway sets on k_handle; every name but k_rejected
    // adds to a set. Every event is on perf_event as far as multiplexing goes.
    void install(papi::tests::gmock_api& api) const
    {
        EXPECT_CALL(api, num_components())
            .Times(AnyNumber())
            .WillRepeatedly(Return(static_cast<int>(components.size())));
        EXPECT_CALL(api, get_component_info(_))
            .Times(AnyNumber())
            .WillRepeatedly([this](int component) { return &components.at(component); });
        EXPECT_CALL(api, enum_event(_, _))
            .Times(AnyNumber())
            .WillRepeatedly([this](int* code, int modifier) {
                return next(presets, code, modifier);
            });
        EXPECT_CALL(api, enum_cmp_event(_, _, _))
            .Times(AnyNumber())
            .WillRepeatedly([this](int* code, int modifier, int component) {
                return next(natives.at(component), code, modifier);
            });
        EXPECT_CALL(api, get_event_info(_, _))
            .Times(AnyNumber())
            .WillRepeatedly([this](int code, mock_event_info_t* info) {
                *info = infos.at(code);
                return k_ok;
            });
        EXPECT_CALL(api, event_name_to_code(_, _))
            .Times(AnyNumber())
            .WillRepeatedly([this](const char* name, int* code) {
                *code = code_of(name);
                return *code == 0 ? mock_wrapper::k_enoevnt : k_ok;
            });
        EXPECT_CALL(api, get_event_component(_))
            .Times(AnyNumber())
            .WillRepeatedly(Return(k_perf_event));
        EXPECT_CALL(api, assign_eventset_component(k_handle, _))
            .Times(AnyNumber())
            .WillRepeatedly(Return(k_ok));
        EXPECT_CALL(api, set_multiplex(k_handle))
            .Times(AnyNumber())
            .WillRepeatedly(Return(k_ok));
        EXPECT_CALL(api, create_eventset(NotNull()))
            .Times(AnyNumber())
            .WillRepeatedly(DoAll(SetArgPointee<0>(k_handle), Return(k_ok)));
        EXPECT_CALL(api, add_named_event(k_handle, _))
            .Times(AnyNumber())
            .WillRepeatedly(Return(k_ok));
        EXPECT_CALL(api, add_named_event(k_handle, StrEq(k_rejected)))
            .Times(AnyNumber())
            .WillRepeatedly(Return(k_conflict));
        EXPECT_CALL(api, stop(k_handle, IsNull()))
            .Times(AnyNumber())
            .WillRepeatedly(Return(k_no_component));
        EXPECT_CALL(api, cleanup_eventset(k_handle))
            .Times(AnyNumber())
            .WillRepeatedly(Return(k_ok));
        EXPECT_CALL(api, destroy_eventset(NotNull()))
            .Times(AnyNumber())
            .WillRepeatedly(Return(k_ok));
        EXPECT_CALL(api, strerror(_))
            .Times(AnyNumber())
            .WillRepeatedly(Return("mock error"));
    }
};

class papi_service_fixture_interface : public papi::tests::fixture_interface
{
protected:
    void SetUp() override
    {
        fixture_interface::SetUp();
        EXPECT_CALL(api(), library_init(mock_wrapper::k_ver_current))
            .WillOnce(Return(mock_wrapper::k_ver_current));
        EXPECT_CALL(api(), thread_init(NotNull())).WillOnce(Return(k_ok));
        m_backend = std::make_unique<backend_t>();
        m_fake.install(api());
    }

    void TearDown() override
    {
        m_backend.reset();
        fixture_interface::TearDown();
    }

    [[nodiscard]] const backend_t& backend() const { return *m_backend; }

    // Ends the setup: from here on only calls the test expects are allowed.
    static void expect_only_what_follows() { Mock::VerifyAndClearExpectations(&api()); }

    // What register_thread() does in PAPI when the thread's first read sees raw.
    static void expect_register(counter_values first_read)
    {
        const InSequence sequence;
        EXPECT_CALL(api(), register_thread()).WillOnce(Return(k_ok));
        expect_create();
        expect_add(two_events());
        EXPECT_CALL(api(), start(k_handle)).WillOnce(Return(k_ok));
        EXPECT_CALL(api(), read(k_handle, NotNull())).WillOnce(write(first_read));
    }

    // What register_thread() does when the set is multiplexed on its first event's
    // component.
    static void expect_register_multiplexed(counter_values first_read)
    {
        const InSequence sequence;
        EXPECT_CALL(api(), register_thread()).WillOnce(Return(k_ok));
        EXPECT_CALL(api(), event_name_to_code(StrEq("PAPI_TOT_INS"), NotNull()))
            .WillOnce(DoAll(SetArgPointee<1>(k_ins_code), Return(k_ok)));
        EXPECT_CALL(api(), get_event_component(k_ins_code))
            .WillOnce(Return(k_perf_event));
        expect_create();
        EXPECT_CALL(api(), assign_eventset_component(k_handle, k_perf_event))
            .WillOnce(Return(k_ok));
        EXPECT_CALL(api(), set_multiplex(k_handle)).WillOnce(Return(k_ok));
        expect_add(two_events());
        EXPECT_CALL(api(), start(k_handle)).WillOnce(Return(k_ok));
        EXPECT_CALL(api(), read(k_handle, NotNull())).WillOnce(write(first_read));
    }

    // What the first read_process() does in PAPI, then reading first_read.
    static void expect_process_set_started(counter_values first_read)
    {
        const InSequence sequence;
        expect_create();
        expect_add({ k_net_rx });
        EXPECT_CALL(api(), start(k_handle)).WillOnce(Return(k_ok));
        EXPECT_CALL(api(), read(k_handle, NotNull())).WillOnce(write(first_read));
    }

    // What releasing the process-wide set does: it still runs.
    static void expect_process_set_released()
    {
        const InSequence sequence;
        EXPECT_CALL(api(), stop(k_handle, ::testing::IsNull())).WillOnce(Return(k_ok));
        EXPECT_CALL(api(), cleanup_eventset(k_handle)).WillOnce(Return(k_ok));
        EXPECT_CALL(api(), destroy_eventset(::testing::Pointee(k_handle)))
            .WillOnce(Return(k_ok));
    }

    // What unregister_thread() does in PAPI when the final counts are raw.
    static void expect_unregister(counter_values final_counts)
    {
        const InSequence sequence;
        EXPECT_CALL(api(), stop(k_handle, NotNull())).WillOnce(write(final_counts));
        expect_release();
        EXPECT_CALL(api(), unregister_thread()).WillOnce(Return(k_ok));
    }

private:
    fake_papi                  m_fake;
    std::unique_ptr<backend_t> m_backend;
};

using papi_service_test = papi_service_fixture_interface;

std::vector<std::string>
names_of(const std::vector<event_info>& events)
{
    std::vector<std::string> names;
    std::ranges::transform(events, std::back_inserter(names), &event_info::name);
    return names;
}

// ── Construction ────────────────────────────────────────────────────────────

TEST_F(papi_service_test, constructor_rejects_zero_threads_before_any_papi_call)
{
    expect_only_what_follows();

    EXPECT_THROW(sut_t(backend(), 0), std::invalid_argument);
}

TEST_F(papi_service_test,
       constructor_reserves_one_event_set_per_thread_plus_process_and_throwaway_sets)
{
    constexpr std::size_t k_threads = 2;
    constexpr int         k_sets    = static_cast<int>(k_threads) + 2;
    expect_only_what_follows();
    {
        const InSequence sequence;
        for(int handle = 0; handle < k_sets; ++handle)
        {
            expect_create(k_handle + handle);
        }
    }
    for(int handle = 0; handle < k_sets; ++handle)
    {
        expect_release(k_handle + handle);
    }

    const sut_t sut{ backend(), k_threads };
}

// ── probe ───────────────────────────────────────────────────────────────────

TEST_F(papi_service_test, probe_lists_events_of_counted_components_that_add_alone)
{
    const sut_t sut{ backend(), 1 };
    EXPECT_CALL(api(), add_named_event(_, StrEq(k_uncore_cpu))).Times(0);

    const auto events = sut.probe();

    EXPECT_THAT(names_of(events),
                ElementsAre("PAPI_TOT_INS", "PAPI_TOT_CYC", k_cycles, k_net_rx));
}

TEST_F(papi_service_test, probe_tells_scope_of_each_event)
{
    const sut_t sut{ backend(), 1 };

    const auto events = sut.probe();

    EXPECT_THAT(events, ElementsAre(Field(&event_info::scope, event_scope::thread),
                                    Field(&event_info::scope, event_scope::thread),
                                    Field(&event_info::scope, event_scope::thread),
                                    Field(&event_info::scope, event_scope::process)));
}

TEST_F(papi_service_test, probe_titles_events_by_short_description_or_name)
{
    const sut_t sut{ backend(), 1 };

    const auto events = sut.probe();

    ASSERT_EQ(events.size(), 4U);
    EXPECT_EQ(events[0].title, "Instr completed");
    EXPECT_EQ(events[0].description, "Instructions completed");
    EXPECT_EQ(events[2].title, k_cycles);
    EXPECT_EQ(events[2].description, "Cycles, counted by the kernel");
}

// ── configure ───────────────────────────────────────────────────────────────

TEST_F(papi_service_test, configure_describes_events_in_the_order_given)
{
    sut_t      sut{ backend(), 1 };
    const auto before = sut.events();

    sut.configure({ k_cycles, "PAPI_TOT_INS" });

    EXPECT_TRUE(before.empty());
    EXPECT_THAT(sut.events(), ElementsAre(Field(&event_info::name, k_cycles),
                                          Field(&event_info::title, "Instr completed")));
}

TEST_F(papi_service_test, configure_rejects_no_events_and_too_many)
{
    sut_t                          sut{ backend(), 1 };
    const std::vector<std::string> too_many(k_max_events + 1, "PAPI_TOT_INS");
    expect_only_what_follows();

    EXPECT_THROW(sut.configure({}), std::invalid_argument);
    EXPECT_THROW(sut.configure(too_many), std::invalid_argument);
}

TEST_F(papi_service_test, configure_names_each_repeated_event_once)
{
    sut_t sut{ backend(), 1 };
    expect_only_what_follows();

    try
    {
        sut.configure({ "PAPI_TOT_INS", "PAPI_TOT_CYC", "PAPI_TOT_INS", "PAPI_TOT_INS" });
        FAIL() << "expected std::invalid_argument";
    } catch(const std::invalid_argument& e)
    {
        EXPECT_STREQ(e.what(), "events listed more than once: PAPI_TOT_INS");
    }
}

TEST_F(papi_service_test, configure_names_every_event_that_cannot_be_counted_here)
{
    sut_t sut{ backend(), 1 };

    try
    {
        sut.configure({ "NOT_AN_EVENT", k_net_rx, "PAPI_TOT_INS", k_rejected });
        FAIL() << "expected std::invalid_argument";
    } catch(const std::invalid_argument& e)
    {
        EXPECT_STREQ(e.what(),
                     "events that cannot be counted here: NOT_AN_EVENT, perf::REJECTED");
    }
    EXPECT_TRUE(sut.events().empty());
    EXPECT_TRUE(sut.process_events().empty());
}

TEST_F(papi_service_test, configure_names_every_event_of_an_excluded_component)
{
    sut_t sut{ backend(), 1 };

    try
    {
        sut.configure({ "PAPI_TOT_INS", k_uncore_cpu });
        FAIL() << "expected std::invalid_argument";
    } catch(const std::invalid_argument& e)
    {
        EXPECT_STREQ(e.what(), "events of an excluded component: "
                               "perf_event_uncore:::cpu (perf_event_uncore)");
    }
    EXPECT_TRUE(sut.events().empty());
}

TEST_F(papi_service_test,
       configure_names_the_event_that_does_not_fit_together_with_the_rest)
{
    sut_t sut{ backend(), 1 };
    EXPECT_CALL(api(), add_named_event(k_handle, StrEq("PAPI_TOT_CYC")))
        .WillOnce(Return(k_ok))  // alone
        .WillOnce(Return(k_conflict));

    try
    {
        sut.configure(two_events());
        FAIL() << "expected std::invalid_argument";
    } catch(const std::invalid_argument& e)
    {
        EXPECT_STREQ(e.what(), "event 'PAPI_TOT_CYC' cannot be counted together with "
                               "PAPI_TOT_INS: mock error");
    }
    EXPECT_TRUE(sut.events().empty());
}

TEST_F(papi_service_test, configure_routes_events_by_component)
{
    sut_t sut{ backend(), 1 };

    sut.configure({ "PAPI_TOT_INS", k_net_rx, k_cycles });

    EXPECT_THAT(sut.events(),
                ElementsAre(AllOf(Field(&event_info::name, "PAPI_TOT_INS"),
                                  Field(&event_info::scope, event_scope::thread)),
                            AllOf(Field(&event_info::name, k_cycles),
                                  Field(&event_info::scope, event_scope::thread))));
    EXPECT_THAT(sut.process_events(),
                ElementsAre(AllOf(Field(&event_info::name, k_net_rx),
                                  Field(&event_info::scope, event_scope::process))));
}

TEST_F(papi_service_test, configure_again_replaces_both_event_lists)
{
    sut_t sut{ backend(), 1 };
    sut.configure({ "PAPI_TOT_INS", k_net_rx });

    sut.configure({ k_cycles });

    EXPECT_THAT(names_of(sut.events()), ElementsAre(k_cycles));
    EXPECT_TRUE(sut.process_events().empty());
}

TEST_F(papi_service_test, configure_checks_each_scope_in_its_own_multiplexing_mode)
{
    sut_t sut{ backend(), 1, multiplexing::on };
    EXPECT_CALL(api(), set_multiplex(k_handle)).Times(1).WillOnce(Return(k_ok));

    sut.configure({ "PAPI_TOT_INS", k_net_rx });

    // Once for the per-thread set; the process-wide set is never multiplexed.
    EXPECT_EQ(sut.events().size(), 1U);
    EXPECT_EQ(sut.process_events().size(), 1U);
}

TEST_F(papi_service_test, configure_after_a_thread_registered_throws_logic_error)
{
    sut_t sut{ backend(), 1 };
    sut.configure(two_events());
    expect_only_what_follows();
    expect_register(raw(k_base));
    expect_unregister(raw(k_base));
    const auto handle = sut.register_thread();

    EXPECT_THROW(sut.configure(two_events()), std::logic_error);

    static_cast<void>(sut.unregister_thread(handle));
}

// ── start / register before configure ───────────────────────────────────────

TEST_F(papi_service_test, start_and_register_before_configure_throw_logic_error)
{
    sut_t sut{ backend(), 1 };
    expect_only_what_follows();

    EXPECT_THROW(sut.start(), std::logic_error);
    EXPECT_THROW(static_cast<void>(sut.register_thread()), std::logic_error);
}

TEST_F(papi_service_test, register_without_a_per_thread_event_throws_logic_error)
{
    sut_t sut{ backend(), 1 };
    sut.configure({ k_net_rx });
    expect_only_what_follows();

    EXPECT_TRUE(sut.events().empty());
    EXPECT_THROW(static_cast<void>(sut.register_thread()), std::logic_error);
    EXPECT_NO_THROW(sut.start());
}

// ── register_thread / unregister_thread ─────────────────────────────────────

TEST_F(papi_service_test, register_and_unregister_follow_papi_order)
{
    sut_t sut{ backend(), 1 };
    sut.configure(two_events());
    sut.start();
    expect_only_what_follows();
    {
        const InSequence sequence;
        expect_register(raw(k_base, k_base));
        expect_unregister(raw(k_base + k_step, k_base + 2 * k_step));
    }

    const auto handle = sut.register_thread();
    const auto counts = sut.unregister_thread(handle);

    EXPECT_EQ(counts.at(0), k_step);
    EXPECT_EQ(counts.at(1), 2 * k_step);
}

TEST_F(papi_service_test, register_multiplexes_the_threads_set_when_asked)
{
    sut_t sut{ backend(), 1, multiplexing::on };
    sut.configure(two_events());
    expect_only_what_follows();
    expect_register_multiplexed(raw(k_base));
    expect_unregister(raw(k_base));

    const auto handle = sut.register_thread();

    static_cast<void>(sut.unregister_thread(handle));
}

TEST_F(papi_service_test, register_twice_from_one_thread_throws_runtime_error)
{
    sut_t sut{ backend(), 2 };
    sut.configure(two_events());
    expect_only_what_follows();
    expect_register(raw(k_base));
    expect_unregister(raw(k_base));
    const auto handle = sut.register_thread();

    EXPECT_THROW(static_cast<void>(sut.register_thread()), std::runtime_error);

    static_cast<void>(sut.unregister_thread(handle));
}

TEST_F(papi_service_test, register_beyond_max_threads_throws_runtime_error)
{
    sut_t sut{ backend(), 1 };
    sut.configure(two_events());
    expect_only_what_follows();
    expect_register(raw(k_base));
    expect_unregister(raw(k_base));
    const auto handle = sut.register_thread();

    auto other = std::async(std::launch::async, [&sut] { return sut.register_thread(); });

    EXPECT_THROW(static_cast<void>(other.get()), std::runtime_error);
    static_cast<void>(sut.unregister_thread(handle));
}

TEST_F(papi_service_test,
       register_failure_releases_the_set_unregisters_and_frees_the_slot)
{
    sut_t sut{ backend(), 1 };
    sut.configure(two_events());
    expect_only_what_follows();
    {
        const InSequence sequence;
        EXPECT_CALL(api(), register_thread()).WillOnce(Return(k_ok));
        expect_create();
        expect_add(two_events());
        EXPECT_CALL(api(), start(k_handle)).WillOnce(Return(k_failure));
        expect_strerror(k_failure);
        expect_release();
        EXPECT_CALL(api(), unregister_thread()).WillOnce(Return(k_ok));
        expect_register(raw(k_base));
        expect_unregister(raw(k_base));
    }

    EXPECT_THROW(static_cast<void>(sut.register_thread()), std::runtime_error);
    const auto handle = sut.register_thread();

    static_cast<void>(sut.unregister_thread(handle));
}

TEST_F(papi_service_test, unregister_with_a_handle_no_thread_holds_throws_logic_error)
{
    sut_t sut{ backend(), 1 };
    sut.configure(two_events());
    expect_only_what_follows();

    EXPECT_THROW(static_cast<void>(sut.unregister_thread(counting_handle{ 0 })),
                 std::logic_error);
    EXPECT_THROW(static_cast<void>(sut.unregister_thread(counting_handle{ 1 })),
                 std::logic_error);
}

TEST_F(papi_service_test, unregister_failure_still_releases_the_thread)
{
    sut_t sut{ backend(), 1 };
    sut.configure(two_events());
    expect_only_what_follows();
    {
        const InSequence sequence;
        expect_register(raw(k_base));
        EXPECT_CALL(api(), stop(k_handle, NotNull())).WillOnce(Return(k_failure));
        expect_strerror(k_failure);
        expect_release();
        EXPECT_CALL(api(), unregister_thread()).WillOnce(Return(k_ok));
        expect_register(raw(k_base));
        expect_unregister(raw(k_base));
    }
    const auto handle = sut.register_thread();

    EXPECT_THROW(static_cast<void>(sut.unregister_thread(handle)), std::runtime_error);
    const auto again = sut.register_thread();

    static_cast<void>(sut.unregister_thread(again));
}

TEST_F(papi_service_test, unregister_while_stopped_returns_the_last_counts)
{
    sut_t sut{ backend(), 1 };
    sut.configure(two_events());
    sut.start();
    expect_only_what_follows();
    {
        const InSequence sequence;
        expect_register(raw(k_base));
        EXPECT_CALL(api(), read(k_handle, NotNull()))
            .WillOnce(write(raw(k_base + k_step)));
        expect_unregister(raw(k_base + k_step + k_pause));
    }
    const auto     handle = sut.register_thread();
    counter_values values = {};
    static_cast<void>(sut.read(handle, values));
    sut.stop();

    const auto counts = sut.unregister_thread(handle);

    EXPECT_EQ(counts.at(0), k_step);
}

// ── read ────────────────────────────────────────────────────────────────────

TEST_F(papi_service_test, read_returns_false_without_papi_call_unless_running)
{
    sut_t sut{ backend(), 1 };
    sut.configure(two_events());
    expect_only_what_follows();
    expect_register(raw(k_base));
    expect_unregister(raw(k_base));
    const auto     handle = sut.register_thread();
    counter_values values = {};

    const bool before_start = sut.read(handle, values);
    sut.start();
    sut.pause();
    const bool while_paused = sut.read(handle, values);
    sut.stop();
    const bool after_stop = sut.read(handle, values);

    EXPECT_FALSE(before_start);
    EXPECT_FALSE(while_paused);
    EXPECT_FALSE(after_stop);
    static_cast<void>(sut.unregister_thread(handle));
}

TEST_F(papi_service_test, read_returns_false_when_papi_read_fails)
{
    sut_t sut{ backend(), 1 };
    sut.configure(two_events());
    sut.start();
    expect_only_what_follows();
    {
        const InSequence sequence;
        expect_register(raw(k_base));
        EXPECT_CALL(api(), read(k_handle, NotNull())).WillOnce(Return(k_failure));
        expect_unregister(raw(k_base));
    }
    const auto     handle = sut.register_thread();
    counter_values values = {};

    const bool is_read = sut.read(handle, values);

    EXPECT_FALSE(is_read);
    static_cast<void>(sut.unregister_thread(handle));
}

TEST_F(papi_service_test, read_counts_since_registration_and_leaves_out_pauses)
{
    sut_t sut{ backend(), 1 };
    sut.configure(two_events());
    sut.start();
    expect_only_what_follows();
    {
        const InSequence sequence;
        expect_register(raw(k_base));
        EXPECT_CALL(api(), read(k_handle, NotNull()))
            .WillOnce(write(raw(k_base + k_step)))
            .WillOnce(write(raw(k_base + k_step + k_pause)))
            .WillOnce(write(raw(k_base + 2 * k_step + k_pause)));
        expect_unregister(raw(k_base + 3 * k_step + k_pause));
    }
    const auto     handle = sut.register_thread();
    counter_values values = {};

    static_cast<void>(sut.read(handle, values));
    const auto running = values.at(0);
    sut.pause();
    sut.resume();
    static_cast<void>(sut.read(handle, values));
    const auto resumed = values.at(0);
    static_cast<void>(sut.read(handle, values));
    const auto later        = values.at(0);
    const auto final_counts = sut.unregister_thread(handle);

    EXPECT_EQ(running, k_step);
    EXPECT_EQ(resumed, k_step);
    EXPECT_EQ(later, 2 * k_step);
    EXPECT_EQ(final_counts.at(0), 3 * k_step);
}

TEST_F(papi_service_test, registered_while_stopped_counts_from_the_first_running_read)
{
    sut_t sut{ backend(), 1 };
    sut.configure(two_events());
    expect_only_what_follows();
    {
        const InSequence sequence;
        expect_register(raw(k_base));
        EXPECT_CALL(api(), read(k_handle, NotNull()))
            .WillOnce(write(raw(k_base + k_pause)))
            .WillOnce(write(raw(k_base + k_pause + k_step)));
        expect_unregister(raw(k_base + k_pause + k_step));
    }
    const auto     handle = sut.register_thread();
    counter_values values = {};
    sut.start();

    static_cast<void>(sut.read(handle, values));
    const auto first = values.at(0);
    static_cast<void>(sut.read(handle, values));
    const auto second = values.at(0);

    EXPECT_EQ(first, 0);
    EXPECT_EQ(second, k_step);
    static_cast<void>(sut.unregister_thread(handle));
}

// ── read_process ────────────────────────────────────────────────────────────

TEST_F(papi_service_test, read_process_returns_false_without_papi_call_unless_running)
{
    sut_t sut{ backend(), 1 };
    sut.configure({ k_net_rx });
    expect_only_what_follows();
    counter_values values = {};

    const bool before_start = sut.read_process(values);
    sut.start();
    sut.pause();
    const bool while_paused = sut.read_process(values);
    sut.stop();
    const bool after_stop = sut.read_process(values);

    EXPECT_FALSE(before_start);
    EXPECT_FALSE(while_paused);
    EXPECT_FALSE(after_stop);
}

TEST_F(papi_service_test, read_process_returns_false_when_there_are_no_process_events)
{
    sut_t sut{ backend(), 1 };
    sut.configure(two_events());
    sut.start();
    expect_only_what_follows();
    counter_values values = {};

    const bool is_read = sut.read_process(values);

    EXPECT_FALSE(is_read);
    EXPECT_TRUE(sut.process_events().empty());
}

TEST_F(papi_service_test, read_process_creates_the_set_on_first_read_and_counts_from_zero)
{
    sut_t sut{ backend(), 1 };
    sut.configure({ k_net_rx });
    sut.start();
    expect_only_what_follows();
    {
        const InSequence sequence;
        expect_process_set_started(raw(k_step));
        EXPECT_CALL(api(), read(k_handle, NotNull())).WillOnce(write(raw(3 * k_step)));
        expect_process_set_released();
    }
    counter_values values = {};

    const bool is_first_read = sut.read_process(values);
    const auto first         = values.at(0);
    const bool is_second     = sut.read_process(values);
    const auto second        = values.at(0);

    EXPECT_TRUE(is_first_read);
    EXPECT_TRUE(is_second);
    EXPECT_EQ(first, k_step);
    EXPECT_EQ(second, 3 * k_step);
}

TEST_F(papi_service_test, read_process_leaves_out_pauses)
{
    sut_t sut{ backend(), 1 };
    sut.configure({ k_net_rx });
    sut.start();
    expect_only_what_follows();
    {
        const InSequence sequence;
        expect_process_set_started(raw(k_step));
        EXPECT_CALL(api(), read(k_handle, NotNull()))
            .WillOnce(write(raw(k_step + k_pause)));
        expect_process_set_released();
    }
    counter_values values = {};

    static_cast<void>(sut.read_process(values));
    sut.pause();
    sut.resume();
    static_cast<void>(sut.read_process(values));

    EXPECT_EQ(values.at(0), k_step);
}

TEST_F(papi_service_test, read_process_returns_false_when_papi_read_fails)
{
    sut_t sut{ backend(), 1 };
    sut.configure({ k_net_rx });
    sut.start();
    expect_only_what_follows();
    {
        const InSequence sequence;
        expect_create();
        expect_add({ k_net_rx });
        EXPECT_CALL(api(), start(k_handle)).WillOnce(Return(k_ok));
        EXPECT_CALL(api(), read(k_handle, NotNull())).WillOnce(Return(k_failure));
        expect_process_set_released();
    }
    counter_values values = {};

    const bool is_read = sut.read_process(values);

    EXPECT_FALSE(is_read);
}

TEST_F(papi_service_test,
       read_process_reports_a_failure_to_create_once_and_then_fails_at_once)
{
    sut_t sut{ backend(), 1 };
    sut.configure({ k_net_rx });
    sut.start();
    expect_only_what_follows();
    // One attempt only: a second create_eventset() would be an unexpected call.
    EXPECT_CALL(api(), create_eventset(NotNull())).WillOnce(Return(k_failure));
    expect_strerror(k_failure);
    counter_values values = {};

    const bool is_first  = sut.read_process(values);
    const bool is_second = sut.read_process(values);

    EXPECT_FALSE(is_first);
    EXPECT_FALSE(is_second);
}

TEST_F(papi_service_test, configure_after_process_counting_began_throws_logic_error)
{
    sut_t sut{ backend(), 1 };
    sut.configure({ k_net_rx });
    sut.start();
    expect_only_what_follows();
    {
        const InSequence sequence;
        expect_process_set_started(raw(k_step));
        expect_process_set_released();
    }
    counter_values values = {};
    static_cast<void>(sut.read_process(values));

    EXPECT_THROW(sut.configure(two_events()), std::logic_error);
}

// ── destruction ─────────────────────────────────────────────────────────────

TEST_F(papi_service_test, destructor_releases_threads_that_never_unregistered)
{
    {
        sut_t sut{ backend(), 1 };
        sut.configure(two_events());
        expect_only_what_follows();
        {
            const InSequence sequence;
            expect_register(raw(k_base));
            expect_release();
            EXPECT_CALL(api(), unregister_thread()).WillOnce(Return(k_ok));
        }

        static_cast<void>(sut.register_thread());
    }
}

}  // namespace
}  // namespace rocprofsys::services::cpu_hw_counter::tests
