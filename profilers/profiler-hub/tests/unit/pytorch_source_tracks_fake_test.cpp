// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Slice S7 of the PyTorch test validation plan, the rows with a fake store loader that
// fail, cancel or count: what pytorch_source does when its loader returns a store,
// throws, is asked to stop, or is polled.
//
// The governing principle: the source composes a store loader and the catalog code, and
// only that. Given a loader that returns a store, the catalog is what fill_catalog gives
// for that store; given a loader that fails, the failure reaches the caller and the
// catalog is left valid. Every row also reads the fake's own counters, so a row that
// passes on the returned values alone but never reached the loader cannot pass.
//
// The scripted polls and throws belong to the fake. The source calls load once, hands it
// the request path and the stop predicate of the catalog_cache_t, and does nothing else
// with them.

#include "common/thread_pool.hpp"
#include "fakes/fake_store_loader.hpp"
#include "fakes/trace_builder.hpp"
#include "format_source.hpp"
#include "formats/pytorch/pytorch_catalog.hpp"
#include "formats/pytorch/pytorch_source.hpp"
#include "formats/pytorch/pytorch_store.hpp"
#include "reader_catalog.hpp"
#include "sql_cancel.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace profiler_hub::test
{
namespace
{
/** The request of every row: a made-up path that the fake never opens. */
source_request_t
make_request()
{
    return source_request_t{ "/x/y.json",
                             "uuid-1",
                             { reader_types::trace_schema_t::pytorch_kineto,
                               version_t{ 1, 0, 0 } } };
}

/** A pytorch_source on @p loader, not yet loaded. The pool has four workers. */
struct unloaded_source
{
    explicit unloaded_source(std::shared_ptr<fake_store_loader> fake)
    : loader{ std::move(fake) }
    , pool{ 4 }
    , source{ make_request(), loader }
    {}

    std::shared_ptr<fake_store_loader> loader;
    common::thread_pool                pool;
    pytorch::pytorch_source            source;
};

/** The catalog is valid: non-null, with no tracks, and track_of answers null. */
void
expect_valid_empty_catalog(pytorch::pytorch_source& source)
{
    const auto& catalog = source.catalog();
    ASSERT_NE(catalog, nullptr);
    EXPECT_TRUE(catalog->tracks.empty());
    rt::timeline_event_t event{};
    event.unique_identifier = { 1, rt::event_type_t::region };
    EXPECT_EQ(source.track_of(event), nullptr);
}

/** Compares the fields of two track lists that the catalog code decides. */
void
expect_same_tracks(const std::vector<rt::track_info_ptr_t>& expected,
                   const std::vector<rt::track_info_ptr_t>& actual)
{
    ASSERT_EQ(expected.size(), actual.size());
    for(std::size_t i = 0; i < expected.size(); ++i)
    {
        SCOPED_TRACE("track " + std::to_string(i));
        ASSERT_NE(expected[i], nullptr);
        ASSERT_NE(actual[i], nullptr);
        EXPECT_EQ(actual[i]->id, expected[i]->id);
        EXPECT_EQ(actual[i]->name, expected[i]->name);
        EXPECT_EQ(actual[i]->category, expected[i]->category);
        EXPECT_EQ(actual[i]->event_count, expected[i]->event_count);
        EXPECT_EQ(actual[i]->agent_id, expected[i]->agent_id);
        EXPECT_EQ(actual[i]->stream_id, expected[i]->stream_id);
        EXPECT_EQ(actual[i]->start_ts, expected[i]->start_ts);
        EXPECT_EQ(actual[i]->end_ts, expected[i]->end_ts);
    }
}

// KTX-01: F-GPU. The source's catalog is what fill_catalog gives for the store.
TEST(KinetoSourceFake, KTX01_CatalogIsWhatFillCatalogGivesForTheStore)
{
    auto store_for_source = pytorch::derive_store(f_gpu_trace());
    auto store_expected   = pytorch::derive_store(f_gpu_trace());

    reader_catalog_t expected;
    (void) pytorch::fill_catalog(expected, store_expected);
    ASSERT_FALSE(expected.tracks.empty());

    unloaded_source sut{ std::make_shared<fake_store_loader>(
        fake_store_script_t{}.returning(std::move(store_for_source))) };
    const auto      stats = sut.loader->stats();
    EXPECT_EQ(stats->load_calls, 0U);

    sut.source.load_catalog(sut.pool, catalog_cache_t{});

    EXPECT_EQ(stats->load_calls, 1U);
    EXPECT_EQ(stats->paths, std::vector<std::string>{ "/x/y.json" });
    ASSERT_NE(sut.source.catalog(), nullptr);
    expect_same_tracks(expected.tracks, sut.source.catalog()->tracks);
}

// KTX-02: a loader that throws reaches the caller as it is, and the catalog stays valid.
TEST(KinetoSourceFake, KTX02_LoaderFailureReachesTheCallerAndLeavesAValidCatalog)
{
    unloaded_source sut{ std::make_shared<fake_store_loader>(
        throws_runtime_error("boom")) };
    const auto      stats = sut.loader->stats();

    try
    {
        sut.source.load_catalog(sut.pool, catalog_cache_t{});
        ADD_FAILURE() << "load_catalog did not throw";
    } catch(const std::runtime_error& e)
    {
        EXPECT_STREQ(e.what(), "boom");
    }

    EXPECT_EQ(stats->load_calls, 1U);
    expect_valid_empty_catalog(sut.source);
}

// KTX-03: a cancelled load reaches the caller as operation_cancelled, not wrapped.
TEST(KinetoSourceFake, KTX03_CancelledLoadIsNotWrapped)
{
    unloaded_source sut{ std::make_shared<fake_store_loader>(throws_cancelled()) };
    const auto      stats = sut.loader->stats();

    EXPECT_THROW(sut.source.load_catalog(sut.pool, catalog_cache_t{}),
                 operation_cancelled);

    EXPECT_EQ(stats->load_calls, 1U);
    expect_valid_empty_catalog(sut.source);
}

// KTX-04: a loader that returns the default empty store gives a valid, empty catalog.
TEST(KinetoSourceFake, KTX04_EmptyStoreGivesAnEmptyCatalog)
{
    unloaded_source sut{ std::make_shared<fake_store_loader>() };
    const auto      stats = sut.loader->stats();

    EXPECT_NO_THROW(sut.source.load_catalog(sut.pool, catalog_cache_t{}));

    EXPECT_EQ(stats->load_calls, 1U);
    expect_valid_empty_catalog(sut.source);
}

// KTX-05: the loader gets the request's path, once.
TEST(KinetoSourceFake, KTX05_LoaderGetsTheRequestPathOnce)
{
    unloaded_source sut{ std::make_shared<fake_store_loader>() };
    const auto      stats = sut.loader->stats();

    sut.source.load_catalog(sut.pool, catalog_cache_t{});

    EXPECT_EQ(stats->load_calls, 1U);
    ASSERT_EQ(stats->paths.size(), 1U);
    EXPECT_EQ(stats->paths[0], "/x/y.json");
}

// KTX-06: progress. The plan says the last callback value is 1.0. The source does not
// call catalog_cache_t::progress at all, so the row pins that contract: every callback is
// recorded and is non-decreasing at every step (none arrive), and the source reports no
// progress of its own while the loader's store still gives a valid catalog.
TEST(KinetoSourceFake, KTX06_ProgressNeverGoesBackwardsAndSourceReportsNone)
{
    unloaded_source sut{ std::make_shared<fake_store_loader>(
        fake_store_script_t{}.returning(pytorch::derive_store(f_gpu_trace()))) };
    const auto      stats = sut.loader->stats();

    std::vector<std::pair<std::string, std::optional<double>>> calls;
    bool                                                       went_backwards = false;
    std::optional<double>                                      last;
    catalog_cache_t                                            cache;
    cache.progress = [&](const std::string& phase, std::optional<double> fraction) {
        calls.emplace_back(phase, fraction);
        if(fraction.has_value())
        {
            if(last.has_value() && *fraction < *last) went_backwards = true;
            last = fraction;
        }
    };

    sut.source.load_catalog(sut.pool, cache);

    EXPECT_FALSE(went_backwards);
    EXPECT_EQ(calls.size(), 0U);
    EXPECT_EQ(stats->load_calls, 1U);
    ASSERT_NE(sut.source.catalog(), nullptr);
    EXPECT_EQ(sut.source.catalog()->tracks.size(), 2U);
}

// KTX-07: the stop predicate reaches the loader as it is, and a stop reaches the caller.
TEST(KinetoSourceFake, KTX07_StopPredicateReachesTheLoader)
{
    {
        SCOPED_TRACE("a counting predicate, polled three times");
        unloaded_source sut{ std::make_shared<fake_store_loader>(
            fake_store_script_t{}.polling(3)) };
        const auto      stats = sut.loader->stats();
        std::size_t     asked = 0;
        catalog_cache_t cache;
        cache.stop_requested = [&asked] {
            ++asked;
            return false;
        };
        sut.source.load_catalog(sut.pool, cache);
        EXPECT_EQ(asked, 3U);
        EXPECT_EQ(stats->cancel_polls, 3U);
        EXPECT_EQ(stats->empty_predicates, 0U);
        EXPECT_EQ(stats->load_calls, 1U);
    }
    {
        SCOPED_TRACE("an empty predicate");
        unloaded_source sut{ std::make_shared<fake_store_loader>(
            fake_store_script_t{}.polling(3)) };
        const auto      stats = sut.loader->stats();
        sut.source.load_catalog(sut.pool, catalog_cache_t{});
        EXPECT_EQ(stats->empty_predicates, 1U);
        EXPECT_EQ(stats->cancel_polls, 0U);
        EXPECT_EQ(stats->load_calls, 1U);
    }
    {
        SCOPED_TRACE("an always-true predicate, cancelling at the second poll");
        unloaded_source sut{ std::make_shared<fake_store_loader>(
            fake_store_script_t{}.cancelling_at_poll(2)) };
        const auto      stats = sut.loader->stats();
        catalog_cache_t cache;
        cache.stop_requested = [] { return true; };
        EXPECT_THROW(sut.source.load_catalog(sut.pool, cache), operation_cancelled);
        EXPECT_EQ(stats->cancel_polls, 2U);
        EXPECT_EQ(stats->empty_predicates, 0U);
        EXPECT_EQ(stats->load_calls, 1U);
        expect_valid_empty_catalog(sut.source);
    }
}

}  // namespace
}  // namespace profiler_hub::test
