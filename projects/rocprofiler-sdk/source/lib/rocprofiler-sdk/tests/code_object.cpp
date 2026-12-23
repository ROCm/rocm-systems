// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "lib/rocprofiler-sdk/code_object/code_object.hpp"
#include "lib/rocprofiler-sdk/code_object/hsa/code_object.hpp"
#include "lib/rocprofiler-sdk/code_object/hsa/kernel_symbol.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace
{
namespace hsa         = rocprofiler::code_object::hsa;
namespace code_object = rocprofiler::code_object;

using context_t        = rocprofiler::context::context;
using publication_t    = std::pair<uint64_t, const context_t*>;
using publications_t   = std::vector<publication_t>;
using executable_ids_t = std::vector<uint64_t>;

auto
make_code_object(uint64_t executable, uint64_t loaded_code_object, uint64_t id)
{
    auto object                      = std::make_unique<hsa::code_object>();
    object->hsa_executable           = hsa_executable_t{executable};
    object->hsa_code_object          = hsa_loaded_code_object_t{loaded_code_object};
    object->rocp_data.code_object_id = id;
    return object;
}

publications_t
publish(code_object::code_object_registry& registry, std::initializer_list<const context_t*> ctxs)
{
    auto contexts = rocprofiler::context::context_array_t{};
    for(const auto* ctx : ctxs)
        contexts.emplace_back(ctx);

    auto published = publications_t{};
    code_object::publish_code_objects(
        registry, contexts, [&published](hsa::code_object* object, const context_t* ctx) {
            published.emplace_back(object->rocp_data.code_object_id, ctx);
        });
    return published;
}

executable_ids_t
executable_ids(const code_object::code_object_registry& registry, uint64_t executable)
{
    auto ids = executable_ids_t{};
    for(const auto* object : registry.executables.at(executable))
        ids.emplace_back(object->rocp_data.code_object_id);
    return ids;
}

TEST(code_object, registry_indexes_objects_by_executable)
{
    auto registry = code_object::code_object_registry{};

    EXPECT_TRUE(code_object::add_executable(registry, hsa_executable_t{10}));
    EXPECT_FALSE(code_object::add_executable(registry, hsa_executable_t{10}));
    EXPECT_TRUE(code_object::add_executable(registry, hsa_executable_t{20}));

    code_object::add_code_object(registry, make_code_object(10, 100, 1));
    code_object::add_code_object(registry, make_code_object(20, 200, 2));
    code_object::add_code_object(registry, make_code_object(10, 101, 3));

    EXPECT_EQ(executable_ids(registry, 10), (executable_ids_t{1, 3}));
    EXPECT_EQ(executable_ids(registry, 20), (executable_ids_t{2}));

    const auto* found = code_object::find_code_object(
        registry, hsa_executable_t{10}, hsa_loaded_code_object_t{101});
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->rocp_data.code_object_id, 3);
    EXPECT_EQ(code_object::find_code_object(
                  registry, hsa_executable_t{20}, hsa_loaded_code_object_t{101}),
              nullptr);
    EXPECT_EQ(code_object::find_code_object(
                  registry, hsa_executable_t{30}, hsa_loaded_code_object_t{100}),
              nullptr);

    code_object::remove_executable(registry, hsa_executable_t{10});
    ASSERT_EQ(registry.objects.size(), 1);
    EXPECT_EQ(registry.objects.front()->rocp_data.code_object_id, 2);
    EXPECT_EQ(registry.executables.count(10), 0);
    EXPECT_EQ(code_object::find_code_object(
                  registry, hsa_executable_t{10}, hsa_loaded_code_object_t{100}),
              nullptr);
    EXPECT_TRUE(code_object::add_executable(registry, hsa_executable_t{10}));

    code_object::remove_executable(registry, hsa_executable_t{40});
    EXPECT_EQ(registry.objects.size(), 1);
}

TEST(code_object, publish_visits_each_object_once_per_context)
{
    auto registry = code_object::code_object_registry{};
    auto first    = context_t{};
    auto second   = context_t{};
    auto third    = context_t{};

    EXPECT_TRUE(publish(registry, {&first}).empty());

    code_object::add_code_object(registry, make_code_object(10, 100, 1));
    code_object::add_code_object(registry, make_code_object(10, 101, 2));
    EXPECT_TRUE(publish(registry, {}).empty());
    EXPECT_EQ(publish(registry, {&first}), (publications_t{{1, &first}, {2, &first}}));

    // A context that stays active is offered only objects loaded since the previous call.
    code_object::add_code_object(registry, make_code_object(20, 200, 3));
    EXPECT_EQ(publish(registry, {&first}), (publications_t{{3, &first}}));
    EXPECT_TRUE(publish(registry, {&first}).empty());

    // A newly active context is offered every live object, in load order.
    EXPECT_EQ(publish(registry, {&first, &second}),
              (publications_t{{1, &second}, {2, &second}, {3, &second}}));

    // Objects stay in load order, and contexts in the order they were passed for each object.
    code_object::add_code_object(registry, make_code_object(30, 300, 4));
    EXPECT_EQ(publish(registry, {&first, &second, &third}),
              (publications_t{
                  {1, &third}, {2, &third}, {3, &third}, {4, &first}, {4, &second}, {4, &third}}));

    // A context that was inactive while objects loaded is offered them once it is active again.
    code_object::add_code_object(registry, make_code_object(40, 400, 5));
    EXPECT_EQ(publish(registry, {&first}), (publications_t{{5, &first}}));
    EXPECT_EQ(publish(registry, {&second, &first}), (publications_t{{5, &second}}));
}

TEST(code_object, publish_skips_destroyed_objects)
{
    auto registry = code_object::code_object_registry{};
    auto first    = context_t{};
    auto second   = context_t{};

    code_object::add_code_object(registry, make_code_object(10, 100, 1));
    code_object::add_code_object(registry, make_code_object(20, 200, 2));
    code_object::add_code_object(registry, make_code_object(10, 101, 3));
    EXPECT_EQ(publish(registry, {&first}), (publications_t{{1, &first}, {2, &first}, {3, &first}}));

    code_object::remove_executable(registry, hsa_executable_t{10});
    code_object::add_code_object(registry, make_code_object(30, 300, 4));
    EXPECT_EQ(publish(registry, {&first, &second}),
              (publications_t{{2, &second}, {4, &first}, {4, &second}}));

    // Destroying the newest object does not let a later object slip past a context.
    code_object::remove_executable(registry, hsa_executable_t{30});
    code_object::add_code_object(registry, make_code_object(40, 400, 5));
    EXPECT_EQ(publish(registry, {&first, &second}), (publications_t{{5, &first}, {5, &second}}));
}

template <typename Tp>
class code_object_notifications : public ::testing::Test
{};

using notification_types = ::testing::Types<hsa::code_object, hsa::kernel_symbol>;
TYPED_TEST_SUITE(code_object_notifications, notification_types);

TYPED_TEST(code_object_notifications, per_context)
{
    auto first  = rocprofiler::context::context{};
    auto second = rocprofiler::context::context{};
    auto object = TypeParam{};

    auto notify = [](auto& notified, const auto* ctx) {
        return notified.wlock([ctx](auto& contexts) { return contexts.emplace(ctx).second; });
    };

    EXPECT_TRUE(notify(object.beg_notified, &first));
    EXPECT_FALSE(notify(object.beg_notified, &first));
    EXPECT_TRUE(notify(object.beg_notified, &second));
    EXPECT_FALSE(notify(object.beg_notified, &second));

    EXPECT_TRUE(notify(object.end_notified, &first));
    EXPECT_FALSE(notify(object.end_notified, &first));
    EXPECT_TRUE(notify(object.end_notified, &second));
    EXPECT_FALSE(notify(object.end_notified, &second));
}

TYPED_TEST(code_object_notifications, move_preserves_context_state)
{
    auto first  = rocprofiler::context::context{};
    auto second = rocprofiler::context::context{};
    auto source = TypeParam{};

    source.beg_notified.wlock([&](auto& contexts) {
        contexts.emplace(&first);
        contexts.emplace(&second);
    });
    source.end_notified.wlock([&](auto& contexts) { contexts.emplace(&first); });
    source.user_data.wlock([&](auto& data) {
        data[&first].value  = 11;
        data[&second].value = 22;
    });

    auto check_state = [&](const auto& object) {
        object.beg_notified.rlock([&](const auto& contexts) {
            EXPECT_EQ(contexts.size(), 2);
            EXPECT_EQ(contexts.count(&first), 1);
            EXPECT_EQ(contexts.count(&second), 1);
        });
        object.end_notified.rlock([&](const auto& contexts) {
            EXPECT_EQ(contexts.size(), 1);
            EXPECT_EQ(contexts.count(&first), 1);
            EXPECT_EQ(contexts.count(&second), 0);
        });
        object.user_data.rlock([&](const auto& data) {
            EXPECT_EQ(data.at(&first).value, 11);
            EXPECT_EQ(data.at(&second).value, 22);
        });
    };

    auto constructed = TypeParam{std::move(source)};
    check_state(constructed);

    auto assigned = TypeParam{};
    assigned.end_notified.wlock([&](auto& contexts) { contexts.emplace(&second); });
    assigned = std::move(constructed);
    check_state(assigned);
}

TEST(code_object_notifications, move_preserves_unload_recipients)
{
    auto first  = rocprofiler::context::context{};
    auto second = rocprofiler::context::context{};
    auto source = hsa::code_object{};
    source.contexts.emplace_back(&first);
    source.contexts.emplace_back(&second);

    auto constructed = hsa::code_object{std::move(source)};
    ASSERT_EQ(constructed.contexts.size(), 2);
    EXPECT_EQ(constructed.contexts.at(0), &first);
    EXPECT_EQ(constructed.contexts.at(1), &second);

    auto assigned = hsa::code_object{};
    assigned      = std::move(constructed);
    ASSERT_EQ(assigned.contexts.size(), 2);
    EXPECT_EQ(assigned.contexts.at(0), &first);
    EXPECT_EQ(assigned.contexts.at(1), &second);
}
}  // namespace
