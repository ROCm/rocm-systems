// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <profiler-hub/cpp/writer/storage_factory.hpp>

#include "writer/database/database.hpp"
#include "writer/interfaces/storage.hpp"
#include "writer/storage/build_storage.hpp"

#include <gmock/gmock.h>

#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Includes internal headers, so that the tests of an API version need only the public
// API.

namespace profiler_hub::writer::test
{

class mock_database_t : public database_t
{
public:
    MOCK_METHOD(void, exec, (const std::string&), (override));
    MOCK_METHOD(statement_id, prepare, (const std::string&), (override));
    MOCK_METHOD(void, backup_to, (const std::string&), (override));

    // gmock container matchers need a const_iterator, which std::span has only from
    // C++23, so run() hands the values on as a vector. The texts in them belong to the
    // caller: match them in the expectation, never keep them.
    MOCK_METHOD(void, run_row, (statement_id, std::vector<value_t>) );

    void run(statement_id statement, std::span<const value_t> values) override
    {
        run_row(statement, { values.begin(), values.end() });
    }
};

/** Builds the real storage on a mock database. Serves one writer. */
class mock_storage_factory_t : public storage_factory_t
{
public:
    [[nodiscard]] mock_database_t& database() noexcept { return m_database_ref; }

    [[nodiscard]] std::unique_ptr<storage_t> make(const std::string& path,
                                                  api_version        api) override
    {
        if(m_database == nullptr) throw std::logic_error("The factory is already used");
        return build_storage(path, api, std::move(m_database));
    }

private:
    std::unique_ptr<mock_database_t> m_database =
        std::make_unique<::testing::StrictMock<mock_database_t>>();
    mock_database_t& m_database_ref = *m_database;
};

/** A factory that does not deliver. */
class null_storage_factory_t : public storage_factory_t
{
public:
    [[nodiscard]] std::unique_ptr<storage_t> make(const std::string& /*path*/,
                                                  api_version /*api*/) override
    {
        return nullptr;
    }
};

}  // namespace profiler_hub::writer::test
