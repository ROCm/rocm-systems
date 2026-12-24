// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/core/transaction.hpp"

namespace profiler_hub::writer
{

transaction_t::transaction_t(storage_t& storage, string_cache_t& strings)
: m_storage{ storage }
, m_strings{ strings }
{
    m_storage.begin();
    m_strings.begin();
}

transaction_t::~transaction_t()
{
    if(m_committed) return;
    m_storage.rollback();
    m_strings.rollback();
}

void
transaction_t::commit()
{
    m_storage.commit();
    m_strings.commit();
    m_committed = true;
}

}  // namespace profiler_hub::writer
