// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/core/transaction.hpp"

#include "writer/core/writer_state.hpp"

namespace profiler_hub::writer
{

transaction_t::transaction_t(writer_state_t& state)
: m_state{ state }
{
    m_state.storage().begin();
    m_state.strings().begin();
}

transaction_t::~transaction_t()
{
    if(m_committed) return;
    m_state.rollback_insert();
}

void
transaction_t::commit()
{
    m_state.storage().commit();
    m_state.strings().commit();
    m_committed = true;
}

}  // namespace profiler_hub::writer
