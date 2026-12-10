#pragma once

#include <type_traits>

#include "nccl_device/impl/gin_barrier__funcs.h"

namespace RcclUnitTesting {

template <typename Session, typename = void>
struct HasGinPhaseBarrier : std::false_type {};

template <typename Session>
struct HasGinPhaseBarrier<Session, std::void_t<decltype(&Session::template syncPhase<true>)>> : std::true_type {};

static_assert(HasGinPhaseBarrier<ncclGinBarrierSession_internal<ncclCoopThread>>::value ==
                  static_cast<bool>(NCCL_GIN_EFA_GDA_ENABLE),
              "the phase barrier must be available exactly when EFA GDA is enabled");

#if NCCL_GIN_EFA_GDA_ENABLE
static_assert(ncclGinBarrierPhaseBit == 63, "the EFA phase bit must remain available");
#elif defined(ncclGinBarrierPhaseBit)
#error "the EFA phase bit must not be defined when EFA GDA is disabled"
#endif

}
