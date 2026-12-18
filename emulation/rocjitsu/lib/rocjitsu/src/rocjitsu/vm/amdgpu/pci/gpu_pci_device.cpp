// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/gpu_pci_device.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/stats/statistics.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/hsa_clock.h"
#include "rocjitsu/vm/amdgpu/pci/at_hub_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/block_model_registry.h"
#include "rocjitsu/vm/amdgpu/pci/graphics_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/hqd_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/interrupt_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/ip_discovery.h"
#include "rocjitsu/vm/amdgpu/pci/ip_discovery_profile.h"
#include "rocjitsu/vm/amdgpu/pci/memory_hub_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/mes_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/mmio_registers.h"
#include "rocjitsu/vm/amdgpu/pci/nbif_hdp_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/pci_boot_firmware.h"
#include "rocjitsu/vm/amdgpu/pci/sdma_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/sdma_user_queue_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/smu_block_model.h"
#include "rocjitsu/vm/amdgpu/sdma_queue_binding_factory.h"
#include "rocjitsu/vm/soc.h"
#include "simdojo/sim/simulation.h"
#include "util/log.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>

namespace rocjitsu {
namespace {

bool is_supported_width(std::size_t width) {
  return width == 1 || width == 2 || width == 4 || width == 8;
}

bool is_power_of_two(uint64_t value) { return value != 0 && (value & (value - 1)) == 0; }

simdojo::Tick add_ticks_saturated(simdojo::Tick now, simdojo::Tick delay) {
  return delay > simdojo::kMaxTick - now ? simdojo::kMaxTick : now + delay;
}

/// @brief Address bits carried by the low index register.
///
/// @details Its top bit is the flag the driver sets to say it is addressing
/// memory rather than a register, so the address continues in the high register
/// from bit 31 rather than bit 32.
constexpr uint32_t kIndirectLowMask = 0x7fffffff;
/// @brief MM_INDEX bit selecting the memory space rather than the register space.
constexpr uint32_t kIndirectMemorySelect = 0x80000000;

/// @brief Address bit at which the high index register begins.
constexpr unsigned kIndirectHighShift = 31;

/// @brief Instantiate one model per block at instance zero.
/// @details The SDMA model owns both engines and validates the discovered
/// register segments before claiming the second engine's registers.
constexpr uint8_t kModelledInstance = 0;

/// @brief GFX CP end-of-pipe interrupt identifiers consumed by KFD.
constexpr uint8_t kGraphicsInterruptClient = 0x14;
constexpr uint8_t kCpEndOfPipeSource = 181;
constexpr uint8_t kUtcl2InterruptClient = 0x1b;
constexpr uint8_t kUtcl2VmFaultSource = 0;

} // namespace

GpuPciDevice::GpuPciDevice(std::string name, const GpuPciDeviceSpec &spec, BarAccessTrace *trace,
                           SoC *soc)
    : simdojo::PciDevice(std::move(name), spec.id), spec_(spec), trace_(trace), soc_(soc),
      blocks_(spec_.discovery),
      block_profile_(pci_block_profile(blocks_.find(IpHardwareId::Gc, kModelledInstance))),
      registers_(this->name(), 0) {
  hqd_retry_event_.set_handler([this](simdojo::Tick now, simdojo::Message *) {
    hqd_retry_scheduled_.store(false);
    const auto frontend = acquire_frontend_operation();
    if (frontend && hqd_ && hqd_->retry_dequeues() && now != simdojo::kMaxTick &&
        !hqd_retry_scheduled_.exchange(true)) {
      schedule_event(&hqd_retry_event_, add_ticks_saturated(now, kMaximumDoorbellRetryBackoff));
    }
  });
  doorbell_event_.set_handler(
      [this](simdojo::Tick now, simdojo::Message *) { drain_doorbell_inbox(now); });
  doorbell_retry_event_.set_handler(
      [this](simdojo::Tick now, simdojo::Message *) { drain_doorbell_retry_inbox(now); });
  if (spec_.vram_bytes == 0) {
    // A device with no memory has nothing to present; an aperture cannot stand
    // in for a capacity that was never described.
    util::Logger::warn(std::format("{}: no video memory was configured", this->name()));
    return;
  }
  // A BAR is a power-of-two window by definition; anything else is refused here
  // rather than deeper in a transport that would reject it less clearly.
  for (const auto &[what, size] : {std::pair{"video memory", spec_.vram_aperture_bytes},
                                   std::pair{"doorbell", spec_.doorbell_aperture_bytes},
                                   std::pair{"register", spec_.register_aperture_bytes}}) {
    if (!is_power_of_two(size)) {
      util::Logger::warn(std::format("{}: the {} aperture is {} bytes, which is not a power of two",
                                     this->name(), what, size));
      return;
    }
    if (size < kMinMemoryBarBytes) {
      util::Logger::warn(
          std::format("{}: the {} aperture is {} bytes, below the {}-byte minimum for a memory BAR",
                      this->name(), what, size, kMinMemoryBarBytes));
      return;
    }
  }
  if (spec_.vram_aperture_bytes > spec_.vram_bytes) {
    util::Logger::warn(std::format("{}: the video memory aperture is larger than the memory itself",
                                   this->name()));
    return;
  }
  if (spec_.register_aperture_bytes < kMinRegisterApertureBytes) {
    util::Logger::warn(std::format(
        "{}: a register aperture of {} bytes cannot reach the registers the driver reads before "
        "discovery; at least {} are needed",
        this->name(), spec_.register_aperture_bytes, kMinRegisterApertureBytes));
    return;
  }

  // Video memory is a file so the guest can map it rather than trapping to us
  // for every access, which is the only way an aperture of this size is usable.
  // The file starts sparse. A page inside the mapped aperture is allocated on
  // its first touch by either side, read or write, through this process's
  // mapping or the VMM's: a fault on a hole in shared memory allocates a zero
  // page. Pages past the aperture are reached by file offset and are allocated
  // only when written.
  // The driver reads the capacity as a count of megabytes in a 32-bit register,
  // and treats zero and all-ones as "there is no usable memory here". A capacity
  // that cannot be said in those terms would produce a device that looks fine
  // and then fails discovery.
  // The driver reads the capacity as a count of megabytes, so anything finer is
  // unrepresentable and rounds down here. That is not silently lossy: this
  // rounded value is what the device reports, and everything else it derives --
  // including where it later publishes a discovery table -- is derived from the
  // same value rather than from the true byte count, so the driver never
  // computes an address the device did not use. The remainder is simply memory
  // the guest is never told about.
  if ((spec_.vram_bytes & 0xfffffULL) != 0) {
    util::Logger::warn(std::format(
        "{}: {} bytes of video memory is not a whole number of megabytes; reporting {} MiB and "
        "leaving the remaining {} bytes unreachable by the guest",
        this->name(), spec_.vram_bytes, spec_.vram_bytes >> 20, spec_.vram_bytes & 0xfffffULL));
  }
  const uint64_t megabytes = spec_.vram_bytes >> 20;
  if (megabytes == 0 || megabytes >= std::numeric_limits<uint32_t>::max()) {
    util::Logger::warn(std::format(
        "{}: {} bytes of video memory is {} megabytes, which the driver cannot read as a size",
        this->name(), spec_.vram_bytes, megabytes));
    return;
  }
  vram_megabytes_ = static_cast<uint32_t>(megabytes);

  // The whole of memory is backed, sparsely at first, because the driver
  // reaches past the window through the indirect registers; only the window is
  // shared with the guest. See VramStore for when a page stops being a hole.
  vram_.emplace(this->name(), spec_.vram_bytes, spec_.vram_aperture_bytes, spec_.vram_access);
  if (!vram_->usable()) {
    return;
  }
  doorbells_.resize(spec_.doorbell_aperture_bytes);
  msix_table_.resize(kMsixBarBytes);

  if (soc_ != nullptr) {
    sdma_queue_binding_factory_ = std::make_shared<amdgpu::SdmaQueueBindingFactory>(
        soc_->sdma_queue_scheduler(),
        [this](const amdgpu::SdmaQueueContext &context) { return make_sdma_callbacks(context); },
        [this](const amdgpu::SdmaQueueContext &context) {
          return make_sdma_progress_observer(context);
        });
    interrupt_subscription_ = amdgpu::InterruptSubscription(
        [this](uint32_t process_id, uint32_t event_id) {
          enqueue_cp_interrupt(process_id, event_id);
        },
        [this](uint32_t process_id, uint64_t address, amdgpu::VmAccessKind access) {
          enqueue_vm_fault_interrupt(process_id, address, access);
        });
  }

  // One entry per dword of the aperture.
  registers_ = RegisterAperture(this->name(), spec_.register_aperture_bytes);
  // Built once, before anything asks a block to answer: which blocks this
  // device models follows the discovery table, and that does not change while
  // the device is alive.
  build_block_models();
  reset_registers();

  // A device that answers every pre-discovery register and then has nothing at
  // the address those answers point to is worse than one that fails to
  // construct: the driver would read a zero signature and reject it, with the
  // registers all looking correct.
  if (!publish_discovery_table()) {
    return;
  }
  // A device whose flush handshakes cannot be answered looks correct right up
  // until the driver waits on one, and then stalls with every register it read
  // beforehand reporting success. Refusing here is what turns that into a
  // message at construction.
  if (!flushes_answerable_) {
    util::Logger::warn(std::format(
        "{}: this device cannot answer the VM flush handshakes the driver waits on", this->name()));
    return;
  }
  if (soc_ != nullptr && !soc_->gpu_vm().initialize_gart_address_space()) {
    util::Logger::warn(std::format(
        "{}: the device-global VMID-0 address space could not be initialized", this->name()));
    return;
  }
  if (soc_ != nullptr) {
    // A PCI peer read must use the current backing and grant. A CU reused
    // after another frontend may still have a peer-cache shortcut installed.
    soc_->for_each_cu(
        [](amdgpu::ComputeUnitCore *cu) { cu->set_peer_cache_read_handlers({}, {}); });
  }
  usable_ = true;
}

bool GpuPciDevice::publish_discovery_table() {
  // Guarded rather than left to pwrite returning EBADF, because this is now
  // reachable from the public reset() as well as from a device whose memory
  // never came up, and because reading and writing memory guard the same way.
  if (!vram_.has_value() || !vram_->usable()) {
    util::Logger::warn(
        std::format("{}: no video memory to publish a discovery table into", name()));
    return false;
  }
  if (spec_.discovery.blocks.empty()) {
    util::Logger::warn(std::format("{}: no discovery profile for this configuration, so a guest "
                                   "driver would find nothing to attach to",
                                   name()));
    return false;
  }
  const IpDiscoveryBuild built = build_ip_discovery_table(spec_.discovery);
  if (!built.ok()) {
    util::Logger::warn(
        std::format("{}: cannot build a discovery table: {}", name(), built.problem));
    return false;
  }
  const IpDiscoveryValidation checked = validate_ip_discovery_table(built.table);
  if (!checked.valid) {
    util::Logger::warn(std::format("{}: would publish a discovery table the driver refuses: {}",
                                   name(), checked.problem));
    return false;
  }
  if (built.table.size() > kDiscoveryTableBytes) {
    util::Logger::warn(std::format("{}: the discovery table is {} bytes, more than the {} the "
                                   "driver reads",
                                   name(), built.table.size(), kDiscoveryTableBytes));
    return false;
  }
  // The driver never learns the byte count. It reads the megabyte count out of
  // RCC_CONFIG_MEMSIZE and computes the address itself, as
  // `(vram_size << 20) - DISCOVERY_TMR_OFFSET` (amdgpu_discovery.c:1996-1997).
  // Publishing at a top-of-memory derived from the unrounded byte count would
  // therefore miss by the remainder for any capacity that is not a whole number
  // of megabytes, and the driver would read zeros and reject the signature with
  // no hint that the address was the problem. Deriving the address from the
  // whole-megabyte value set in reset_registers() keeps the discovery table
  // at the address the driver reads.
  const uint64_t reported_bytes = static_cast<uint64_t>(vram_megabytes_) << 20;
  if (reported_bytes < kDiscoveryOffsetFromTopOfVram) {
    util::Logger::warn(std::format("{}: {} bytes of video memory has no room for a discovery "
                                   "table {} from the top",
                                   name(), reported_bytes, kDiscoveryOffsetFromTopOfVram));
    return false;
  }

  const uint64_t at = reported_bytes - kDiscoveryOffsetFromTopOfVram;
  if (block_profile_ && block_profile_->gc.firmware) {
    const auto *firmware = block_profile_->gc.firmware;
    const auto image = firmware->image();
    if (image.size() > at || !vram_->write_all(image, 0)) {
      util::Logger::warn(std::format("{}: cannot publish ATOM data in VRAM", name()));
      return false;
    }
  }
  if (!vram_->write_all(built.table, at)) {
    util::Logger::warn(std::format("{}: cannot store the {}-byte discovery table at {:#x}: {}",
                                   name(), built.table.size(), at, std::strerror(errno)));
    return false;
  }
  return true;
}

GpuPciDevice::~GpuPciDevice() { (void)shutdown_frontend(); }

bool GpuPciDevice::shutdown_frontend() {
  const std::lock_guard reset_lock(doorbell_reset_mutex_);
  if (frontend_shutdown_) {
    return frontend_shutdown_complete_;
  }

  // Doorbell closure may wait for admitted frontend work; PT effects must
  // stop entering before that drain begins.
  close_doorbell_admission_for_reset();
  // Refuse and drain transport work before detaching any queue, translation,
  // interrupt route, or backing storage it may still be using.
  shutdown_transport();
  interrupt_subscription_.reset();
  const bool queues_released = teardown_frontend_queues();
  const bool gart_cleared = !usable_ || soc_ == nullptr || soc_->gpu_vm().clear_gart_binding();
  if (!queues_released || !gart_cleared) {
    util::Logger::warn(
        std::format("{}: PCI frontend state was not fully released during shutdown", name()));
  }
  // The models are frontend-owned, but their routes into the core are borrowed.
  // Sever those routes while the core is known to be alive; the topology may
  // destroy that core before it later destroys this sibling PCI component.
  for (const OwnedBlockModel &owned : models_) {
    if (auto *hub = dynamic_cast<MemoryHubBlockModel *>(owned.model_.get()); hub != nullptr) {
      hub->attach_soc(nullptr, vram_megabytes_);
    }
    if (auto *hdp = dynamic_cast<NbifHdpBlockModel *>(owned.model_.get()); hdp != nullptr) {
      hdp->attach_soc(nullptr);
    }
  }
  if (at_hub_) {
    at_hub_->attach(nullptr, nullptr, {});
  }
  if (sdma_user_queues_) {
    sdma_user_queues_->attach(nullptr, nullptr, nullptr);
  }
  if (hqd_ != nullptr) {
    hqd_->attach_soc(nullptr, nullptr);
  }
  if (mes_ != nullptr) {
    if (!mes_->detach_engine()) {
      util::Logger::warn(std::format("{}: MES frontend callbacks could not be detached", name()));
    }
  }
  if (sdma_ != nullptr) {
    sdma_->attach_queue_binding_factory(nullptr);
    sdma_->attach_soc(nullptr);
  }
  interrupts_ = nullptr;
  mes_ = nullptr;
  sdma_ = nullptr;
  hdp_ = nullptr;
  soc_ = nullptr;
  frontend_shutdown_complete_ = queues_released && gart_cleared;
  frontend_shutdown_ = true;
  return frontend_shutdown_complete_;
}

simdojo::PcieSpec GpuPciDevice::pcie() const {
  auto link = spec_.pcie;
  if (!vram_ || !vram_->maps_aperture()) {
    link.atomic_completer_32 = false;
    link.atomic_completer_64 = false;
  }
  return link;
}

std::vector<simdojo::BarSpec> GpuPciDevice::bars() const {
  simdojo::BarSpec vram;
  vram.index = kVramBar;
  vram.size = spec_.vram_aperture_bytes;
  vram.mem = true;
  vram.prefetch = true;
  vram.is_64bit = true;
  // Shared only when this device reaches the aperture through its own mapping.
  // A store that goes by file offset emulates its atomics under a mutex a peer
  // mapping would not take, so its BAR traps instead.
  const bool shared = vram_.has_value() && vram_->maps_aperture();
  vram.backing_fd = shared ? vram_->fd() : -1;
  vram.backing_id = vram_.has_value() ? vram_->backing_id() : 0;
  if (shared) {
    vram.mmap_areas.push_back({.offset = 0, .length = spec_.vram_aperture_bytes});
  }

  simdojo::BarSpec doorbell;
  doorbell.index = kDoorbellBar;
  doorbell.size = spec_.doorbell_aperture_bytes;
  doorbell.mem = true;
  doorbell.prefetch = true;
  doorbell.is_64bit = true;

  // Registers always trap: a doorbell can be a plain store to memory we scan,
  // but a register read has to be answered by the model.
  simdojo::BarSpec registers;
  registers.index = kRegisterBar;
  registers.size = spec_.register_aperture_bytes;
  registers.mem = true;

  // Trapped rather than mapped, so every access is seen. What this stage does
  // with what it sees is nothing beyond storing it: the table and the pending
  // bits are one undifferentiated buffer, the device is told nothing about
  // which vectors the guest has masked, and it sets no pending bit of its own.
  // That is enough for a client that emulates the table itself, which is what
  // this transport's clients do. Modelling ownership properly -- the device
  // setting pending bits for a masked vector and learning mask changes through
  // a state callback -- needs an interface this device does not have yet, and
  // trapping is the precondition for adding it without changing the bus shape.
  simdojo::BarSpec msix;
  msix.index = kMsixBar;
  msix.size = kMsixBarBytes;
  msix.mem = true;

  return {vram, doorbell, registers, msix};
}

void GpuPciDevice::reset_registers(IpBlockModel *preserved) {
  const std::lock_guard command_lock(register_command_mutex_);
  // The registers the driver reads before it can locate the IP discovery table.
  // Reporting no memory, or all-ones, makes it give up before it starts.
  registers_.define(byte_offset_of(MmioRegister::RccConfigMemsize), vram_megabytes_);
  registers_.define(byte_offset_of(MmioRegister::Mp0SmnC2pmsg33), kFirmwareInitDoneBit);
  // Zero says this is a physical function with virtualization disabled, which is
  // what lets the driver treat the device as passed through to it whole. The
  // alternative would be to model the SR-IOV mailbox a virtual function reaches
  // its host through, which this device does not have.
  registers_.define(byte_offset_of(MmioRegister::RccIovFuncIdentifier), 0);
  // Zero here tells the driver the discovery table is not published through
  // these registers, so it looks for it at the top of video memory instead.
  registers_.define(byte_offset_of(MmioRegister::DriverScratch0), 0);
  registers_.define(byte_offset_of(MmioRegister::DriverScratch1), 0);
  registers_.define(byte_offset_of(MmioRegister::DriverScratch2), 0);
  // The indirect window and its data register are how memory outside the
  // aperture is reached, so they are modelled rather than reading as absent.
  registers_.define(byte_offset_of(MmioRegister::MmIndex), 0);
  registers_.define(byte_offset_of(MmioRegister::MmIndexHi), 0);
  registers_.define(byte_offset_of(MmioRegister::MmData), 0);
  // Readable before discovery, like the registers above: it is inside the
  // pre-discovery aperture and is named, so leaving it undefined would report it
  // as a register this device does not model when in fact it has an answer.
  registers_.define(byte_offset_of(MmioRegister::IpDiscoveryVersion), kIpDiscoveryVersion);
  if (block_profile_ && block_profile_->gc.firmware) {
    const auto *firmware = block_profile_->gc.firmware;
    registers_.define(byte_offset_of_dword(firmware->ready_dword), firmware->ready_value);
  }

  // Every block this device models, back to its power-on values.
  //
  // A hub that cannot reach its own registers is what makes the whole device
  // unusable: a flush is issued and then waited for, and nothing else reports
  // it finishing, so an unanswered acknowledge is not a quiet gap in the
  // register model but a stall of the driver's full timeout, once per flush.
  // Whether the model exists at all was settled when the models were built.
  flushes_answerable_ = models_complete_;
  for (const OwnedBlockModel &owned : models_) {
    if (owned.model_.get() != preserved && !owned.model_->reset() && owned.required_) {
      flushes_answerable_ = false;
    }
  }
}

void GpuPciDevice::build_block_models() {
  std::vector<ClaimedRegisters> claimed;
  const auto *gc = blocks_.find(IpHardwareId::Gc, kModelledInstance);
  if (!gc) {
    models_complete_ = false;
    util::Logger::warn(std::format("{}: missing GC instance 0 register window", name()));
    return;
  }
  if (!block_profile_) {
    util::Logger::warn(std::format("{}: no PCI block profile for GC {}.{}.{}", name(), gc->major,
                                   gc->minor, gc->revision));
    models_complete_ = false;
    return;
  }
  if (const auto *at_hub = blocks_.find(IpHardwareId::AtHub, kModelledInstance);
      at_hub && !block_profile_->at_hub.version.matches(*at_hub)) {
    util::Logger::warn(std::format("{}: AT hub {}.{}.{} does not match the GC {}.{}.{} profile",
                                   name(), at_hub->major, at_hub->minor, at_hub->revision,
                                   gc->major, gc->minor, gc->revision));
    models_complete_ = false;
    return;
  }
  if (soc_ && soc_->arch() != block_profile_->gc.isa) {
    util::Logger::warn(std::format("{}: execution core does not match GC {}.{}.{}", name(),
                                   gc->major, gc->minor, gc->revision));
    models_complete_ = false;
    return;
  }
  models_complete_ = true;
  for (const BlockModelBinding &binding : pci_block_models()) {
    const IpBlock *block = blocks_.find(binding.id, kModelledInstance);
    if (block == nullptr) {
      const bool published = std::ranges::any_of(spec_.discovery.blocks, [&](const IpBlock &entry) {
        return entry.hardware_id == binding.id && entry.instance == kModelledInstance;
      });
      // An absent block is optional from the driver's point of view. A required
      // block that is published without any register bases is different: the
      // driver instantiates it but can never address it, so the device cannot
      // safely claim to be usable.
      if (published && binding.required) {
        util::Logger::warn(
            std::format("{}: required block {} instance {} is published without register bases",
                        name(), static_cast<uint16_t>(binding.id), kModelledInstance));
        models_complete_ = false;
      }
      continue;
    }
    const IpRegisterWindow window(registers_, block->register_bases, name());
    std::unique_ptr<IpBlockModel> model = binding.make(*block_profile_, *block, spec_, window);
    if (model == nullptr) {
      // The version has no known layout, and the factory has said so.
      if (binding.required) {
        models_complete_ = false;
      }
      continue;
    }

    // Resolved here rather than inside the model, which is the point of a claim:
    // a model names registers the way its own offset header names them and never
    // learns what byte that is. A claim the aperture cannot reach is left out
    // rather than refused -- the model's own reset reports that, and reports it
    // per register.
    for (const RegisterClaim &claim : model->claims()) {
      const std::optional<uint64_t> at = model->resolve_claim(claim);
      if (at.has_value()) {
        claimed.push_back(
            {.owner = model->what(), .first_dword = dword_index_of(*at), .count = claim.count});
      }
    }

    // The interrupt block is the one model the device itself talks to, because
    // delivering an interrupt is something the device is asked to do from
    // outside. Recognised by its type rather than by its binding, so the two
    // cannot be wired to different blocks by a later edit.
    if (auto *interrupts = dynamic_cast<InterruptBlockModel *>(model.get());
        interrupts != nullptr) {
      interrupts_ = interrupts;
    }
    if (auto *at_hub = dynamic_cast<AtHubBlockModel *>(model.get())) {
      at_hub_ = at_hub;
      at_hub_->attach(soc_ ? &soc_->gpu_vm() : nullptr, this, interrupt_subscription_.sink());
    }
    if (auto *sdma_user_queues = dynamic_cast<SdmaUserQueueBlockModel *>(model.get())) {
      sdma_user_queues_ = sdma_user_queues;
    }
    if (auto *hqd = dynamic_cast<HqdBlockModel *>(model.get())) {
      hqd->attach_soc(soc_, this, [this] {
        if (engine() && !hqd_retry_scheduled_.exchange(true)) {
          engine()->schedule_event_next_tick(&hqd_retry_event_);
        }
      });
      hqd_ = hqd;
    }
    if (auto *mes = dynamic_cast<MesBlockModel *>(model.get()); mes != nullptr) {
      auto *engine = soc_ ? soc_->mes_engine() : nullptr;
      if (soc_ &&
          (!engine ||
           !mes->attach_engine(*engine, sdma_queue_binding_factory_, interrupt_subscription_.sink(),
                               [fault_sink = interrupt_subscription_.sink()] {
                                 return amdgpu::InterruptSubscription(
                                     {}, [fault_sink](uint32_t process_id, uint64_t address,
                                                      amdgpu::VmAccessKind access) {
                                       fault_sink.report_vm_fault(process_id, address, access);
                                     });
                               }))) {
        util::Logger::warn(std::format("{}: cannot attach the MES core engine", name()));
        models_complete_ = false;
      }
      mes_ = mes;
    }
    if (auto *hub = dynamic_cast<MemoryHubBlockModel *>(model.get()); hub != nullptr) {
      hub->attach_soc(soc_, vram_megabytes_);
    }
    if (auto *hdp = dynamic_cast<NbifHdpBlockModel *>(model.get()); hdp != nullptr) {
      hdp->attach_soc(soc_);
      hdp_ = hdp;
    }
    if (auto *smu = dynamic_cast<SmuBlockModel *>(model.get()); smu != nullptr) {
      smu_ = smu;
    }
    if (auto *sdma = dynamic_cast<SdmaBlockModel *>(model.get()); sdma != nullptr) {
      sdma->attach_soc(soc_);
      sdma->attach_queue_binding_factory(sdma_queue_binding_factory_);
      sdma_ = sdma;
    }
    const bool required = binding.required || model.get() == sdma_user_queues_;
    models_.emplace_back(std::move(model), required);
  }

  if (hqd_) {
    if (!at_hub_) {
      util::Logger::warn(std::format(
          "{}: register-programmed compute queues require VMID mapping registers", name()));
      models_complete_ = false;
    }
    hqd_->attach_at_hub(at_hub_);
    if (sdma_user_queues_) {
      sdma_user_queues_->attach(soc_, at_hub_, sdma_queue_binding_factory_);
    } else if (sdma_) {
      util::Logger::warn(
          std::format("{}: register-programmed SDMA queues require user-queue registers", name()));
      models_complete_ = false;
    }
    for (const OwnedBlockModel &owned : models_) {
      if (auto *hub = dynamic_cast<MemoryHubBlockModel *>(owned.model_.get())) {
        hqd_->attach_hub(*hub);
        hub->attach_at_hub(at_hub_);
      }
    }
  }

  if (mes_ && (at_hub_ || sdma_user_queues_)) {
    util::Logger::warn(std::format("{}: MES cannot service direct queue registers", name()));
    models_complete_ = false;
  }

  // GC and SDMA can share segment bases. Their absolute register claims
  // must still be disjoint so that only one model answers each register.
  if (const std::string overlap = overlapping_claim(std::move(claimed)); !overlap.empty()) {
    util::Logger::warn(std::format("{}: {}", name(), overlap));
    models_complete_ = false;
  }
}

bool GpuPciDevice::teardown_frontend_queues() {
  // Destroy MES-owned queues first so GpuQueueRegistry drains their admitted
  // queue bindings and releases their GpuVm references. Independently tear
  // down register-backed SDMA queues even if MES could not release every
  // process binding; either adapter may retain callbacks into this frontend.
  const bool mes_complete = mes_ == nullptr || mes_->teardown_queues();
  if (sdma_ != nullptr) {
    sdma_->teardown_queues();
  }
  const bool sdma_user_queues_complete = !sdma_user_queues_ || sdma_user_queues_->teardown_queues();
  const bool direct_complete = !hqd_ || hqd_->teardown_queues();
  const bool mappings_released = !at_hub_ || at_hub_->teardown();
  return mes_complete && sdma_user_queues_complete && direct_complete && mappings_released;
}

GpuPciDevice::SdmaPciEffectResult
GpuPciDevice::SdmaPciCallbackState::request(const std::shared_ptr<SdmaPciCallbackState> &self,
                                            const SdmaPciEffect &effect) {
  const std::lock_guard lock(mutex_);
  if (cancelled_) {
    return {};
  }
  if (pending_) {
    if (*pending_ != effect) {
      return {.outcome = amdgpu::VmAccessOutcome::Malformed};
    }
    if (!result_) {
      return {.outcome = amdgpu::VmAccessOutcome::Unavailable};
    }
    const SdmaPciEffectResult result = *result_;
    pending_.reset();
    result_.reset();
    return result;
  }
  if (!enqueue_) {
    return {};
  }
  pending_ = effect;
  if (!enqueue_(self, effect)) {
    pending_.reset();
    return {};
  }
  return {.outcome = amdgpu::VmAccessOutcome::Unavailable};
}

void GpuPciDevice::SdmaPciCallbackState::complete(const SdmaPciEffect &effect,
                                                  SdmaPciEffectResult result) {
  const std::lock_guard lock(mutex_);
  if (!cancelled_ && pending_ && *pending_ == effect && !result_) {
    result_ = result;
  }
}

void GpuPciDevice::SdmaPciCallbackState::cancel() {
  const std::lock_guard lock(mutex_);
  cancelled_ = true;
  enqueue_ = {};
  pending_.reset();
  result_.reset();
}

bool GpuPciDevice::enqueue_sdma_pci_effect(const std::shared_ptr<SdmaPciCallbackState> &state,
                                           const SdmaPciEffect &effect) {
  {
    const std::lock_guard lock(sdma_effect_mutex_);
    if (!sdma_effect_admission_open_) {
      return false;
    }
    sdma_effect_inbox_.emplace_back(state, effect, state->reset_epoch_);
  }
  if (engine() != nullptr) {
    engine()->schedule_event_now(&doorbell_event_);
  }
  return true;
}

bool GpuPciDevice::enqueue_interrupt(uint32_t process_id, InterruptEntry entry,
                                     InterruptRequestKind kind) {
  if (hqd_) {
    const auto pasid = interrupts_ ? interrupts_->lookup_pasid(process_id, false) : std::nullopt;
    if (!pasid) {
      return false;
    }
    entry.pasid = *pasid;
    entry.vmid = static_cast<uint8_t>(process_id);
    entry.node_id = hqd_->interrupt_node();
  } else if (mes_) {
    mes_->set_interrupt_identity(entry, process_id, kind == InterruptRequestKind::VmFault);
  } else {
    return false;
  }
  const std::shared_ptr<simdojo::PciTransportSession> session = transport_session();
  if (session == nullptr) {
    return false;
  }

  uint64_t reset_epoch = 0;
  {
    const std::lock_guard lock(doorbell_inbox_mutex_);
    if (!doorbell_admission_open_) {
      return false;
    }
    reset_epoch = doorbell_reset_epoch_;
  }
  {
    const std::lock_guard lock(sdma_effect_mutex_);
    if (!sdma_effect_admission_open_) {
      return false;
    }
    interrupt_inbox_.push_back({.session = session,
                                .generation = session->generation(),
                                .reset_epoch = reset_epoch,
                                .entry = entry,
                                .kind = kind});
  }
  if (engine() != nullptr) {
    engine()->schedule_event_now(&doorbell_event_);
  }
  return true;
}

void GpuPciDevice::enqueue_cp_interrupt(uint32_t process_id, uint32_t event_id) {
  if (process_id == 0 || process_id > std::numeric_limits<uint16_t>::max()) {
    util::Logger::warn(
        std::format("{}: cannot deliver a CP interrupt for process {}", name(), process_id));
    return;
  }
  (void)enqueue_interrupt(
      process_id,
      {.client_id = kGraphicsInterruptClient, .source_id = kCpEndOfPipeSource, .data = {event_id}},
      InterruptRequestKind::Completion);
}

void GpuPciDevice::enqueue_vm_fault_interrupt(uint32_t process_id, uint64_t address,
                                              amdgpu::VmAccessKind access) {
  if (process_id == 0 || process_id > std::numeric_limits<uint16_t>::max()) {
    util::Logger::warn(
        std::format("{}: cannot deliver a VM fault for process {}", name(), process_id));
    return;
  }
  // GC 9.4.3, GC 9.5 and GC 12.1 deliver a compute fault through UTCL2.
  // The VM access result does not distinguish a missing page from a permission
  // failure, so leave the ring's fault-reason bits clear rather than claiming
  // either cause. KFD still signals a device-memory-violation event.
  (void)access;
  const bool queued = enqueue_interrupt(process_id,
                                        {.client_id = kUtcl2InterruptClient,
                                         .source_id = kUtcl2VmFaultSource,
                                         .data = {static_cast<uint32_t>(address >> 12),
                                                  static_cast<uint32_t>((address >> 44) & 0xf)}},
                                        InterruptRequestKind::VmFault);
  util::Logger::cp([&](auto &os) {
    os << std::format("{}: VM_FAULT_INTERRUPT queued={} process={} va={:#x}", name(), queued,
                      process_id, address);
  });
}

void GpuPciDevice::drain_interrupts() {
  std::deque<InterruptRequest> requests;
  {
    const std::lock_guard lock(sdma_effect_mutex_);
    requests.swap(interrupt_inbox_);
  }
  for (const InterruptRequest &request : requests) {
    const std::shared_ptr<simdojo::PciTransportSession> session = request.session.lock();
    if (session == nullptr || session->generation() != request.generation) {
      continue;
    }
    simdojo::PciTransportSession::OperationLease lease = session->acquire();
    FrontendOperationLease frontend = acquire_frontend_operation(request.reset_epoch);
    if (!lease || transport_session() != session || !frontend) {
      continue;
    }
    if (request.kind == InterruptRequestKind::Completion) {
      const std::lock_guard lock(sdma_effect_mutex_);
      last_cp_interrupt_thread_ = std::this_thread::get_id();
    }
    const bool delivered = deliver_interrupt(request.entry);
    if (request.kind == InterruptRequestKind::Completion) {
      if (!delivered) {
        util::Logger::warn(std::format("{}: could not deliver CP event {} for PASID {}", name(),
                                       request.entry.data[0], request.entry.pasid));
      }
    } else {
      util::Logger::cp([&](auto &os) {
        os << std::format("{}: VM_FAULT_INTERRUPT delivered={} pasid={} page={:#x}", name(),
                          delivered, request.entry.pasid,
                          uint64_t{request.entry.data[0]} |
                              (uint64_t{request.entry.data[1] & 0xf} << 32));
      });
      if (!delivered) {
        util::Logger::warn(std::format("{}: could not deliver VM fault for PASID {}", name(),
                                       request.entry.pasid));
      }
    }
  }
}

void GpuPciDevice::drain_sdma_pci_effects() {
  drain_interrupts();
  std::deque<SdmaPciEffectRequest> requests;
  std::deque<SdmaQueueProgressRequest> progress_updates;
  {
    const std::lock_guard lock(sdma_effect_mutex_);
    requests.swap(sdma_effect_inbox_);
    progress_updates.swap(sdma_progress_inbox_);
  }

  for (const SdmaPciEffectRequest &request : requests) {
    const std::shared_ptr<SdmaPciCallbackState> state = request.state_.lock();
    if (state == nullptr) {
      continue;
    }
    {
      const std::lock_guard lock(sdma_effect_mutex_);
      last_sdma_effect_thread_ = std::this_thread::get_id();
      ++sdma_effect_count_;
    }
    std::unique_lock dispatch_lock(state->dispatch_mutex_);
    std::shared_ptr<simdojo::PciTransportSession> session;
    uint64_t generation = 0;
    {
      const std::lock_guard state_lock(state->mutex_);
      if (state->cancelled_ || !state->pending_ || *state->pending_ != request.effect_ ||
          state->result_) {
        continue;
      }
      session = state->session_.lock();
      generation = state->generation_;
    }

    SdmaPciEffectResult result;
    std::function<void()> completion;
    simdojo::PciTransportSession::OperationLease lease =
        session != nullptr ? session->acquire() : simdojo::PciTransportSession::OperationLease{};
    FrontendOperationLease frontend = acquire_frontend_operation(request.reset_epoch_);
    if (frontend && lease && session->generation() == generation &&
        transport_session() == session) {
      std::function<void()> admitted_hook;
      {
        const std::lock_guard lock(sdma_effect_mutex_);
        admitted_hook = sdma_effect_admitted_hook_for_test_;
      }
      if (admitted_hook) {
        admitted_hook();
      }
      {
        const std::lock_guard state_lock(state->mutex_);
        if (state->cancelled_ || !state->pending_ || *state->pending_ != request.effect_ ||
            state->result_) {
          continue;
        }
      }
      switch (request.effect_.kind) {
      case SdmaPciEffectKind::ReadRegister: {
        uint32_t value = 0;
        if (!read_register(request.effect_.address, value)) {
          result.outcome = amdgpu::VmAccessOutcome::Faulted;
          break;
        }
        result.outcome = amdgpu::VmAccessOutcome::Complete;
        result.value = value;
        break;
      }
      case SdmaPciEffectKind::WriteRegister: {
        const std::lock_guard command_lock(register_command_mutex_);
        result.outcome = store_register(request.effect_.address, request.effect_.value, completion)
                             ? amdgpu::VmAccessOutcome::Complete
                             : amdgpu::VmAccessOutcome::Faulted;
        break;
      }
      case SdmaPciEffectKind::DeliverInterrupt: {
        const uint32_t process_id = request.effect_.process_id;
        const uint32_t engine_id = request.effect_.engine_id;
        if (sdma_ == nullptr || process_id > UINT16_MAX) {
          result.outcome = amdgpu::VmAccessOutcome::Malformed;
          break;
        }
        auto trap = sdma_->trap(engine_id, process_id == 0 ? 0 : 1,
                                static_cast<uint16_t>(process_id), request.effect_.value);
        if (!trap) {
          result.outcome = amdgpu::VmAccessOutcome::Malformed;
          break;
        }
        if (sdma_user_queues_ && process_id != 0) {
          const auto pasid =
              interrupts_ ? interrupts_->lookup_pasid(process_id, true) : std::nullopt;
          if (!pasid) {
            result.outcome = amdgpu::VmAccessOutcome::Faulted;
            break;
          }
          trap->vmid = static_cast<uint8_t>(process_id);
          trap->pasid = *pasid;
          trap->ring_id = request.effect_.ring_id;
        }
        const bool delivered = deliver_interrupt(*trap);
        result.outcome =
            delivered ? amdgpu::VmAccessOutcome::Complete : amdgpu::VmAccessOutcome::Faulted;
        break;
      }
      }
    }
    // A register packet can disable its own ring. Leave the dispatch
    // section before running a completion that waits for that section.
    dispatch_lock.unlock();
    if (completion) {
      completion();
    }
    state->complete(request.effect_, result);
  }

  for (const SdmaQueueProgressRequest &progress : progress_updates) {
    const std::shared_ptr<simdojo::PciTransportSession> session = progress.session.lock();
    if (session == nullptr || session->generation() != progress.generation) {
      continue;
    }
    simdojo::PciTransportSession::OperationLease lease = session->acquire();
    FrontendOperationLease frontend = acquire_frontend_operation(progress.reset_epoch);
    if (!lease || transport_session() != session || !frontend || sdma_ == nullptr) {
      continue;
    }
    if (progress.queue_id != (0xffff0000u | progress.engine_id)) {
      if (sdma_user_queues_) {
        sdma_user_queues_->update_progress(progress.queue_id, progress.ring_generation,
                                           progress.consumer_cursor);
      }
      continue;
    }
    const std::lock_guard command_lock(register_command_mutex_);
    sdma_->update_queue_progress(progress.engine_id, progress.ring_generation,
                                 progress.consumer_cursor, progress.terminal);
  }
}

std::thread::id GpuPciDevice::last_sdma_pci_effect_thread_for_test() {
  const std::lock_guard lock(sdma_effect_mutex_);
  return last_sdma_effect_thread_;
}

uint64_t GpuPciDevice::sdma_pci_effect_count_for_test() {
  const std::lock_guard lock(sdma_effect_mutex_);
  return sdma_effect_count_;
}

void GpuPciDevice::set_sdma_pci_effect_admitted_hook_for_test(std::function<void()> hook) {
  const std::lock_guard lock(sdma_effect_mutex_);
  sdma_effect_admitted_hook_for_test_ = std::move(hook);
}

amdgpu::AddressSpaceHandle GpuPciDevice::hqd_address_space_for_test(uint32_t vmid) const {
  return at_hub_ ? at_hub_->binding(vmid).address_space : amdgpu::AddressSpaceHandle{};
}

void GpuPciDevice::deliver_cp_interrupt_for_test(uint32_t process_id, uint32_t event_id) {
  interrupt_subscription_.sink().deliver(process_id, event_id);
}

void GpuPciDevice::report_vm_fault_for_test(uint32_t process_id, uint64_t address,
                                            amdgpu::VmAccessKind access) {
  enqueue_vm_fault_interrupt(process_id, address, access);
}

std::thread::id GpuPciDevice::last_cp_interrupt_thread_for_test() {
  const std::lock_guard lock(sdma_effect_mutex_);
  return last_cp_interrupt_thread_;
}

void GpuPciDevice::cancel_sdma_pci_effects() {
  std::vector<std::shared_ptr<SdmaPciCallbackState>> states;
  {
    const std::lock_guard lock(sdma_effect_mutex_);
    sdma_effect_admission_open_ = false;
    interrupt_inbox_.clear();
    sdma_effect_inbox_.clear();
    sdma_progress_inbox_.clear();
    for (const std::weak_ptr<SdmaPciCallbackState> &weak_state : sdma_callback_states_) {
      if (std::shared_ptr<SdmaPciCallbackState> state = weak_state.lock()) {
        states.push_back(std::move(state));
      }
    }
    sdma_callback_states_.clear();
  }
  for (const std::shared_ptr<SdmaPciCallbackState> &state : states) {
    state->cancel();
  }
}

amdgpu::SdmaPacketCallbacks
GpuPciDevice::make_sdma_callbacks(const amdgpu::SdmaQueueContext &context) {
  const std::shared_ptr<simdojo::PciTransportSession> session = transport_session();
  std::shared_ptr<SdmaPciCallbackState> state = std::make_shared<SdmaPciCallbackState>();
  state->session_ = session;
  state->generation_ = session != nullptr ? session->generation() : 0;
  {
    const std::lock_guard lock(doorbell_inbox_mutex_);
    state->reset_epoch_ = doorbell_reset_epoch_;
  }
  state->enqueue_ = [this](const std::shared_ptr<SdmaPciCallbackState> &callback_state,
                           const SdmaPciEffect &effect) {
    return enqueue_sdma_pci_effect(callback_state, effect);
  };
  {
    const std::lock_guard lock(sdma_effect_mutex_);
    if (!sdma_effect_admission_open_) {
      state->cancelled_ = true;
    }
    std::erase_if(sdma_callback_states_, [](const std::weak_ptr<SdmaPciCallbackState> &candidate) {
      return candidate.expired();
    });
    sdma_callback_states_.push_back(state);
  }

  amdgpu::SdmaPacketCallbacks callbacks;
  if (sdma_ != nullptr && context.process_id == 0 &&
      context.engine_id < driver_sdma_states_.size() &&
      context.queue_id == (0xffff0000u | context.engine_id)) {
    state->ring_stop_ = std::stop_source{};
    state->ring_generation_ = sdma_->ring_generations()[context.engine_id];
    callbacks.ring_stop = state->ring_stop_.get_token();
    driver_sdma_states_[context.engine_id] = state;
    const auto *nbif = blocks_.find(IpHardwareId::Nbif, 0);
    if (nbif && block_profile_->nbif.supports(*nbif) && block_profile_->nbif.sdma_hdp) {
      callbacks.hdp_registers = block_profile_->nbif.sdma_hdp(
          IpRegisterWindow(registers_, nbif->register_bases, "SDMA HDP"));
    }
  }
  const bool direct_user_queue = sdma_user_queues_ && context.process_id != 0;
  if (direct_user_queue) {
    // A missing register poll hook denotes an already satisfied wait.
    // Explicitly reject privileged MMIO from a user ring instead.
    callbacks.read_register = [](uint32_t) { return amdgpu::SdmaPacketRegisterReadResult{}; };
  } else {
    callbacks.read_register = [state](uint32_t address) {
      const SdmaPciEffectResult result =
          state->request(state, {.kind = SdmaPciEffectKind::ReadRegister, .address = address});
      return amdgpu::SdmaPacketRegisterReadResult{.outcome = result.outcome, .value = result.value};
    };
    callbacks.write_register = [state](uint32_t address, uint32_t value) {
      return state
          ->request(state,
                    {.kind = SdmaPciEffectKind::WriteRegister, .address = address, .value = value})
          .outcome;
    };
  }
  const uint8_t ring_id = direct_user_queue ? sdma_user_queues_->ring_id(context.queue_id) : 0;
  callbacks.deliver_interrupt = [state, process_id = context.process_id, ring_id,
                                 engine_id = context.engine_id](uint32_t data) {
    return state
        ->request(state, {.kind = SdmaPciEffectKind::DeliverInterrupt,
                          .value = data,
                          .process_id = process_id,
                          .engine_id = engine_id,
                          .ring_id = ring_id})
        .outcome;
  };
  callbacks.timestamp = [arch = soc_ ? soc_->arch() : rocjitsu::IsaFamily::Invalid] {
    return amdgpu::gpu_timestamp(arch);
  };
  return callbacks;
}

std::function<void(const amdgpu::SdmaQueueProgress &)>
GpuPciDevice::make_sdma_progress_observer(const amdgpu::SdmaQueueContext &context) {
  std::optional<uint64_t> ring_generation;
  if (sdma_user_queues_ && context.process_id != 0) {
    ring_generation = sdma_user_queues_->binding_generation(context.queue_id);
  } else if (sdma_ && context.process_id == 0 &&
             context.queue_id == (0xffff0000u | context.engine_id)) {
    ring_generation = sdma_->bound_ring_generation(context.engine_id);
  }
  // MES-owned queues only publish their consumer pointer through GPU memory.
  if (!ring_generation) {
    return {};
  }
  const std::shared_ptr<simdojo::PciTransportSession> session = transport_session();
  const uint64_t generation = session != nullptr ? session->generation() : 0;
  uint64_t reset_epoch = 0;
  {
    const std::lock_guard lock(doorbell_inbox_mutex_);
    reset_epoch = doorbell_reset_epoch_;
  }
  return [this, weak_session = std::weak_ptr<simdojo::PciTransportSession>(session), generation,
          reset_epoch, ring_generation = *ring_generation, queue_id = context.queue_id,
          engine_id = context.engine_id](const amdgpu::SdmaQueueProgress &progress) {
    {
      const std::lock_guard lock(sdma_effect_mutex_);
      if (!sdma_effect_admission_open_) {
        return;
      }
      sdma_progress_inbox_.push_back({.session = weak_session,
                                      .generation = generation,
                                      .reset_epoch = reset_epoch,
                                      .ring_generation = ring_generation,
                                      .queue_id = queue_id,
                                      .engine_id = engine_id,
                                      .consumer_cursor = progress.consumer_cursor,
                                      .terminal = progress.terminal});
    }
    if (engine() != nullptr) {
      engine()->schedule_event_now(&doorbell_event_);
    }
  };
}

bool GpuPciDevice::deliver_interrupt(const InterruptEntry &entry) {
  if (interrupts_ == nullptr) {
    return false;
  }
  // Taken once and used for the whole delivery. Re-reading it per use would make
  // every step its own chance to observe a detach, and a delivery interrupted
  // between the ring write and the pointer write leaves an entry the driver is
  // never told about -- worse than declining before anything was written.
  simdojo::PciTransportSession::OperationLease transport = acquire_transport();
  if (!transport || transport.dma() == nullptr || transport.irq() == nullptr) {
    return false;
  }
  const InterruptRing programmed = interrupts_->ring();
  std::optional<uint32_t> consumed;
  {
    const std::lock_guard lock(doorbell_storage_mutex_);
    consumed = interrupts_->read_pointer(doorbells_, programmed);
  }
  return interrupts_->deliver(entry, programmed, consumed, *transport.dma(), *transport.irq());
}

InterruptRing GpuPciDevice::interrupt_ring() const {
  // A published table naming no interrupt block this device knows how to model
  // has said nothing about a ring, which is what a default one reports.
  return interrupts_ == nullptr ? InterruptRing{} : interrupts_->ring();
}

uint64_t GpuPciDevice::indirect_address() const {
  const uint32_t low = registers_.value(byte_offset_of(MmioRegister::MmIndex));
  const uint32_t high = registers_.value(byte_offset_of(MmioRegister::MmIndexHi));
  return (static_cast<uint64_t>(low) & kIndirectLowMask) |
         (static_cast<uint64_t>(high) << kIndirectHighShift);
}

int64_t GpuPciDevice::access_registers(std::span<std::byte> buf, uint64_t offset, bool write,
                                       std::function<void()> &completion) {
  // Registers are 32 bits wide and naturally aligned; anything else is a driver
  // bug or a transport bug, and answering it would hide which. A device that
  // refused its own configuration has no aperture at all, and holds() says so.
  if (buf.size() != kRegisterBytes || !registers_.holds(offset)) {
    return -1;
  }

  const bool modelled = registers_.modelled(offset);
  if (trace_ != nullptr) {
    trace_->record(kRegisterBar, offset, buf.size(), write, modelled);
  }

  uint32_t written = 0;
  if (write) {
    std::memcpy(&written, buf.data(), sizeof(written));
    if (smu_ != nullptr && smu_->is_reset_command(offset, written)) {
      if (smu_->begin_mode2()) {
        completion = [this] { reset_mode2(); };
      }
      return kRegisterBytes;
    }
  }

  // Memory outside the aperture is reached by pointing the index registers at
  // an address and then reading or writing the data register.
  if (offset == byte_offset_of(MmioRegister::MmData)) {
    // Bit 31 of MM_INDEX selects which space the window addresses. This stage
    // models the memory side only, so a request for the register side is
    // refused rather than quietly answered out of the framebuffer -- which
    // would hand the driver bytes from an unrelated address and look like
    // working hardware.
    if ((registers_.value(byte_offset_of(MmioRegister::MmIndex)) & kIndirectMemorySelect) == 0) {
      if (trace_ != nullptr) {
        trace_->record_rejected(kRegisterBar, offset, buf.size(), write);
      }
      return -1;
    }
    uint32_t value = 0;
    if (write) {
      std::memcpy(&value, buf.data(), sizeof(value));
      if (vram_->write(indirect_address(), value) && soc_ != nullptr) {
        soc_->cache_coherence()->publish_local_backing_write(indirect_address(), sizeof(value));
      }
    } else {
      (void)vram_->read(indirect_address(), value);
      std::memcpy(buf.data(), &value, sizeof(value));
    }
    return 4;
  }

  if (write) {
    // A write to something the device does not model is dropped rather than
    // remembered, so a later read still reports absent hardware instead of
    // echoing back whatever the driver put there. A read-only register keeps
    // its value for the same reason: what it reports is a property of the
    // hardware, not state the driver owns.
    (void)store_register(offset, written, completion);
    return 4;
  }

  const uint32_t value = modelled ? registers_.value(offset) : 0;
  std::memcpy(buf.data(), &value, sizeof(value));
  return 4;
}

int64_t GpuPciDevice::access_memory(std::span<std::byte> buf, uint64_t offset, bool write,
                                    std::span<std::byte> backing) {
  if (offset > backing.size() || buf.size() > backing.size() - offset) {
    return -1;
  }
  const auto begin = backing.begin() + static_cast<std::ptrdiff_t>(offset);
  if (write) {
    std::ranges::copy(buf, begin);
  } else {
    std::ranges::copy_n(begin, buf.size(), buf.begin());
  }
  return static_cast<int64_t>(buf.size());
}

int64_t GpuPciDevice::bar_access(int bar, std::span<std::byte> buf, uint64_t offset, bool write) {
  std::function<void()> completion;
  const int64_t serviced = begin_bar_access(bar, buf, offset, write, completion);
  if (completion) {
    completion();
  }
  return serviced;
}

int64_t GpuPciDevice::begin_bar_access(int bar, std::span<std::byte> buf, uint64_t offset,
                                       bool write, std::function<void()> &completion) {
  return stage_bar_access(bar, buf, offset, write, completion, /*gpu_issuer=*/false);
}

simdojo::DmaAccessOutcome GpuPciDevice::begin_gpu_bar_access(int bar, std::span<std::byte> bytes,
                                                             uint64_t offset, bool write,
                                                             std::function<void()> &completion) {
  using simdojo::DmaAccessOutcome;
  if (bar == kVramBar) {
    // A VM transfer can cover a whole cache line or wave, including an
    // unaligned subspan of the memory aperture.
    const bool serviced = write ? write_vram(offset, bytes) : read_vram(offset, bytes);
    return serviced ? DmaAccessOutcome::Complete : DmaAccessOutcome::Faulted;
  }
  const int64_t serviced = stage_bar_access(bar, bytes, offset, write, completion,
                                            /*gpu_issuer=*/true);
  if (serviced == -EAGAIN) {
    return DmaAccessOutcome::Unavailable;
  }
  return serviced == static_cast<int64_t>(bytes.size()) ? DmaAccessOutcome::Complete
                                                        : DmaAccessOutcome::Faulted;
}

int64_t GpuPciDevice::stage_bar_access(int bar, std::span<std::byte> buf, uint64_t offset,
                                       bool write, std::function<void()> &completion,
                                       bool gpu_issuer) {
  if (!is_supported_width(buf.size()) ||
      (gpu_issuer && bar == kDoorbellBar && offset % buf.size() != 0)) {
    // Deliberately not traced. The trace answers "which registers does this
    // device still not model", and an unsupported width is a malformed access
    // rather than missing hardware: recording it as unmodelled would put an
    // address into that report that may be modelled perfectly well, and send
    // whoever reads it looking for a register that is not the problem.
    return -1;
  }

  // Reset clears both hardware slots and the register file. Include BAR
  // staging in the drain, then let the completion reacquire its own epoch
  // after the transport lock has been released.
  FrontendOperationLease staging;
  if (write && (bar == kRegisterBar || bar == kDoorbellBar)) {
    staging = acquire_frontend_operation();
    if (!staging) {
      return gpu_issuer ? -EAGAIN : -1;
    }
  }

  switch (bar) {
  case kRegisterBar: {
    // A GPU issuer can hold a VM snapshot needed by the command owner.
    // Retry before changing register state if that owner is already active.
    std::unique_lock command_lock(register_command_mutex_, std::defer_lock);
    if (gpu_issuer) {
      if (!command_lock.try_lock()) {
        return -EAGAIN;
      }
    } else {
      command_lock.lock();
    }
    return access_registers(buf, offset, write, completion);
  }
  case kDoorbellBar: {
    if (offset > doorbells_.size() || buf.size() > doorbells_.size() - offset) {
      return -1;
    }
    uint64_t value = 0;
    std::shared_ptr<const HqdDoorbellBinding> hqd_queue;
    amdgpu::QueueHandle sdma_user_queue;
    if (write) {
      std::memcpy(&value, buf.data(), buf.size());
      hqd_queue = hqd_ ? hqd_->doorbell_queue(offset) : nullptr;
      if (!hqd_queue && sdma_user_queues_) {
        const auto captured =
            sdma_user_queues_->capture_doorbell(offset, value, buf.size(), gpu_issuer);
        if (!captured) {
          return -EAGAIN;
        }
        sdma_user_queue = *captured;
      }
    }
    {
      const std::lock_guard lock(doorbell_storage_mutex_);
      (void)access_memory(buf, offset, write, doorbells_);
    }
    if (write) {
      enqueue_doorbell_notification(offset, value, buf.size(), std::move(hqd_queue),
                                    sdma_user_queue);
    }
    return static_cast<int64_t>(buf.size());
  }
  case kMsixBar:
    return access_memory(buf, offset, write, msix_table_);
  case kVramBar:
    // Reached only for a guest that did not map the aperture; a mapped one
    // never traps here.
    if (!vram_.has_value()) {
      return -1;
    }
    if (write) {
      return write_vram(offset, std::span<const std::byte>(buf)) ? static_cast<int64_t>(buf.size())
                                                                 : -1;
    }
    return vram_->read_all(buf, offset) ? static_cast<int64_t>(buf.size()) : -1;
  default:
    break;
  }

  if (trace_ != nullptr) {
    trace_->record_rejected(bar, offset, buf.size(), write);
  }
  return -1;
}

void GpuPciDevice::dma_map(const simdojo::DmaRegion & /*region*/) {}

void GpuPciDevice::dma_unmap(const simdojo::DmaRegion & /*region*/) {}

void GpuPciDevice::enqueue_doorbell_notification(
    uint64_t byte_offset, uint64_t value, std::size_t width,
    std::shared_ptr<const HqdDoorbellBinding> hqd_queue, amdgpu::QueueHandle sdma_user_queue) {
  const std::shared_ptr<simdojo::PciTransportSession> session = transport_session();
  bool wake = false;
  {
    const std::lock_guard lock(doorbell_inbox_mutex_);
    if (!doorbell_admission_open_) {
      return;
    }
    const auto handle = hqd_queue ? hqd_queue->handle : amdgpu::QueueHandle{};
    doorbell_inbox_.emplace_back(
        session, session != nullptr ? session->generation() : 0, doorbell_reset_epoch_,
        sdma_ ? sdma_->ring_generations() : std::array<uint64_t, 2>{}, handle, std::move(hqd_queue),
        sdma_user_queue, byte_offset, value, width);
    if (engine() != nullptr && !doorbell_wake_pending_) {
      doorbell_wake_pending_ = true;
      wake = true;
    }
  }
  if (wake) {
    engine()->schedule_event_now(&doorbell_event_);
  }
}

GpuPciDevice::FrontendOperationLease::~FrontendOperationLease() {
  if (device_ != nullptr) {
    device_->finish_frontend_operation();
  }
}

GpuPciDevice::FrontendOperationLease::FrontendOperationLease(
    FrontendOperationLease &&other) noexcept
    : device_(std::exchange(other.device_, nullptr)) {}

GpuPciDevice::FrontendOperationLease &
GpuPciDevice::FrontendOperationLease::operator=(FrontendOperationLease &&other) noexcept {
  if (this == &other) {
    return *this;
  }
  if (device_ != nullptr) {
    device_->finish_frontend_operation();
  }
  device_ = std::exchange(other.device_, nullptr);
  return *this;
}

GpuPciDevice::FrontendOperationLease
GpuPciDevice::acquire_frontend_operation(std::optional<uint64_t> reset_epoch) {
  const std::lock_guard lock(doorbell_inbox_mutex_);
  if (!doorbell_admission_open_ || (reset_epoch && *reset_epoch != doorbell_reset_epoch_)) {
    return {};
  }
  ++active_frontend_operations_;
  return FrontendOperationLease(this);
}

void GpuPciDevice::finish_frontend_operation() {
  const std::lock_guard lock(doorbell_inbox_mutex_);
  if (active_frontend_operations_ == 0) {
    return;
  }
  --active_frontend_operations_;
  if (active_frontend_operations_ == 0) {
    doorbell_idle_.notify_all();
  }
}

DoorbellDisposition GpuPciDevice::submit_direct_queue(amdgpu::QueueHandle queue, uint64_t value,
                                                      std::size_t width) {
  if (!queue || !soc_ || (width != 4 && width != 8)) {
    return DoorbellDisposition::Ignored;
  }
  const auto result = soc_->queue_registry().submit_producer(queue, value);
  if (!result.found) {
    return DoorbellDisposition::Ignored;
  }
  return amdgpu::doorbell_disposition(result.status);
}

DoorbellDisposition GpuPciDevice::submit_doorbell(const DoorbellNotification &notification,
                                                  IpBlockModel &model) {
  if (&model == hqd_) {
    const auto &binding = notification.hqd_queue_;
    if (binding && !binding->user_queue &&
        hqd_->doorbell_queue(notification.byte_offset_) != binding) {
      return DoorbellDisposition::Ignored;
    }
    return submit_direct_queue(notification.hqd_handle_, notification.value_, notification.width_);
  }
  if (&model == sdma_user_queues_) {
    return sdma_user_queues_->submit_doorbell(notification.sdma_user_queue_,
                                              notification.byte_offset_, notification.value_,
                                              notification.width_);
  }
  if (&model == sdma_) {
    const std::lock_guard command_lock(register_command_mutex_);
    return sdma_->submit_doorbell(notification.byte_offset_, notification.value_,
                                  notification.width_, notification.sdma_generations_);
  }
  return model.observe_doorbell_write(notification.byte_offset_, notification.value_,
                                      notification.width_, *this);
}

bool GpuPciDevice::same_doorbell_retry_target(const DoorbellRetry &retry,
                                              const DoorbellNotification &notification,
                                              const IpBlockModel *model) const {
  return (model != hqd_ || retry.notification_.hqd_handle_ == notification.hqd_handle_) &&
         (model != sdma_user_queues_ ||
          retry.notification_.sdma_user_queue_ == notification.sdma_user_queue_) &&
         (model != sdma_ ||
          retry.notification_.sdma_generations_ == notification.sdma_generations_) &&
         retry.model_ == model && retry.notification_.generation_ == notification.generation_ &&
         retry.notification_.reset_epoch_ == notification.reset_epoch_ &&
         retry.notification_.byte_offset_ == notification.byte_offset_;
}

void GpuPciDevice::enqueue_doorbell_retry(const DoorbellNotification &notification,
                                          IpBlockModel *model, simdojo::Tick now,
                                          simdojo::Tick backoff) {
  if (model == nullptr) {
    return;
  }
  if (now == simdojo::kMaxTick) {
    return;
  }
  const simdojo::Tick bounded_backoff = std::min(backoff, kMaximumDoorbellRetryBackoff);
  const simdojo::Tick ready_tick = add_ticks_saturated(now, bounded_backoff);
  simdojo::Tick scheduled_tick = ready_tick;
  bool wake = false;
  {
    const std::lock_guard lock(doorbell_inbox_mutex_);
    if (!doorbell_admission_open_ || notification.reset_epoch_ != doorbell_reset_epoch_) {
      return;
    }
    const std::deque<DoorbellRetry>::iterator duplicate =
        std::ranges::find_if(doorbell_retry_inbox_, [&](const DoorbellRetry &retry) {
          return same_doorbell_retry_target(retry, notification, model);
        });
    simdojo::Tick candidate_tick = ready_tick;
    if (duplicate != doorbell_retry_inbox_.end()) {
      duplicate->notification_.value_ =
          std::max(duplicate->notification_.value_, notification.value_);
      duplicate->notification_.width_ = notification.width_;
      duplicate->backoff_ = std::min(duplicate->backoff_, bounded_backoff);
      duplicate->ready_tick_ = std::min(duplicate->ready_tick_, ready_tick);
      candidate_tick = duplicate->ready_tick_;
    } else {
      auto &retry =
          doorbell_retry_inbox_.emplace_back(notification, model, bounded_backoff, ready_tick);
      // A delivered user doorbell has recorded its producer. Poll the old
      // generation without holding admission open across a guest dequeue.
      // Kernel-ring retries still check their live binding before submission.
      if (model != hqd_ || (notification.hqd_queue_ && notification.hqd_queue_->user_queue)) {
        retry.notification_.hqd_queue_.reset();
      }
    }
    if (engine() != nullptr &&
        (!doorbell_retry_wake_tick_ || candidate_tick < *doorbell_retry_wake_tick_)) {
      doorbell_retry_wake_tick_ = candidate_tick;
      scheduled_tick = candidate_tick;
      wake = true;
    }
  }
  if (wake) {
    schedule_event(&doorbell_retry_event_, scheduled_tick);
  }
}

void GpuPciDevice::discard_doorbell_retry(const DoorbellNotification &notification,
                                          IpBlockModel *model) {
  const std::lock_guard lock(doorbell_inbox_mutex_);
  std::erase_if(doorbell_retry_inbox_, [&](const DoorbellRetry &retry) {
    return same_doorbell_retry_target(retry, notification, model);
  });
}

void GpuPciDevice::drain_doorbell_inbox(simdojo::Tick now) {
  drain_sdma_pci_effects();
  std::deque<DoorbellNotification> notifications;
  {
    const std::lock_guard lock(doorbell_inbox_mutex_);
    notifications.swap(doorbell_inbox_);
    doorbell_wake_pending_ = false;
  }

  for (const DoorbellNotification &notification : notifications) {
    const std::shared_ptr<simdojo::PciTransportSession> session = notification.session_.lock();
    if (session == nullptr || session->generation() != notification.generation_) {
      continue;
    }
    simdojo::PciTransportSession::OperationLease lease = session->acquire();
    FrontendOperationLease frontend = acquire_frontend_operation(notification.reset_epoch_);
    if (!lease || transport_session() != session || !frontend) {
      continue;
    }

    for (const OwnedBlockModel &owned : models_) {
      const DoorbellDisposition disposition = submit_doorbell(notification, *owned.model_);
      if (disposition == DoorbellDisposition::Retry) {
        enqueue_doorbell_retry(notification, owned.model_.get(), now, 1);
      } else if (disposition != DoorbellDisposition::Ignored) {
        discard_doorbell_retry(notification, owned.model_.get());
      }
    }
  }
}

void GpuPciDevice::drain_doorbell_retry_inbox(simdojo::Tick now, bool ignore_ready) {
  drain_sdma_pci_effects();
  std::deque<DoorbellRetry> retries;
  {
    const std::lock_guard lock(doorbell_inbox_mutex_);
    if (doorbell_retry_wake_tick_ && *doorbell_retry_wake_tick_ <= now) {
      doorbell_retry_wake_tick_.reset();
    }
    retries.swap(doorbell_retry_inbox_);
  }

  std::deque<DoorbellRetry> deferred;
  for (DoorbellRetry &retry : retries) {
    if (!ignore_ready && retry.ready_tick_ > now) {
      deferred.push_back(std::move(retry));
      continue;
    }

    const DoorbellNotification &notification = retry.notification_;
    const std::shared_ptr<simdojo::PciTransportSession> session = notification.session_.lock();
    if (session == nullptr || session->generation() != notification.generation_) {
      continue;
    }
    simdojo::PciTransportSession::OperationLease lease = session->acquire();
    FrontendOperationLease frontend = acquire_frontend_operation(notification.reset_epoch_);
    if (!lease || transport_session() != session || !frontend) {
      continue;
    }

    const DoorbellDisposition disposition = submit_doorbell(notification, *retry.model_);
    if (disposition == DoorbellDisposition::Retry) {
      if (now == simdojo::kMaxTick) {
        continue;
      }
      retry.backoff_ = std::min(retry.backoff_ * 2, kMaximumDoorbellRetryBackoff);
      retry.ready_tick_ = add_ticks_saturated(now, retry.backoff_);
      deferred.push_back(std::move(retry));
    }
  }

  if (deferred.empty()) {
    return;
  }

  simdojo::Tick next_tick = simdojo::kMaxTick;
  bool wake = false;
  {
    const std::lock_guard lock(doorbell_inbox_mutex_);
    if (!doorbell_admission_open_) {
      return;
    }
    for (DoorbellRetry &retry : deferred) {
      if (retry.notification_.reset_epoch_ != doorbell_reset_epoch_) {
        continue;
      }
      const std::deque<DoorbellRetry>::iterator duplicate =
          std::ranges::find_if(doorbell_retry_inbox_, [&](const DoorbellRetry &candidate) {
            return same_doorbell_retry_target(candidate, retry.notification_, retry.model_);
          });
      if (duplicate == doorbell_retry_inbox_.end()) {
        next_tick = std::min(next_tick, retry.ready_tick_);
        doorbell_retry_inbox_.push_back(std::move(retry));
        continue;
      }
      duplicate->notification_.value_ =
          std::max(duplicate->notification_.value_, retry.notification_.value_);
      duplicate->notification_.width_ = retry.notification_.width_;
      duplicate->backoff_ = std::min(duplicate->backoff_, retry.backoff_);
      duplicate->ready_tick_ = std::min(duplicate->ready_tick_, retry.ready_tick_);
      next_tick = std::min(next_tick, duplicate->ready_tick_);
    }
    if (engine() != nullptr && next_tick != simdojo::kMaxTick &&
        (!doorbell_retry_wake_tick_ || next_tick < *doorbell_retry_wake_tick_)) {
      doorbell_retry_wake_tick_ = next_tick;
      wake = true;
    }
  }
  if (wake) {
    schedule_event(&doorbell_retry_event_, next_tick);
  }
}

void GpuPciDevice::drain_doorbell_inbox_for_test() {
  if (engine() != nullptr) {
    return;
  }
  bool normal_work = false;
  {
    const std::lock_guard lock(doorbell_inbox_mutex_);
    normal_work = !doorbell_inbox_.empty();
  }
  if (normal_work) {
    drain_doorbell_inbox(0);
  } else {
    drain_doorbell_retry_inbox(0, true);
  }

  // Shutdown may begin once the admitted doorbell observer returns. Keep the
  // frontend attached while this test-only owner drain inspects SDMA state.
  {
    const auto frontend = acquire_frontend_operation();
    if (frontend && hqd_) {
      (void)hqd_->retry_dequeues();
    }
  }
  const std::lock_guard reset_lock(doorbell_reset_mutex_);
  if (soc_ == nullptr || soc_->sdma_queue_scheduler().active_queues() == 0) {
    return;
  }

  // Let the asynchronous SDMA owner post packet side effects and final queue
  // progress, then apply both on this owner thread. The scheduler, not this
  // frontend, retries a retained packet after an unavailable side effect.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
  uint32_t idle_rounds = 0;
  bool observed_sdma_message = false;
  while (std::chrono::steady_clock::now() < deadline) {
    bool has_message = false;
    {
      const std::lock_guard lock(sdma_effect_mutex_);
      has_message = !sdma_effect_inbox_.empty() || !sdma_progress_inbox_.empty();
    }
    if (has_message) {
      observed_sdma_message = true;
      idle_rounds = 0;
      drain_sdma_pci_effects();
      continue;
    }
    if (observed_sdma_message && ++idle_rounds >= 20) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

bool GpuPciDevice::synchronize_sdma_queue_for_test(uint32_t engine) {
  if (engine >= 2 || soc_ == nullptr) {
    return false;
  }
  return soc_->sdma_queue_scheduler().synchronize_queue_for_test(
      0, 0xffff0000u | engine, [this]() { drain_sdma_pci_effects(); });
}

void GpuPciDevice::close_doorbell_admission_for_reset() {
  std::unique_lock lock(doorbell_inbox_mutex_);
  doorbell_admission_open_ = false;
  ++doorbell_reset_epoch_;
  if (doorbell_reset_epoch_ == 0) {
    ++doorbell_reset_epoch_;
  }
  if ((!doorbell_inbox_.empty() || !doorbell_retry_inbox_.empty()) && soc_ && soc_->statistics())
    soc_->statistics()->value.mark_incomplete();
  doorbell_inbox_.clear();
  doorbell_retry_inbox_.clear();
  doorbell_retry_wake_tick_.reset();
  doorbell_wake_pending_ = false;
  // SDMA cancellation takes sdma_effect_mutex_. Drop the doorbell lock first:
  // admitted SDMA work can finish a frontend lease while cancellation closes
  // its mailbox, and releasing that lease takes doorbell_inbox_mutex_.
  lock.unlock();
  cancel_sdma_pci_effects();
  lock.lock();
  doorbell_idle_.wait(lock, [this]() { return active_frontend_operations_ == 0; });
}

void GpuPciDevice::reopen_doorbell_admission_after_reset() {
  {
    const std::lock_guard lock(doorbell_inbox_mutex_);
    doorbell_admission_open_ = true;
  }
  const std::lock_guard lock(sdma_effect_mutex_);
  sdma_effect_admission_open_ = true;
}

bool GpuPciDevice::read_vram(uint64_t offset, std::span<std::byte> bytes) {
  return vram_.has_value() && vram_->read_all(bytes, offset);
}

bool GpuPciDevice::write_vram(uint64_t offset, std::span<const std::byte> bytes) {
  if (!vram_.has_value() || !vram_->write_all(bytes, offset)) {
    return false;
  }
  if (soc_ != nullptr) {
    soc_->cache_coherence()->publish_local_backing_write(offset, bytes.size());
  }
  return true;
}

amdgpu::AtomicLoadResult GpuPciDevice::atomic_load_vram(uint64_t offset, uint32_t width) {
  if (!vram_.has_value()) {
    return {.outcome = amdgpu::VmAccessOutcome::Unavailable};
  }
  const std::optional<VramAtomicLoadResult> result = vram_->atomic_load(offset, width);
  if (!result.has_value()) {
    return {.outcome = amdgpu::VmAccessOutcome::Faulted};
  }
  return {.outcome = amdgpu::VmAccessOutcome::Complete, .value = result->value};
}

amdgpu::VmAccessOutcome GpuPciDevice::atomic_store_vram(uint64_t offset, uint32_t width,
                                                        uint64_t value) {
  if (!vram_.has_value()) {
    return amdgpu::VmAccessOutcome::Unavailable;
  }
  if (!vram_->atomic_store(offset, width, value)) {
    return amdgpu::VmAccessOutcome::Faulted;
  }
  if (soc_ != nullptr) {
    soc_->cache_coherence()->publish_local_backing_write(offset, width);
  }
  return amdgpu::VmAccessOutcome::Complete;
}

amdgpu::AtomicCompareExchangeResult GpuPciDevice::compare_exchange_vram(uint64_t offset,
                                                                        uint32_t width,
                                                                        uint64_t expected,
                                                                        uint64_t desired) {
  if (!vram_.has_value()) {
    return {.outcome = amdgpu::VmAccessOutcome::Unavailable};
  }
  const std::optional<VramAtomicCompareExchangeResult> result =
      vram_->compare_exchange(offset, width, expected, desired);
  if (!result.has_value()) {
    return {.outcome = amdgpu::VmAccessOutcome::Faulted};
  }
  if (result->exchanged && soc_ != nullptr) {
    soc_->cache_coherence()->publish_local_backing_write(offset, width);
  }
  return {.outcome = amdgpu::VmAccessOutcome::Complete,
          .observed = result->observed,
          .exchanged = result->exchanged};
}

bool GpuPciDevice::read_register(uint64_t byte_offset, uint32_t &value) {
  const std::lock_guard command_lock(register_command_mutex_);
  if (!registers_.holds(byte_offset)) {
    return false;
  }
  value = registers_.value(byte_offset);
  return true;
}

bool GpuPciDevice::write_register(uint64_t byte_offset, uint32_t value) {
  std::function<void()> completion;
  {
    const std::lock_guard command_lock(register_command_mutex_);
    if (!store_register(byte_offset, value, completion)) {
      return false;
    }
  }
  if (completion) {
    completion();
  }
  return true;
}

bool GpuPciDevice::store_register(uint64_t byte_offset, uint32_t value,
                                  std::function<void()> &completion) {
  if (!registers_.holds(byte_offset)) {
    return false;
  }
  if (registers_.modelled(byte_offset) && !registers_.read_only(byte_offset)) {
    if (!registers_.store(byte_offset, value)) {
      return false;
    }
    for (const OwnedBlockModel &owned : models_) {
      if (auto change = owned.model_->begin_register_write(byte_offset, value, *this)) {
        const std::lock_guard lock(doorbell_inbox_mutex_);
        if (!doorbell_admission_open_) {
          // Reset now owns the staged register state.
          return true;
        }
        completion = [this, epoch = doorbell_reset_epoch_, change = std::move(change)] {
          if (auto frontend = acquire_frontend_operation(epoch)) {
            change();
          }
        };
      }
    }
    if (sdma_ != nullptr) {
      const auto disabled = sdma_->observe_ring_control(byte_offset);
      if (disabled) {
        if (auto state = std::exchange(driver_sdma_states_[*disabled], {}).lock()) {
          state->ring_stop_.request_stop();
          state->cancel();
          completion = [this, engine = *disabled, state = std::move(state)] {
            finish_sdma_disable(engine, *state);
          };
        }
      }
    }
  }
  return true;
}

void GpuPciDevice::finish_sdma_disable(uint32_t engine, SdmaPciCallbackState &state) {
  const FrontendOperationLease frontend = acquire_frontend_operation(state.reset_epoch_);
  if (!frontend) {
    // A whole-device reset took responsibility for this epoch's queues.
    return;
  }
  // The worker can need the VFIO lock for its last DMA. An admitted
  // callback can need either VFIO or the register lock. Drain both before
  // a replacement binding can use the same backing or interrupt ring.
  amdgpu::QueueHandle handle;
  {
    const std::lock_guard command_lock(register_command_mutex_);
    if (sdma_->bound_ring_generation(engine) != state.ring_generation_) {
      return;
    }
    handle = sdma_->ring_handle(engine);
  }
  if (handle) {
    (void)soc_->queue_registry().unregister_queue(handle, amdgpu::QueueCloseMode::ForceCancel);
  }
  const std::lock_guard dispatch_lock(state.dispatch_mutex_);
  const std::lock_guard command_lock(register_command_mutex_);
  sdma_->finish_disable(engine, handle);
}

bool GpuPciDevice::program_shader_apertures(uint32_t vmid, uint64_t shared_base,
                                            uint64_t shared_limit, uint64_t private_base,
                                            uint64_t private_limit) {
  if (soc_ == nullptr) {
    return false;
  }
  soc_->set_vmid_apertures(vmid, shared_base, shared_limit, private_base, private_limit);
  return true;
}

void GpuPciDevice::reset_mode2() {
  // The driver retains its PCI binding, MSI-X programming and BAR mappings
  // across this command. Drain device operations outside the register lock so
  // an admitted SDMA register access can finish while the SMU reports busy.
  const std::lock_guard reset_lock(doorbell_reset_mutex_);
  {
    const std::lock_guard command_lock(register_command_mutex_);
    if (!smu_->mode2_pending()) {
      return;
    }
  }
  StatisticsReset statistics_reset =
      soc_ && soc_->statistics() ? soc_->statistics()->value.observe_reset(
                                       soc_->statistics_gpu_index(), StatisticsReset::Kind::Mode2)
                                 : StatisticsReset{};
  close_doorbell_admission_for_reset();
  if (soc_ != nullptr) {
    soc_->mark_statistics_incomplete_if_pending();
  }
  util::StringDiagnostic diagnostic;
  const bool success = reset_asic_state(diagnostic.emitter(), smu_).succeeded();
  if (!success) {
    util::Logger::warn(std::format("{}: MODE2 reset failed: {}", name(), diagnostic.message()));
  }
  reopen_doorbell_admission_after_reset();
  const std::lock_guard command_lock(register_command_mutex_);
  smu_->finish_mode2(success);
  if (success) {
    statistics_reset.complete();
  }
}

util::Result GpuPciDevice::reset_asic_state(util::DiagnosticEmitter diag, IpBlockModel *preserved) {
  if (!teardown_frontend_queues()) {
    return diag.emit() << "PCI queue state could not be cleared";
  }
  if (soc_ != nullptr) {
    // Retain VMID zero's identity. The resumed driver publishes a new GART.
    if (!soc_->gpu_vm().clear_gart_binding()) {
      return diag.emit() << "VMID-0 GART binding could not be cleared";
    }
    soc_->clear_vmid_apertures();
  }
  {
    const std::lock_guard lock(doorbell_storage_mutex_);
    std::ranges::fill(doorbells_, std::byte{0});
  }
  reset_registers(preserved);
  if (!flushes_answerable_) {
    return diag.emit() << "required GPU registers could not be reset";
  }
  return util::Result::success();
}

util::Result GpuPciDevice::reset(simdojo::ResetKind kind, util::DiagnosticEmitter diag) {
  const std::lock_guard reset_lock(doorbell_reset_mutex_);
  if (!usable_) {
    return diag.emit() << "cannot reset an unusable PCI GPU";
  }
  const StatisticsReset::Kind statistics_kind =
      kind == simdojo::ResetKind::FunctionLevel    ? StatisticsReset::Kind::FunctionLevel
      : kind == simdojo::ResetKind::LostConnection ? StatisticsReset::Kind::LostConnection
                                                   : StatisticsReset::Kind::Bus;
  StatisticsReset statistics_reset =
      soc_ && soc_->statistics()
          ? soc_->statistics()->value.observe_reset(soc_->statistics_gpu_index(), statistics_kind)
          : StatisticsReset{};
  close_doorbell_admission_for_reset();
  if (soc_)
    soc_->mark_statistics_incomplete_if_pending();
  const bool restart_transport = quiesce_transport_session();
  util::Logger::warn(std::format("{}: reset requested, kind {}", name(), static_cast<int>(kind)));
  const util::Result result = reset_asic_state(diag);
  if (!result.succeeded()) {
    if (restart_transport && kind != simdojo::ResetKind::LostConnection) {
      (void)restart_transport_session_after_reset();
    }
    reopen_doorbell_admission_after_reset();
    return result;
  }
  std::ranges::fill(msix_table_, std::byte{0});
  // Real hardware reserves the discovery table. Our writable VRAM can be
  // mapped by the client, so restore the table before another guest binds.
  if (!publish_discovery_table()) {
    util::Logger::warn(std::format("{}: the discovery table could not be restored, so a driver "
                                   "binding after this reset will refuse the device",
                                   name()));
  }
  if (restart_transport && kind != simdojo::ResetKind::LostConnection &&
      !restart_transport_session_after_reset()) {
    (void)restart_transport_session_after_reset();
    reopen_doorbell_admission_after_reset();
    return diag.emit() << "PCI transport session could not be restarted after reset";
  }
  reopen_doorbell_admission_after_reset();
  statistics_reset.complete();
  return util::Result::success();
}

} // namespace rocjitsu
