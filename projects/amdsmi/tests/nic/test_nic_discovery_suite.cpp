// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * Hardware-independent unit tests for NIC vendor-subsystem driver detection.
 * Driver sysfs paths are redirected to a tmpdir tree, so these run root-free
 * with no live NIC and validate role->path mapping, not any real device.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "nic_check.h"
#include "smi_nic.h"
#include "smi_nic_interface.h"
#include "smi_nic_log.h"
#include "smi_nic_subsystem.h"
#include "smi_nic_system.h"
#include "smi_pci_topology.h"
#include "vendors/amd/ualoe_subsystem.h"
#include "vendors/broadcom/broadcom_subsystem.h"
#include "vendors/pensando/pensando_subsystem.h"

// amdsmi_unified declares smi_nic_create_context(ctx); the shared shim must stay call-compatible.
static_assert(
    std::is_same_v<decltype(&smi_nic_create_context), smi_nic_status_t (*)(smi_nic_ctx_t*)>,
    "smi_nic_create_context must take only the context pointer, as in amdsmi_unified");

namespace fs = std::filesystem;

using nic_test::check;

// Creates a unique tmp sysfs root; pair it with a TmpRootGuard_t.
static fs::path make_tmp_root() {
  fs::path base = fs::temp_directory_path() / "amdsmi_nic_disc_XXXXXX";
  std::string tmpl = base.string();
  char* buf = tmpl.data();
  if (!mkdtemp(buf)) {
    std::perror("mkdtemp");
    std::exit(2);
  }
  return fs::path(buf);
}

// Removes the tree on scope exit, so a failed check or throw cannot leak it.
class TmpRootGuard_t {
 public:
  explicit TmpRootGuard_t(fs::path root) : m_root(std::move(root)) {}
  ~TmpRootGuard_t() {
    auto ec = std::error_code{};
    fs::remove_all(m_root, ec);
  }
  TmpRootGuard_t(const TmpRootGuard_t&) = delete;
  TmpRootGuard_t& operator=(const TmpRootGuard_t&) = delete;

 private:
  fs::path m_root;
};

// Builds root/sys/{class/net/<iface>, bus/pci/devices/<bdf>} such that
// <iface>/device resolves to the pci device dir, the device advertises
// <vendor_hex>/<device_hex>, and its driver symlink points at <driver>.
static void make_fake_netdev(const fs::path& root, const std::string& iface, const std::string& bdf,
                             const std::string& vendor_hex, const std::string& device_hex,
                             const std::string& driver) {
  fs::path pci_dev = root / "sys/bus/pci/devices" / bdf;
  fs::create_directories(pci_dev);
  std::ofstream(pci_dev / "vendor") << vendor_hex << "\n";
  std::ofstream(pci_dev / "device") << device_hex << "\n";

  fs::path driver_dir = root / "sys/bus/pci/drivers" / driver;
  fs::create_directories(driver_dir);
  fs::create_symlink(fs::path("../../devices") / bdf, driver_dir / bdf);
  fs::create_symlink(fs::path("../drivers") / driver, pci_dev / "driver");

  fs::path net_dev = root / "sys/class/net" / iface;
  fs::create_directories(net_dev);
  fs::create_symlink(fs::path("../../../bus/pci/devices") / bdf, net_dev / "device");
}

// Adds a second netdev whose device link resolves to a PCI function make_fake_netdev already
// built, the way a physical function and its switchdev representors share one function.
static void make_fake_netdev_alias(const fs::path& root, const std::string& iface,
                                   const std::string& bdf) {
  fs::path net_dev = root / "sys/class/net" / iface;
  fs::create_directories(net_dev);
  fs::create_symlink(fs::path("../../../bus/pci/devices") / bdf, net_dev / "device");
}

// Builds root/sys/bus/pci/devices/<bdf> advertising <vendor_hex>/<device_hex>
// with no netdev and no downstream port -- models a fwctl-only card.
static void make_fake_pci_device(const fs::path& root, const std::string& bdf,
                                 const std::string& vendor_hex, const std::string& device_hex) {
  fs::path pci_dev = root / "sys/bus/pci/devices" / bdf;
  fs::create_directories(pci_dev);
  std::ofstream(pci_dev / "vendor") << vendor_hex << "\n";
  std::ofstream(pci_dev / "device") << device_hex << "\n";
}

// Builds the real Pensando shape: upstream bridge -> intermediate 0x1001 bridge
// -> ionic port, with sys/bus/pci/devices/<bdf> symlinked into sys/devices the
// way the kernel does it. downstream_port() proves ancestry off the resolved
// path, so the nesting has to be genuine for the port to attach.
static std::vector<std::string> g_log_lines;
static void capture_log(const std::string& msg) { g_log_lines.push_back(msg); }

static bool has_log_line_with(const std::string& needle) {
  for (const auto& line : g_log_lines) {
    if (line.find(needle) != std::string::npos) {
      return true;
    }
  }
  return false;
}

static void make_fake_pci_tree(const fs::path& root, const std::string& domain,
                               const std::string& bridge_bdf, const std::string& bridge_dev,
                               const std::string& mid_bdf, const std::string& port_bdf,
                               const std::string& iface) {
  fs::path bridge = root / "sys/devices" / ("pci" + domain) / bridge_bdf;
  fs::path mid = bridge / mid_bdf;
  fs::path port = mid / port_bdf;
  fs::create_directories(port);

  auto write_ids = [](const fs::path& dir, const std::string& device_hex) {
    std::ofstream(dir / "vendor") << "0x1dd8\n";
    std::ofstream(dir / "device") << device_hex << "\n";
  };
  write_ids(bridge, bridge_dev);
  write_ids(mid, "0x1001");
  write_ids(port, "0x1002");

  fs::path bus = root / "sys/bus/pci/devices";
  fs::create_directories(bus);
  fs::create_symlink(bridge, bus / bridge_bdf);
  fs::create_symlink(mid, bus / mid_bdf);
  fs::create_symlink(port, bus / port_bdf);

  fs::path net = root / "sys/class/net" / iface;
  fs::create_directories(net);
  fs::create_symlink(port, net / "device");
}

// Emits a minimal PCI VPD image (identifier + VPD-R carrying PN/SN) into
// <dir>/vpd, using the resource-tag layout parse_pci_vpd walks.
static void write_fake_vpd(const fs::path& dir, const std::string& product, const std::string& part,
                           const std::string& serial) {
  auto put_large = [](std::vector<uint8_t>& v, uint8_t item, const std::vector<uint8_t>& data) {
    v.push_back(static_cast<uint8_t>(0x80 | item));
    v.push_back(static_cast<uint8_t>(data.size() & 0xff));
    v.push_back(static_cast<uint8_t>((data.size() >> 8) & 0xff));
    v.insert(v.end(), data.begin(), data.end());
  };
  auto put_keyword = [](std::vector<uint8_t>& v, const char* key, const std::string& val) {
    v.push_back(static_cast<uint8_t>(key[0]));
    v.push_back(static_cast<uint8_t>(key[1]));
    v.push_back(static_cast<uint8_t>(val.size()));
    v.insert(v.end(), val.begin(), val.end());
  };

  // An empty argument omits the field, so a caller can model a partial image.
  std::vector<uint8_t> vpd_r;
  if (!part.empty()) {
    put_keyword(vpd_r, "PN", part);
  }
  if (!serial.empty()) {
    put_keyword(vpd_r, "SN", serial);
  }

  std::vector<uint8_t> img;
  if (!product.empty()) {
    put_large(img, 0x02, std::vector<uint8_t>(product.begin(), product.end()));
  }
  put_large(img, 0x10, vpd_r);
  img.push_back(0x78);

  std::ofstream out(dir / "vpd", std::ios::binary);
  out.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
}

// A stand-in plugin reporting AMD, the vendor Pensando already reports. It
// answers driver_loaded affirmatively only for the BDF it discovered, so a
// lookup that reaches the wrong plugin is observable as a false.
class StubAmdSubsystem : public SmiNicSubsystem {
 public:
  explicit StubAmdSubsystem(std::string bdf) : bdf_(std::move(bdf)) {}

  void discover(const std::string&, const std::string&,
                std::shared_ptr<amd::smi::nic::transport::NicTransport>) override {
    nics_.clear();
    nics_.push_back(std::make_unique<SmiNic>("", bdf_, NicType::Fabric, "", "", NicVendor::AMD,
                                             NicProduct::AINIC));
  }

  NicVendor vendor() const override { return NicVendor::AMD; }

  const std::vector<std::unique_ptr<SmiNic>>& get_nics() const override { return nics_; }

 private:
  bool driver_loaded(const std::string& bdf, DriverType) const override { return bdf == bdf_; }
  auto driver_loaded(DriverType) const -> bool override { return true; }

  std::string bdf_;
  std::vector<std::unique_ptr<SmiNic>> nics_;
};

namespace pci = amd::smi::nic::pci;

// One device in a fake PCI tree: its directory nests under the parents named by `chain`, and the
// bus/pci/devices symlink points at it the way sysfs does.
static void make_pci_device(const fs::path& root, const std::vector<std::string>& chain,
                            const std::string& bdf, std::optional<int> numa_node) {
  auto device_dir = root / "devices" / "pci0000:00";
  for (const auto& parent : chain) {
    device_dir /= parent;
  }
  device_dir /= bdf;
  fs::create_directories(device_dir);
  fs::create_directories(root / "bus/pci/devices");
  fs::create_directory_symlink(device_dir, root / "bus/pci/devices" / bdf);
  if (numa_node.has_value()) {
    std::ofstream(device_dir / "numa_node") << numa_node.value() << "\n";
  }
}

static void test_pci_bdf_round_trip() {
  check("a packed BDF formats as dddd:bb:dd.f",
        pci::format_bdf(0x10000 | (0x03 << 8) | 3) == "0001:03:00.3");
  check("a valid BDF is accepted", pci::is_valid_bdf("0000:e1:00.0"));
  check("a short BDF is rejected", !pci::is_valid_bdf("e1:00.0"));
  check("a BDF with a bad separator is rejected", !pci::is_valid_bdf("0000:e1:00:0"));
}

static void test_pci_topology_follows_the_sysfs_tree() {
  std::cout << "\nPCI topology: parent, switch and NUMA lookups on a fake tree\n";
  const auto root_dir = make_tmp_root();
  TmpRootGuard_t root_guard(root_dir);
  const auto pci_root = (root_dir / "bus/pci/devices").string();

  // Root port 00:01.0 holds a switch (01:00.0) with two downstream ports; a second root port
  // 00:02.0 holds one endpoint; domain 0001 is a different NUMA node.
  make_pci_device(root_dir, {}, "0000:00:01.0", 0);
  make_pci_device(root_dir, {"0000:00:01.0"}, "0000:01:00.0", 0);
  make_pci_device(root_dir, {"0000:00:01.0", "0000:01:00.0"}, "0000:02:00.0", 0);
  make_pci_device(root_dir, {"0000:00:01.0", "0000:01:00.0"}, "0000:02:01.0", 0);
  make_pci_device(root_dir, {"0000:00:01.0", "0000:01:00.0", "0000:02:00.0"}, "0000:03:00.0", 0);
  make_pci_device(root_dir, {"0000:00:01.0", "0000:01:00.0", "0000:02:01.0"}, "0000:04:00.0", 0);
  make_pci_device(root_dir, {}, "0000:00:02.0", 0);
  make_pci_device(root_dir, {"0000:00:02.0"}, "0000:05:00.0", 0);
  make_pci_device(root_dir, {}, "0001:00:01.0", 1);
  make_pci_device(root_dir, {"0001:00:01.0"}, "0001:01:00.0", 1);
  make_pci_device(root_dir, {"0000:00:02.0"}, "0000:06:00.0", std::nullopt);
  make_pci_device(root_dir, {"0000:00:02.0"}, "0000:07:00.0", -1);

  check(
      "the parent of an endpoint is its downstream port",
      pci::get_pcie_parent("0000:03:00.0", pci_root) == std::optional<std::string>("0000:02:00.0"));
  check("a root port has no parent", !pci::get_pcie_parent("0000:00:01.0", pci_root).has_value());
  check("a device missing from sysfs has no parent",
        !pci::get_pcie_parent("0000:aa:00.0", pci_root).has_value());
  check("ancestors run from the nearest up to the root port",
        pci::get_pcie_ancestors("0000:03:00.0", pci_root) ==
            (std::vector<std::string>{"0000:02:00.0", "0000:01:00.0", "0000:00:01.0"}));

  check("two endpoints behind one switch share it",
        pci::is_same_pcie_switch("0000:03:00.0", "0000:04:00.0", pci_root));
  check("endpoints under different root ports do not share a switch",
        !pci::is_same_pcie_switch("0000:03:00.0", "0000:05:00.0", pci_root));
  check("a root port alone is the root complex, not a switch",
        !pci::is_same_pcie_switch("0000:05:00.0", "0000:06:00.0", pci_root));

  check("NUMA node is read from the device", pci::get_numa_node("0001:01:00.0", pci_root) == 1);
  check("a device without a numa_node file has none",
        !pci::get_numa_node("0000:06:00.0", pci_root).has_value());
  check("a NUMA node of -1 means unknown",
        !pci::get_numa_node("0000:07:00.0", pci_root).has_value());
  check("a NIC object reports its link type to another device",
        SmiNic("", "0000:03:00.0").link_type(0x400, pci_root) == pci::LinkType_t::Pcie);

  check("the same switch is a PCIe link",
        pci::get_link_type("0000:03:00.0", "0000:04:00.0", pci_root) == pci::LinkType_t::Pcie);
  check("different switches on one NUMA node are a NUMA link",
        pci::get_link_type("0000:03:00.0", "0000:05:00.0", pci_root) == pci::LinkType_t::Numa);
  check("different NUMA nodes are a cross-NUMA link",
        pci::get_link_type("0000:03:00.0", "0001:01:00.0", pci_root) == pci::LinkType_t::Xnuma);
  check("an unreadable NUMA node leaves the link unknown",
        pci::get_link_type("0000:03:00.0", "0000:06:00.0", pci_root) == pci::LinkType_t::Unknown);
  check("an invalid BDF leaves the link unknown",
        pci::get_link_type("0000:03:00.0", "garbage", pci_root) == pci::LinkType_t::Unknown);
}

int main() {
  test_pci_bdf_round_trip();
  test_pci_topology_follows_the_sysfs_tree();
  const std::string bdf = "0000:c1:00.0";
  fs::path root = make_tmp_root();
  TmpRootGuard_t root_guard(root);

  // Populate ONLY the ionic (Main) driver dir with a symlink named after the BDF.
  fs::path ionic_dir = root / "sys/bus/pci/drivers/ionic";
  fs::create_directories(ionic_dir);
  fs::create_symlink("../../../devices/pci/" + bdf, ionic_dir / bdf);

  SmiNicSubsystemPensando pensando(root.string());
  SmiNicSubsystem& sub = pensando;

  // Main role must resolve against the ionic dir we populated.
  check("pensando Main driver detected", sub.driver_loaded(bdf, DriverType::Main));
  // A different BDF must not match.
  check("pensando Main driver absent for other bdf",
        !sub.driver_loaded("0000:c1:00.1", DriverType::Main));
  // Rdma role hits a different (unpopulated) path -> proves the roles diverge.
  check("pensando Rdma driver absent (dir not present)", !sub.driver_loaded(bdf, DriverType::Rdma));

  // The BDF-less overload only asks whether the vendor's driver directory exists.
  check("pensando Main driver present without a bdf", sub.driver_loaded(DriverType::Main));
  check("pensando Rdma driver absent without a bdf", !sub.driver_loaded(DriverType::Rdma));
  const auto empty_root = make_tmp_root();
  TmpRootGuard_t empty_root_guard(empty_root);
  SmiNicSubsystemPensando pensando_without_driver(empty_root.string());
  check("pensando Main driver absent when no driver dir exists",
        !static_cast<SmiNicSubsystem&>(pensando_without_driver).driver_loaded(DriverType::Main));

  // A dangling entry must not hide a valid one listed after it. Directory order is
  // filesystem-defined, so pick a name for the valid link that this filesystem lists second.
  const std::string aux_bdf = "0000:c2:00.0";
  const fs::path dangling_aux_dir = root / "sys/bus/auxiliary/drivers/ionic_rdma.rdma";
  const fs::path dangling_aux_dev = root / "sys/devices/pci" / aux_bdf / "aux";
  fs::create_directories(dangling_aux_dir);
  fs::create_directories(dangling_aux_dev);
  fs::create_symlink(root / "sys/devices/pci/gone", dangling_aux_dir / "dangling");
  bool is_good_listed_second = false;
  for (int attempt = 0; (attempt < 64) && !is_good_listed_second; ++attempt) {
    const auto good_name = "good" + std::to_string(attempt);
    fs::create_symlink(dangling_aux_dev, dangling_aux_dir / good_name);
    for (const auto& entry : fs::directory_iterator(dangling_aux_dir)) {
      if (entry.path().filename() == "dangling") {
        is_good_listed_second = true;
      } else if (entry.path().filename() == good_name) {
        break;
      }
    }
    if (!is_good_listed_second) {
      fs::remove(dangling_aux_dir / good_name);
    }
  }
  check("aux dir lists the dangling entry before the valid one", is_good_listed_second);
  check("pensando Rdma driver found past a dangling entry",
        sub.driver_loaded(aux_bdf, DriverType::Rdma));

  // ---- Broadcom driver_loaded (mirrors the Pensando role->path checks) ----
  const std::string bnxt_bdf = "0000:e1:00.0";
  fs::path bnxt_dir = root / "sys/bus/pci/drivers/bnxt_en";
  fs::create_directories(bnxt_dir);
  fs::create_symlink("../../../devices/pci/" + bnxt_bdf, bnxt_dir / bnxt_bdf);

  SmiNicSubsystemBroadcom broadcom(root.string());
  SmiNicSubsystem& bsub = broadcom;
  check("broadcom Main driver detected", bsub.driver_loaded(bnxt_bdf, DriverType::Main));
  check("broadcom Main driver absent for other bdf",
        !bsub.driver_loaded("0000:e1:00.1", DriverType::Main));
  check("broadcom Rdma driver absent (dir not present)",
        !bsub.driver_loaded(bnxt_bdf, DriverType::Rdma));

  // ---- Broadcom discover(): netdev-walk bound to bnxt_en, vendor 0x14e4 ----
  fs::path disc_root = make_tmp_root();
  TmpRootGuard_t disc_root_guard(disc_root);
  make_fake_netdev(disc_root, "bnxt_test0", "0000:e1:00.0", "0x14e4", "0x1750", "bnxt_en");
  // Broadcom vendor but wrong driver -> must be ignored.
  make_fake_netdev(disc_root, "bnxt_legacy", "0000:e1:00.1", "0x14e4", "0x16d7", "tg3");
  // Non-Broadcom vendor -> must be ignored.
  make_fake_netdev(disc_root, "intel0", "0000:e2:00.0", "0x8086", "0x1572", "i40e");

  SmiNicSubsystemBroadcom disc;
  disc.discover((disc_root / "sys/bus/pci/devices").string(),
                (disc_root / "sys/class/net").string(), nullptr);
  const auto& bnics = disc.get_nics();
  check("broadcom discover finds exactly one bnxt_en NIC", bnics.size() == 1);
  if (bnics.size() == 1) {
    check("broadcom NIC bdf correct", bnics[0]->bdf() == "0000:e1:00.0");
    check("broadcom NIC vendor is Broadcom", bnics[0]->vendor() == NicVendor::Broadcom);
    check("broadcom NIC has one port", bnics[0]->nic_ports_num() == 1);
    check("broadcom port iface correct", bnics[0]->nic_ports().at(0).interface() == "bnxt_test0");
  } else {
    check("broadcom NIC bdf correct", false);
    check("broadcom NIC vendor is Broadcom", false);
    check("broadcom NIC has one port", false);
    check("broadcom port iface correct", false);
  }

  // ---- Broadcom bng_en: the newer driver of the same PCI vendor (BCM57708, 0x1780) ----
  const std::string bng_bdf = "0000:01:00.0";
  fs::path bng_dir = root / "sys/bus/pci/drivers/bng_en";
  fs::create_directories(bng_dir);
  fs::create_symlink("../../../devices/pci/" + bng_bdf, bng_dir / bng_bdf);
  check("broadcom Main driver detected for a bng_en function",
        bsub.driver_loaded(bng_bdf, DriverType::Main));
  check("broadcom Main driver present without a bdf", bsub.driver_loaded(DriverType::Main));
  check("broadcom Rdma driver absent without a bdf (no aux dir)",
        !bsub.driver_loaded(DriverType::Rdma));

  fs::path bng_disc_root = make_tmp_root();
  TmpRootGuard_t bng_disc_root_guard(bng_disc_root);
  make_fake_netdev(bng_disc_root, "bng_test0", bng_bdf, "0x14e4", "0x1780", "bng_en");
  make_fake_netdev(bng_disc_root, "bnxt_legacy", "0000:01:00.1", "0x14e4", "0x16d7", "tg3");

  SmiNicSubsystemBroadcom bng_disc;
  bng_disc.discover((bng_disc_root / "sys/bus/pci/devices").string(),
                    (bng_disc_root / "sys/class/net").string(), nullptr);
  const auto& bng_nics = bng_disc.get_nics();
  check("broadcom discover finds exactly one bng_en NIC", bng_nics.size() == 1);
  if (bng_nics.size() == 1) {
    check("bng_en NIC bdf correct", bng_nics[0]->bdf() == bng_bdf);
    check("bng_en NIC vendor is Broadcom", bng_nics[0]->vendor() == NicVendor::Broadcom);
  } else {
    check("bng_en NIC bdf correct", false);
    check("bng_en NIC vendor is Broadcom", false);
  }

  // ---- Broadcom: several netdevs on one PCI function are one NIC with several ports ----
  const std::string shared_bdf = "0000:e1:00.0";
  fs::path shared_root = make_tmp_root();
  TmpRootGuard_t shared_root_guard(shared_root);
  make_fake_netdev(shared_root, "pf0vf1", shared_bdf, "0x14e4", "0x1750", "bnxt_en");
  make_fake_netdev_alias(shared_root, "bnxt0", shared_bdf);
  make_fake_netdev_alias(shared_root, "pf0vf0", shared_bdf);

  SmiNicSubsystemBroadcom shared_disc;
  shared_disc.discover((shared_root / "sys/bus/pci/devices").string(),
                       (shared_root / "sys/class/net").string(), nullptr);
  const auto& shared_nics = shared_disc.get_nics();
  check("broadcom netdevs sharing a function are one NIC", shared_nics.size() == 1);
  if (shared_nics.size() == 1) {
    check("shared-function NIC bdf correct", shared_nics[0]->bdf() == shared_bdf);
    check("shared-function NIC keeps every netdev as a port", shared_nics[0]->nic_ports_num() == 3);
    check("shared-function NIC is named after the first netdev by name",
          shared_nics[0]->interface() == "bnxt0");
    if (shared_nics[0]->nic_ports_num() == 3) {
      const auto& shared_ports = shared_nics[0]->nic_ports();
      check("shared-function ports follow netdev name order",
            (shared_ports[0].interface() == "bnxt0") && (shared_ports[1].interface() == "pf0vf0") &&
                (shared_ports[2].interface() == "pf0vf1"));
    }
  } else {
    check("shared-function NIC bdf correct", false);
    check("shared-function NIC keeps every netdev as a port", false);
    check("shared-function NIC is named after the first netdev by name", false);
  }

  // ---- Broadcom: the functions of one PCI device are one NIC, one port per function ----
  // The netdev names are chosen so the lowest function's name sorts last: the NIC must still be
  // named after function 0, not after whichever netdev sorts first.
  fs::path multi_fn_root = make_tmp_root();
  TmpRootGuard_t multi_fn_root_guard(multi_fn_root);
  make_fake_netdev(multi_fn_root, "zz_fn0", "0000:01:00.0", "0x14e4", "0x1780", "bng_en");
  make_fake_netdev(multi_fn_root, "aa_fn1", "0000:01:00.1", "0x14e4", "0x1780", "bng_en");

  SmiNicSubsystemBroadcom multi_fn_disc;
  multi_fn_disc.discover((multi_fn_root / "sys/bus/pci/devices").string(),
                         (multi_fn_root / "sys/class/net").string(), nullptr);
  const auto& multi_fn_nics = multi_fn_disc.get_nics();
  check("broadcom functions of one PCI device are one NIC", multi_fn_nics.size() == 1);
  if (multi_fn_nics.size() == 1) {
    check("multi-function NIC takes the lowest function's bdf",
          multi_fn_nics[0]->bdf() == "0000:01:00.0");
    check("multi-function NIC has one port per function", multi_fn_nics[0]->nic_ports_num() == 2);
    if (multi_fn_nics[0]->nic_ports_num() == 2) {
      const auto& multi_fn_ports = multi_fn_nics[0]->nic_ports();
      // The order comes from SmiNic::add_nic_port, not from discovery: a contract check.
      check("multi-function ports follow function order",
            (multi_fn_ports[0].interface() == "zz_fn0") &&
                (multi_fn_ports[1].interface() == "aa_fn1"));
    }
  } else {
    check("multi-function NIC takes the lowest function's bdf", false);
    check("multi-function NIC has one port per function", false);
  }

  // ---- Broadcom: a function with another device id, such as a VF, is not a port of the PF ----
  fs::path vf_root = make_tmp_root();
  TmpRootGuard_t vf_root_guard(vf_root);
  make_fake_netdev(vf_root, "bnxt_pf", "0000:01:00.0", "0x14e4", "0x1760", "bnxt_en");
  make_fake_netdev(vf_root, "bnxt_vf", "0000:01:00.1", "0x14e4", "0x1761", "bnxt_en");

  SmiNicSubsystemBroadcom vf_disc;
  vf_disc.discover((vf_root / "sys/bus/pci/devices").string(), (vf_root / "sys/class/net").string(),
                   nullptr);
  check("broadcom functions with different device ids are separate NICs",
        vf_disc.get_nics().size() == 2);

  // ---- Broadcom: different PCI devices, or different domains, stay separate NICs ----
  fs::path split_root = make_tmp_root();
  TmpRootGuard_t split_root_guard(split_root);
  make_fake_netdev(split_root, "bnxt_a", "0000:01:00.0", "0x14e4", "0x1760", "bnxt_en");
  make_fake_netdev(split_root, "bnxt_b", "0000:01:01.0", "0x14e4", "0x1760", "bnxt_en");
  make_fake_netdev(split_root, "bnxt_c", "0001:01:00.0", "0x14e4", "0x1760", "bnxt_en");

  SmiNicSubsystemBroadcom split_disc;
  split_disc.discover((split_root / "sys/bus/pci/devices").string(),
                      (split_root / "sys/class/net").string(), nullptr);
  check("broadcom functions on different devices or domains are separate NICs",
        split_disc.get_nics().size() == 3);

  // ---- Broadcom Rdma positive: an aux-driver symlink whose resolved target
  //      passes through /<bdf>/ exercises the is_canonical_match=true branch of
  //      the shared is_driver_bound_to_bdf helper (its most intricate path). ----
  fs::path rdma_root = make_tmp_root();
  TmpRootGuard_t rdma_root_guard(rdma_root);
  const std::string rdma_bdf = "0000:e1:00.0";
  fs::path aux_dev = rdma_root / "sys/bus/pci/devices" / rdma_bdf / "bnxt_en.rdma.0";
  fs::create_directories(aux_dev);
  fs::path aux_drv = rdma_root / "sys/bus/auxiliary/drivers/bnxt_re.rdma";
  fs::create_directories(aux_drv);
  fs::create_symlink("../../../../bus/pci/devices/" + rdma_bdf + "/bnxt_en.rdma.0",
                     aux_drv / "bnxt_en.rdma.0");
  SmiNicSubsystemBroadcom broadcom_rdma(rdma_root.string());
  SmiNicSubsystem& rdma_sub = broadcom_rdma;
  check("broadcom Rdma driver detected (aux symlink through bdf)",
        rdma_sub.driver_loaded(rdma_bdf, DriverType::Rdma));
  check("broadcom Rdma driver absent for other bdf",
        !rdma_sub.driver_loaded("0000:e1:00.1", DriverType::Rdma));

  // ---- Broadcom bng_en Rdma: aux driver bng_re.rdma binds bng_en.rdma.<n> ----
  fs::path bng_rdma_root = make_tmp_root();
  TmpRootGuard_t bng_rdma_root_guard(bng_rdma_root);
  const std::string bng_rdma_bdf = "0000:01:00.0";
  fs::create_directories(bng_rdma_root / "sys/bus/pci/devices" / bng_rdma_bdf / "bng_en.rdma.0");
  fs::path bng_aux_drv = bng_rdma_root / "sys/bus/auxiliary/drivers/bng_re.rdma";
  fs::create_directories(bng_aux_drv);
  fs::create_symlink("../../../../bus/pci/devices/" + bng_rdma_bdf + "/bng_en.rdma.0",
                     bng_aux_drv / "bng_en.rdma.0");
  SmiNicSubsystemBroadcom broadcom_bng_rdma(bng_rdma_root.string());
  SmiNicSubsystem& bng_rdma_sub = broadcom_bng_rdma;
  check("broadcom Rdma driver detected for bng_re.rdma",
        bng_rdma_sub.driver_loaded(bng_rdma_bdf, DriverType::Rdma));
  check("bng_re.rdma absent for other bdf",
        !bng_rdma_sub.driver_loaded("0000:01:00.1", DriverType::Rdma));
  check("broadcom Rdma driver present without a bdf for bng_re.rdma",
        bng_rdma_sub.driver_loaded(DriverType::Rdma));
  check("broadcom Main driver absent without a bdf when only the aux driver exists",
        !bng_rdma_sub.driver_loaded(DriverType::Main));

  // ---- smi_nic_driver_loaded(): the vendor-level answer, read from the real /sys ----
  check("an unknown vendor is a bad parameter",
        smi_nic_driver_loaded(SMI_NIC_VENDOR_UNKNOWN) == SMI_NIC_STATUS_WRONG_PARAM);
  const auto expected_status = [](const SmiNicSubsystem& plugin) {
    return (plugin.driver_loaded(DriverType::Main) ? SMI_NIC_STATUS_SUCCESS
                                                   : SMI_NIC_STATUS_DRIVER_NOT_LOADED);
  };
  const auto real_pensando = SmiNicSubsystemPensando{};
  const auto real_broadcom = SmiNicSubsystemBroadcom{};
  check("the AMD answer follows the ionic driver directory",
        smi_nic_driver_loaded(SMI_NIC_VENDOR_AMD) == expected_status(real_pensando));
  check("the Broadcom answer follows the bnxt_en and bng_en driver directories",
        smi_nic_driver_loaded(SMI_NIC_VENDOR_BROADCOM) == expected_status(real_broadcom));

  // ---- Pensando discover(): a bridge with no port beneath it (0x1dd8:0008) ----
  // The bridge is the NIC handle. With no ionic port under it the card carries
  // no netdev, and discovery must still register it, with zero ports.
  fs::path pen_root = make_tmp_root();
  TmpRootGuard_t pen_root_guard(pen_root);
  make_fake_pci_device(pen_root, "0000:a1:00.0", "0x1dd8", "0x0008");  // bridge
  // Pensando vendor but a port device id, not a bridge id -> not a handle, ignore.
  make_fake_pci_device(pen_root, "0000:a1:00.1", "0x1dd8", "0x1002");
  // Non-Pensando vendor -> ignore.
  make_fake_pci_device(pen_root, "0000:a2:00.0", "0x8086", "0x0008");

  SmiNicSubsystemPensando pen_disc;
  pen_disc.discover((pen_root / "sys/bus/pci/devices").string(),
                    (pen_root / "sys/class/net").string(), nullptr);
  const auto& pnics = pen_disc.get_nics();
  check("pensando discover finds exactly one bridge NIC", pnics.size() == 1);
  if (pnics.size() == 1) {
    check("pensando NIC bdf correct", pnics[0]->bdf() == "0000:a1:00.0");
    check("pensando NIC vendor is AMD", pnics[0]->vendor() == NicVendor::AMD);
    check("pensando fwctl-only NIC has zero ports", pnics[0]->nic_ports_num() == 0);
  } else {
    check("pensando NIC bdf correct", false);
    check("pensando NIC vendor is AMD", false);
    check("pensando fwctl-only NIC has zero ports", false);
  }

  // ---- Pensando discover(): the second bridge device id (0x1dd8:1008) ----
  // Matching a single device id silently dropped every bridge reporting 0x1008,
  // which on a multi-domain host is most of them.
  {
    fs::path pen2_root = make_tmp_root();
    TmpRootGuard_t pen2_root_guard(pen2_root);
    make_fake_pci_device(pen2_root, "0001:01:00.0", "0x1dd8", "0x1008");

    SmiNicSubsystemPensando pen2_disc;
    pen2_disc.discover((pen2_root / "sys/bus/pci/devices").string(),
                       (pen2_root / "sys/class/net").string(), nullptr);
    const auto& p2nics = pen2_disc.get_nics();
    check("pensando discover finds the 0x1008 bridge", p2nics.size() == 1);
    check("pensando 0x1008 bridge bdf correct",
          (p2nics.size() == 1) && (p2nics[0]->bdf() == "0001:01:00.0"));
  }

  // ---- Pensando discover(): port attaches two bridge levels below ----
  // The ionic function hangs off an intermediate 0x1001 bridge, so the bridge
  // is the port's grandparent, not its parent. Only the 0x1001 bridge must stay
  // unregistered, or every card would report three NICs.
  {
    fs::path nest_root = make_tmp_root();
    TmpRootGuard_t nest_root_guard(nest_root);
    make_fake_pci_tree(nest_root, "0001:40", "0001:41:00.0", "0x1008", "0001:42:01.0",
                       "0001:44:00.0", "enP1p68s0");

    SmiNicSubsystemPensando nest_disc;
    nest_disc.discover((nest_root / "sys/bus/pci/devices").string(),
                       (nest_root / "sys/class/net").string(), nullptr);
    const auto& nnics = nest_disc.get_nics();
    check("nested topology registers exactly one NIC", nnics.size() == 1);
    check("nested NIC is the upstream bridge",
          (nnics.size() == 1) && (nnics[0]->bdf() == "0001:41:00.0"));
    check("nested NIC claims its grandchild ionic port",
          (nnics.size() == 1) && (nnics[0]->nic_ports_num() == 1));
    check("nested port iface correct",
          (nnics.size() == 1) && (nnics[0]->nic_ports_num() == 1) &&
              (nnics[0]->nic_ports().at(0).interface() == "enP1p68s0"));
  }

  // ---- Pensando discover(): the 0x1dd8:1478 upstream bridge ----
  // Same nested layout with a third bridge id; the 0x1001 virtual downstream
  // port in the middle must stay unregistered, and the 0x100c management
  // function beside the ionic must still be adopted.
  {
    fs::path b1478_root = make_tmp_root();
    TmpRootGuard_t b1478_root_guard(b1478_root);
    make_fake_pci_tree(b1478_root, "0001:00", "0001:01:00.0", "0x1478", "0001:02:00.0",
                       "0001:03:00.3", "enP1p3s0f3");
    const fs::path b1478_mgmt =
        b1478_root / "sys/devices/pci0001:00/0001:01:00.0/0001:02:00.0/0001:03:00.2";
    fs::create_directories(b1478_mgmt);
    std::ofstream(b1478_mgmt / "vendor") << "0x1dd8\n";
    std::ofstream(b1478_mgmt / "device") << "0x100c\n";
    fs::create_symlink(b1478_mgmt, b1478_root / "sys/bus/pci/devices/0001:03:00.2");

    SmiNicSubsystemPensando b1478_disc;
    b1478_disc.discover((b1478_root / "sys/bus/pci/devices").string(),
                        (b1478_root / "sys/class/net").string(), nullptr);
    const auto& b1478_nics = b1478_disc.get_nics();
    check("pensando discover finds the 0x1478 bridge", b1478_nics.size() == 1);
    check("0x1478 NIC claims its ionic port", (b1478_nics.size() == 1) &&
                                                  (b1478_nics[0]->bdf() == "0001:01:00.0") &&
                                                  (b1478_nics[0]->nic_ports_num() == 1));
    check("0x1478 NIC adopts its management function",
          (b1478_nics.size() == 1) && (b1478_nics[0]->mgmt_bdf() == "0001:03:00.2"));
  }

  // ---- Pensando discover(): an unlisted 1dd8 bridge is named in the debug log ----
  // A card whose upstream bridge id is not in the allow-list vanishes without a
  // trace; the log is the only hint. The 0x1001 middle bridge is on every card
  // and must not add a line per scan.
  {
    fs::path log_root = make_tmp_root();
    TmpRootGuard_t log_root_guard(log_root);
    make_fake_pci_tree(log_root, "0001:00", "0001:01:00.0", "0x1234", "0001:02:00.0",
                       "0001:03:00.3", "enP1p3s0f3");
    const fs::path log_bridge = log_root / "sys/devices/pci0001:00/0001:01:00.0";
    std::ofstream(log_bridge / "class") << "0x060400\n";
    std::ofstream(log_bridge / "0001:02:00.0/class") << "0x060400\n";

    g_log_lines.clear();
    amd::smi::nic::log::set_sink(capture_log);
    SmiNicSubsystemPensando log_disc;
    log_disc.discover((log_root / "sys/bus/pci/devices").string(),
                      (log_root / "sys/class/net").string(), nullptr);
    amd::smi::nic::log::set_sink(nullptr);

    check("unlisted bridge is named in the log",
          has_log_line_with("unlisted Pensando bridge 0001:01:00.0 (device 0x1234)"));
    check("0x1001 middle bridge is not logged",
          !has_log_line_with("unlisted Pensando bridge 0001:02:00.0"));
    check("unlisted bridge registers no NIC", log_disc.get_nics().empty());

    fs::path quiet_root = make_tmp_root();

    TmpRootGuard_t quiet_root_guard(quiet_root);
    make_fake_pci_tree(quiet_root, "0001:00", "0001:01:00.0", "0x1478", "0001:02:00.0",
                       "0001:03:00.3", "enP1p3s0f3");
    const fs::path quiet_bridge = quiet_root / "sys/devices/pci0001:00/0001:01:00.0";
    std::ofstream(quiet_bridge / "class") << "0x060400\n";
    std::ofstream(quiet_bridge / "0001:02:00.0/class") << "0x060400\n";

    g_log_lines.clear();
    amd::smi::nic::log::set_sink(capture_log);
    SmiNicSubsystemPensando quiet_disc;
    quiet_disc.discover((quiet_root / "sys/bus/pci/devices").string(),
                        (quiet_root / "sys/class/net").string(), nullptr);
    amd::smi::nic::log::set_sink(nullptr);

    check("listed bridge is not logged", !has_log_line_with("unlisted Pensando bridge"));
  }

  // ---- Identity falls back to the ionic port when the bridge carries no VPD ----
  // The registered NIC is the PCIe bridge, and on a Salina card only the ionic
  // function beneath it exposes a vpd node, so a bridge-only read reports N/A.
  {
    fs::path vpd_root = make_tmp_root();
    TmpRootGuard_t vpd_root_guard(vpd_root);
    make_fake_pci_tree(vpd_root, "0000:00", "0000:01:00.0", "0x0008", "0000:02:01.0",
                       "0000:04:00.0", "enP0p4s0");
    write_fake_vpd(vpd_root / "sys/devices/pci0000:00/0000:01:00.0/0000:02:01.0/0000:04:00.0",
                   "Salina 2x400G QSFP112", "DSC3-2Q400-64R64E64P-O", "FPK2615006E");

    SmiNicSubsystemPensando vpd_disc;
    vpd_disc.discover((vpd_root / "sys/bus/pci/devices").string(),
                      (vpd_root / "sys/class/net").string(), nullptr);
    const auto& vnics = vpd_disc.get_nics();
    const bool has_one_nic = (vnics.size() == 1);
    check("bridge-without-vpd registers one NIC", has_one_nic);
    check("product_name falls back to the ionic port",
          has_one_nic && (vnics[0]->product_name() == std::string("Salina 2x400G QSFP112")));
    check("part_number falls back to the ionic port",
          has_one_nic && (vnics[0]->part_number() == std::string("DSC3-2Q400-64R64E64P-O")));
    check("serial_number falls back to the ionic port",
          has_one_nic && (vnics[0]->serial_number() == std::string("FPK2615006E")));
    check("is_vpd_readable is true when only the port's vpd opens",
          has_one_nic && vnics[0]->is_vpd_readable());
  }

  // ---- An unreadable VPD is read again on the next call ----
  // A failed read must not be cached: the VPD node can appear after the first query, and a cached
  // failure would report N/A for the life of the process.
  {
    fs::path retry_root = make_tmp_root();
    TmpRootGuard_t retry_root_guard(retry_root);
    make_fake_pci_tree(retry_root, "0000:00", "0000:01:00.0", "0x0008", "0000:02:01.0",
                       "0000:04:00.0", "enP0p4s0");

    SmiNicSubsystemPensando retry_disc;
    retry_disc.discover((retry_root / "sys/bus/pci/devices").string(),
                        (retry_root / "sys/class/net").string(), nullptr);
    const auto& rnics = retry_disc.get_nics();
    const bool has_one_retry_nic = (rnics.size() == 1);
    check("a NIC without a vpd node registers", has_one_retry_nic);
    check("an absent vpd node reads as not readable",
          has_one_retry_nic && !rnics[0]->is_vpd_readable());

    write_fake_vpd(retry_root / "sys/devices/pci0000:00/0000:01:00.0/0000:02:01.0/0000:04:00.0",
                   "Salina 2x400G QSFP112", "DSC3-2Q400-64R64E64P-O", "FPK2615006E");
    check("a vpd node that appears later is read",
          has_one_retry_nic && rnics[0]->is_vpd_readable());
    check("the identity follows the late vpd node",
          has_one_retry_nic && (rnics[0]->part_number() == std::string("DSC3-2Q400-64R64E64P-O")));
  }

  // ---- The NIC's own VPD wins when both it and the port carry one ----
  // Guards the prefer-self branch: a Vulcano bridge and its ionic report
  // identical images, so unconditional delegation would look correct on
  // hardware while silently changing which device the identity comes from.
  {
    fs::path pref_root = make_tmp_root();
    TmpRootGuard_t pref_root_guard(pref_root);
    make_fake_pci_tree(pref_root, "0001:40", "0001:41:00.0", "0x1008", "0001:42:01.0",
                       "0001:44:00.0", "enP1p68s0");
    const fs::path bridge_dir = pref_root / "sys/devices/pci0001:40/0001:41:00.0";
    write_fake_vpd(bridge_dir, "BRIDGE-NAME", "BRIDGE-PN", "BRIDGE-SN");
    write_fake_vpd(bridge_dir / "0001:42:01.0/0001:44:00.0", "PORT-NAME", "PORT-PN", "PORT-SN");

    SmiNicSubsystemPensando pref_disc;
    pref_disc.discover((pref_root / "sys/bus/pci/devices").string(),
                       (pref_root / "sys/class/net").string(), nullptr);
    const auto& pnics2 = pref_disc.get_nics();
    const bool has_one_pref_nic = (pnics2.size() == 1);
    check("own VPD preferred over the port's",
          has_one_pref_nic && (pnics2[0]->product_name() == std::string("BRIDGE-NAME")));
    check("own VPD preference applies to serial_number",
          has_one_pref_nic && (pnics2[0]->serial_number() == std::string("BRIDGE-SN")));
  }

  // ---- A partial bridge image still fills its gaps from the port ----
  // Preference is per field, not per device: a bridge carrying a part number but
  // no serial must not suppress the serial the ionic beneath it does carry.
  {
    fs::path part_root = make_tmp_root();
    TmpRootGuard_t part_root_guard(part_root);
    make_fake_pci_tree(part_root, "0002:40", "0002:41:00.0", "0x1008", "0002:42:01.0",
                       "0002:44:00.0", "enP2p68s0");
    const fs::path part_bridge = part_root / "sys/devices/pci0002:40/0002:41:00.0";
    write_fake_vpd(part_bridge, "", "BRIDGE-PN", "");
    write_fake_vpd(part_bridge / "0002:42:01.0/0002:44:00.0", "PORT-NAME", "PORT-PN", "PORT-SN");

    SmiNicSubsystemPensando part_disc;
    part_disc.discover((part_root / "sys/bus/pci/devices").string(),
                       (part_root / "sys/class/net").string(), nullptr);
    const auto& partnics = part_disc.get_nics();
    const bool has_one_part_nic = (partnics.size() == 1);
    check("own part_number survives a partial image",
          has_one_part_nic && (partnics[0]->part_number() == std::string("BRIDGE-PN")));
    check("absent serial_number fills from the port",
          has_one_part_nic && (partnics[0]->serial_number() == std::string("PORT-SN")));
    check("absent product_name fills from the port",
          has_one_part_nic && (partnics[0]->product_name() == std::string("PORT-NAME")));
    check("is_vpd_readable is true when the bridge's own vpd opens, even partial",
          has_one_part_nic && partnics[0]->is_vpd_readable());
  }

  // ---- is_vpd_readable() is false when neither the bridge nor its port has a
  //      vpd node ----
  // Distinguishes "VPD absent" from "VPD present but serial-less": the devlink
  // fallback in smi_get_nic_asic_info() must not fire in the former case.
  {
    fs::path novpd_root = make_tmp_root();
    TmpRootGuard_t novpd_root_guard(novpd_root);
    make_fake_pci_tree(novpd_root, "0003:40", "0003:41:00.0", "0x1008", "0003:42:01.0",
                       "0003:44:00.0", "enP3p68s0");

    SmiNicSubsystemPensando novpd_disc;
    novpd_disc.discover((novpd_root / "sys/bus/pci/devices").string(),
                        (novpd_root / "sys/class/net").string(), nullptr);
    const auto& novpd_nics = novpd_disc.get_nics();
    const bool has_one_novpd_nic = (novpd_nics.size() == 1);
    check("no vpd anywhere registers one NIC", has_one_novpd_nic);
    check("is_vpd_readable is false with no vpd node on bridge or port",
          has_one_novpd_nic && !novpd_nics[0]->is_vpd_readable());
  }

  // ---- UALoE discovery: an AMD fabric endpoint (0x1022:0x1747) ----
  // The endpoint is a function on a GPU package, with no netdev, no vpd and no
  // hwmon, so its PCI ids are the only thing that identifies it.
  {
    fs::path ualoe_root = make_tmp_root();
    TmpRootGuard_t ualoe_root_guard(ualoe_root);
    make_fake_pci_device(ualoe_root, "0001:01:00.1", "0x1022", "0x1747");
    // Same vendor, a different function on the package -> not an endpoint.
    make_fake_pci_device(ualoe_root, "0001:01:00.0", "0x1022", "0x14a0");
    // The endpoint device id under another vendor -> ignore.
    make_fake_pci_device(ualoe_root, "0001:02:00.1", "0x1dd8", "0x1747");

    SmiNicSubsystemUALoE ualoe_disc;
    ualoe_disc.discover((ualoe_root / "sys/bus/pci/devices").string(),
                        (ualoe_root / "sys/class/net").string(), nullptr);
    const auto& inics = ualoe_disc.get_nics();
    const bool has_one_ualoe = (inics.size() == 1);
    check("ualoe discover finds exactly one fabric endpoint", has_one_ualoe);
    check("ualoe endpoint bdf correct", has_one_ualoe && (inics[0]->bdf() == "0001:01:00.1"));
    check("ualoe endpoint vendor is AMD", has_one_ualoe && (inics[0]->vendor() == NicVendor::AMD));
    check("ualoe endpoint product is AINIC",
          has_one_ualoe && (inics[0]->product() == NicProduct::AINIC));
  }

  // ---- a fabric endpoint survives the AINIC-only filter ----
  // NicProduct is what discover_nics() filters on, and AINIC is the only value
  // that passes. The filter exists to skip third-party NICs, so an AMD fabric
  // endpoint must stay in an AINIC-only enumeration.
  {
    fs::path filter_root = make_tmp_root();
    TmpRootGuard_t filter_root_guard(filter_root);
    make_fake_pci_device(filter_root, "0001:01:00.1", "0x1022", "0x1747");
    fs::create_directories(filter_root / "sys/class/net");

    SmiNicSystem filter_sys((filter_root / "sys/bus/pci/devices").string(),
                            (filter_root / "sys/class/net").string());
    filter_sys.discover_nics(/*is_ainic_only=*/true);
    check("fabric endpoint survives ainic_only", filter_sys.get_nics().size() == 1);
  }

  // ---- UALoE driver_loaded maps Main to the ifoe PCI driver dir ----
  // There is no RDMA auxiliary driver for a fabric endpoint, so that role must
  // stay negative rather than aliasing onto the Main path.
  {
    fs::path ualoe_drv_root = make_tmp_root();
    TmpRootGuard_t ualoe_drv_root_guard(ualoe_drv_root);
    const std::string ualoe_bdf = "0001:01:00.1";
    fs::path ualoe_dir = ualoe_drv_root / "sys/bus/pci/drivers/ifoe";
    fs::create_directories(ualoe_dir);
    fs::create_symlink("../../../devices/pci/" + ualoe_bdf, ualoe_dir / ualoe_bdf);

    SmiNicSubsystemUALoE ualoe_drv(ualoe_drv_root.string());
    SmiNicSubsystem& ualoe_sub = ualoe_drv;
    check("ualoe Main driver detected", ualoe_sub.driver_loaded(ualoe_bdf, DriverType::Main));
    check("ualoe Main driver absent for other bdf",
          !ualoe_sub.driver_loaded("0001:01:00.0", DriverType::Main));
    check("ualoe Rdma driver absent (no rdma aux driver)",
          !ualoe_sub.driver_loaded(ualoe_bdf, DriverType::Rdma));
    // The BDF-less overload backs smi_nic_driver_loaded(): an ifoe-only system must count as
    // loaded.
    check("ualoe Main driver present without a bdf", ualoe_sub.driver_loaded(DriverType::Main));
    check("ualoe Rdma driver absent without a bdf", !ualoe_sub.driver_loaded(DriverType::Rdma));
    const auto ualoe_empty_root = make_tmp_root();
    TmpRootGuard_t ualoe_empty_root_guard(ualoe_empty_root);
    SmiNicSubsystemUALoE ualoe_without_driver(ualoe_empty_root.string());
    check("ualoe Main driver absent when no ifoe dir exists",
          !static_cast<SmiNicSubsystem&>(ualoe_without_driver).driver_loaded(DriverType::Main));
  }

  // ---- hwmon resolves through the port, not the bridge ----
  // The ionic function registers the hwmon node; the bridge the NIC handle names
  // has no hwmon directory at all, so a bridge-only lookup reports no sensor.
  {
    fs::path hw_root = make_tmp_root();
    TmpRootGuard_t hw_root_guard(hw_root);
    make_fake_pci_tree(hw_root, "0000:00", "0000:01:00.0", "0x0008", "0000:02:01.0", "0000:04:00.0",
                       "enP0p4s0");
    fs::create_directories(
        hw_root / "sys/devices/pci0000:00/0000:01:00.0/0000:02:01.0/0000:04:00.0/hwmon/hwmon3");
    std::ofstream(hw_root /
                  "sys/devices/pci0000:00/0000:01:00.0/0000:02:01.0/0000:04:00.0/hwmon/"
                  "hwmon3/temp1_input")
        << "46000\n";
    // hwmon_sensors() builds from the port's sys/bus/pci/devices path, so the node it reads is
    // reached through that symlink, not the resolved one.

    SmiNicSubsystemPensando hw_disc;
    hw_disc.discover((hw_root / "sys/bus/pci/devices").string(),
                     (hw_root / "sys/class/net").string(), nullptr);
    const auto& hnics = hw_disc.get_nics();
    auto records = std::vector<amd::smi::nic::hwmon::SensorRecord_t>{};
    if (hnics.size() == 1) {
      records = hnics[0]->hwmon_sensors();
    }
    check("hwmon sensors resolve through the port",
          (records.size() == 1) && (records.front().value == 46000));
  }

  // ---- a labelled ionic hwmon keeps each channel's label ----
  {
    fs::path lbl_root = make_tmp_root();
    TmpRootGuard_t lbl_root_guard(lbl_root);
    make_fake_pci_tree(lbl_root, "0000:00", "0000:01:00.0", "0x0008", "0000:02:01.0",
                       "0000:04:00.0", "enP0p4s0");
    const fs::path lbl_hwmon =
        lbl_root / "sys/devices/pci0000:00/0000:01:00.0/0000:02:01.0/0000:04:00.0/hwmon/hwmon3";
    fs::create_directories(lbl_hwmon);
    std::ofstream(lbl_hwmon / "temp1_input") << "39000\n";
    std::ofstream(lbl_hwmon / "temp1_label") << "board temperature\n";
    std::ofstream(lbl_hwmon / "temp1_crit") << "80000\n";
    std::ofstream(lbl_hwmon / "temp2_input") << "59000\n";
    std::ofstream(lbl_hwmon / "temp2_label") << "die temperature\n";
    std::ofstream(lbl_hwmon / "temp2_crit") << "105000\n";

    SmiNicSubsystemPensando lbl_disc;
    lbl_disc.discover((lbl_root / "sys/bus/pci/devices").string(),
                      (lbl_root / "sys/class/net").string(), nullptr);
    const auto& lnics = lbl_disc.get_nics();
    check("labelled fixture discovers one NIC", lnics.size() == 1);
    if (lnics.size() == 1) {
      const auto records = lnics[0]->hwmon_sensors();
      check("hwmon_sensors reports four attributes", records.size() == 4,
            "got " + std::to_string(records.size()));
      check("hwmon_sensors carries the hwmon instance",
            !records.empty() && (records.front().instance == 3));
    }
  }

  // ---- the management function is found on the far side of the switch ----
  // pds_core sits behind the other downstream port of the card's internal
  // switch, so it is not a sibling of the ionic and carries no netdev of its
  // own. It is the function that registers the devlink health reporter.
  {
    fs::path mgmt_root = make_tmp_root();
    TmpRootGuard_t mgmt_root_guard(mgmt_root);
    make_fake_pci_tree(mgmt_root, "0000:00", "0000:01:00.0", "0x0008", "0000:02:01.0",
                       "0000:04:00.0", "enP0p4s0");
    const fs::path mgmt_mid = mgmt_root / "sys/devices/pci0000:00/0000:01:00.0/0000:02:00.0";
    const fs::path mgmt_fn = mgmt_mid / "0000:03:00.2";
    fs::create_directories(mgmt_fn);
    std::ofstream(mgmt_mid / "vendor") << "0x1dd8\n";
    std::ofstream(mgmt_mid / "device") << "0x1001\n";
    std::ofstream(mgmt_fn / "vendor") << "0x1dd8\n";
    std::ofstream(mgmt_fn / "device") << "0x100c\n";
    const fs::path mgmt_bus = mgmt_root / "sys/bus/pci/devices";
    fs::create_symlink(mgmt_mid, mgmt_bus / "0000:02:00.0");
    fs::create_symlink(mgmt_fn, mgmt_bus / "0000:03:00.2");

    SmiNicSubsystemPensando mgmt_disc;
    mgmt_disc.discover(mgmt_bus.string(), (mgmt_root / "sys/class/net").string(), nullptr);
    const auto& mnics = mgmt_disc.get_nics();
    std::string mgmt_bdf;
    if (mnics.size() == 1) {
      mgmt_bdf = mnics[0]->mgmt_bdf();
    }
    check("management BDF resolves to the pds_core function", mgmt_bdf == "0000:03:00.2");
  }

  // ---- each card adopts its own management function, not a neighbour's ----
  // Every card on the host exposes a 0x100c function, so the ancestry test off
  // the bridge is the only thing keeping one card from reporting another's
  // health. Without it a flat scan hands both cards whichever it reaches first.
  {
    fs::path two_root = make_tmp_root();
    TmpRootGuard_t two_root_guard(two_root);
    const fs::path two_bus = two_root / "sys/bus/pci/devices";

    auto add_mgmt_function = [&two_root, &two_bus](
                                 const std::string& domain, const std::string& bridge_bdf,
                                 const std::string& mid_bdf, const std::string& fn_bdf) {
      const fs::path mid = two_root / "sys/devices" / ("pci" + domain) / bridge_bdf / mid_bdf;
      const fs::path fn = mid / fn_bdf;
      fs::create_directories(fn);
      std::ofstream(mid / "vendor") << "0x1dd8\n";
      std::ofstream(mid / "device") << "0x1001\n";
      std::ofstream(fn / "vendor") << "0x1dd8\n";
      std::ofstream(fn / "device") << "0x100c\n";
      fs::create_symlink(mid, two_bus / mid_bdf);
      fs::create_symlink(fn, two_bus / fn_bdf);
    };

    make_fake_pci_tree(two_root, "0000:00", "0000:01:00.0", "0x0008", "0000:02:01.0",
                       "0000:04:00.0", "enP0p4s0");
    add_mgmt_function("0000:00", "0000:01:00.0", "0000:02:00.0", "0000:03:00.2");
    make_fake_pci_tree(two_root, "0001:00", "0001:41:00.0", "0x1008", "0001:42:01.0",
                       "0001:44:00.0", "enP1p44s0");
    add_mgmt_function("0001:00", "0001:41:00.0", "0001:42:00.0", "0001:43:00.2");
    // A third card with no management function of its own must not borrow one.
    make_fake_pci_tree(two_root, "0002:00", "0002:41:00.0", "0x1008", "0002:42:01.0",
                       "0002:44:00.0", "enP2p44s0");

    SmiNicSubsystemPensando two_disc;
    two_disc.discover(two_bus.string(), (two_root / "sys/class/net").string(), nullptr);
    const auto& two_nics = two_disc.get_nics();
    auto mgmt_of = [&two_nics](const std::string& bridge_bdf) {
      for (const auto& nic : two_nics) {
        if (nic->bdf() == bridge_bdf) {
          return nic->mgmt_bdf();
        }
      }
      return std::string{};
    };
    auto ports_of = [&two_nics](const std::string& bridge_bdf) {
      for (const auto& nic : two_nics) {
        if (nic->bdf() == bridge_bdf) {
          return nic->nic_ports_num();
        }
      }
      return static_cast<uint8_t>(0);
    };

    check("three cards discovered", two_nics.size() == 3);
    check("first card keeps its own management function",
          mgmt_of("0000:01:00.0") == "0000:03:00.2");
    check("second card keeps its own management function",
          mgmt_of("0001:41:00.0") == "0001:43:00.2");
    // No 0x100c under this bridge, so mgmt_bdf() falls back to its port.
    check("card without a management function falls back to its port",
          mgmt_of("0002:41:00.0") == "0002:44:00.0");
    // Ports are scoped by the same ancestry test: one card, one port, not three.
    check("each card claims only the port beneath its own bridge",
          (ports_of("0000:01:00.0") == 1) && (ports_of("0001:41:00.0") == 1) &&
              (ports_of("0002:41:00.0") == 1));
  }

  // ---- a portless NIC keeps reading hwmon from its own path ----
  // Delegating to port 0 must not cost a single-function NIC its own sensor.
  {
    fs::path own_root = make_tmp_root();
    TmpRootGuard_t own_root_guard(own_root);
    const fs::path own_dev = own_root / "0000:c1:00.0";
    fs::create_directories(own_dev / "hwmon/hwmon7");
    std::ofstream(own_dev / "hwmon/hwmon7/temp1_input") << "51000\n";

    SmiNic portless("", "0000:c1:00.0", NicType::Ethernet, "", own_dev.string());
    const auto own_records = portless.hwmon_sensors();
    check("portless NIC reads its own hwmon node",
          (own_records.size() == 1) && (own_records.front().value == 51000));
  }

  // ---- SmiNicSystem discovery filter: ALL vs AINIC-only over a mixed tree ----
  // One tree holds a Pensando AINIC (fwctl-only) and a Broadcom bnxt_en netdev.
  // The default (is_ainic_only=false) keeps both; is_ainic_only=true drops non-AINIC.
  {
    fs::path mix_root = make_tmp_root();
    TmpRootGuard_t mix_root_guard(mix_root);
    make_fake_pci_device(mix_root, "0000:a1:00.0", "0x1dd8", "0x0008");  // Pensando AINIC
    make_fake_netdev(mix_root, "bnxt_mix0", "0000:e1:00.0", "0x14e4", "0x1750", "bnxt_en");

    const std::string pci = (mix_root / "sys/bus/pci/devices").string();
    const std::string net = (mix_root / "sys/class/net").string();

    SmiNicSystem all_sys(pci, net);
    all_sys.discover_nics(/*is_ainic_only=*/false);
    check("filter ALL discovers both NICs", all_sys.get_nics().size() == 2);

    SmiNicSystem ainic_sys(pci, net);
    ainic_sys.discover_nics(/*is_ainic_only=*/true);
    const auto& only = ainic_sys.get_nics();
    check("filter AINIC-only discovers exactly one NIC", only.size() == 1);
    if (only.size() == 1) {
      check("filtered NIC product is AINIC", only[0]->product() == NicProduct::AINIC);
      check("filtered NIC vendor is AMD", only[0]->vendor() == NicVendor::AMD);
    } else {
      check("filtered NIC product is AINIC", false);
      check("filtered NIC vendor is AMD", false);
    }
  }

  // ---- a NIC resolves to the plugin that discovered it, not the first plugin
  //      reporting its vendor ----
  // Pensando and UALoE are both AMD, so keying the lookup on the vendor enum
  // hands every AMD query to the Pensando plugin and its ionic driver path.
  {
    fs::path own_root = make_tmp_root();
    TmpRootGuard_t own_root_guard(own_root);
    fs::create_directories(own_root / "sys/bus/pci/devices");
    fs::create_directories(own_root / "sys/class/net");

    const std::string stub_bdf = "0003:01:00.1";
    SmiNicSystem own_sys((own_root / "sys/bus/pci/devices").string(),
                         (own_root / "sys/class/net").string());
    own_sys.register_subsystem(std::make_unique<StubAmdSubsystem>(stub_bdf));
    own_sys.discover_nics(/*is_ainic_only=*/false);
    check("only the stub plugin contributes a NIC to the empty tree",
          own_sys.get_nics().size() == 1);
    check("driver query resolves through the plugin that owns the NIC",
          own_sys.driver_loaded(stub_bdf, DriverType::Main));
  }

  // ---- BDF order weights the domain above the bus ----
  // Fabric endpoints sit on GPU-package buses numbered below the card buses, so
  // a key that dropped the domain would pool every bus 0x01 device together and
  // reorder the cards behind them.
  {
    fs::path sort_root = make_tmp_root();
    TmpRootGuard_t sort_root_guard(sort_root);
    make_fake_pci_device(sort_root, "0001:01:00.1", "0x1022", "0x1747");  // fabric endpoint
    make_fake_pci_device(sort_root, "0002:01:00.1", "0x1022", "0x1747");  // fabric endpoint
    make_fake_pci_device(sort_root, "0001:41:00.0", "0x1dd8", "0x1008");  // card
    make_fake_pci_device(sort_root, "0002:41:00.0", "0x1dd8", "0x1008");  // card
    fs::create_directories(sort_root / "sys/class/net");

    SmiNicSystem sort_sys((sort_root / "sys/bus/pci/devices").string(),
                          (sort_root / "sys/class/net").string());
    sort_sys.discover_nics(/*is_ainic_only=*/false);
    const auto& sorted = sort_sys.get_nics();
    const bool has_four = (sorted.size() == 4);
    check("mixed tree discovers two cards and two fabric endpoints", has_four);
    check("a domain sorts as a whole, ahead of any bus within it",
          has_four && (sorted[0]->bdf() == "0001:01:00.1") &&
              (sorted[1]->bdf() == "0001:41:00.0") && (sorted[2]->bdf() == "0002:01:00.1") &&
              (sorted[3]->bdf() == "0002:41:00.0"));
  }

  // ---- add_nic_port owns port order, so port 0 is the lowest BDF on insert ----
  // The netdev walk yields ports in readdir order, which is not BDF order.
  {
    SmiNic nic("", "0000:a1:00.0");
    nic.add_nic_port(SmiNicPort("eth1", "0000:a1:00.2", "", "/sys/dev/hi"));
    nic.add_nic_port(SmiNicPort("eth0", "0000:a1:00.1", "", "/sys/dev/lo"));
    check("out-of-order insert still yields BDF-ordered ports",
          (nic.nic_ports()[0].bdf() == "0000:a1:00.1") &&
              (nic.nic_ports()[1].bdf() == "0000:a1:00.2"));
    check("telemetry BDF is the lowest-BDF port", nic.telemetry_bdf() == "0000:a1:00.1");
    check("telemetry sysfs path follows the same port",
          nic.telemetry_sysfs_bus_path() == "/sys/dev/lo");
  }

  // ---- set_mgmt_bdf: an empty argument must not erase a discovered function ----
  {
    SmiNic nic("", "0000:a1:00.0");
    nic.set_mgmt_bdf("0000:a1:00.2");
    nic.set_mgmt_bdf("");
    check("empty set_mgmt_bdf leaves the discovered mgmt function intact",
          nic.mgmt_bdf() == "0000:a1:00.2");
  }

  // ---- capabilities() bitmask: vendor-dependent FWCTL + port-derived NETDEV ----
  // Constructed in-memory (no sysfs), so this covers the ABI-visible bit logic
  // that the C accessor only forwards.
  {
    SmiNicPensando pen_fwctl("", "0000:a1:00.0", NicType::PCIBridge, "", "", NicVendor::AMD,
                             NicProduct::AINIC);
    pen_fwctl.set_mgmt_bdf("0000:a1:00.2");
    check("pensando fwctl-only capabilities == FWCTL",
          pen_fwctl.capabilities() == SMI_NIC_CAP_FWCTL);
    check("pensando fwctl-only capabilities lacks NETDEV",
          (pen_fwctl.capabilities() & SMI_NIC_CAP_NETDEV) == 0);
    check("pensando card kind is AINIC", pen_fwctl.kind() == SMI_NIC_KIND_AINIC);

    // A card whose pds_core function discovery never found cannot be driven
    // over fwctl, so claiming the bit would misreport what the row can do.
    SmiNicPensando pen_no_mgmt("", "0000:a1:00.0", NicType::PCIBridge, "", "", NicVendor::AMD,
                               NicProduct::AINIC);
    check("pensando without a mgmt function lacks FWCTL",
          (pen_no_mgmt.capabilities() & SMI_NIC_CAP_FWCTL) == 0);
    // Portless and without a mgmt function it looks like MODE: unknown, yet it is
    // still an AINIC; only a fabric endpoint is UALoE.
    check("pensando without ports or a mgmt function is still AINIC",
          pen_no_mgmt.kind() == SMI_NIC_KIND_AINIC);

    SmiNicPensando pen_netdev("", "0000:a1:00.0", NicType::PCIBridge, "", "", NicVendor::AMD,
                              NicProduct::AINIC);
    pen_netdev.set_mgmt_bdf("0000:a1:00.2");
    pen_netdev.add_nic_port(SmiNicPort("eth0", "0000:a1:00.1", "", ""));
    check("pensando netdev-backed capabilities == FWCTL|NETDEV",
          pen_netdev.capabilities() == (SMI_NIC_CAP_FWCTL | SMI_NIC_CAP_NETDEV));

    SmiNicPensando pen_netdev_no_mgmt("", "0000:a1:00.0", NicType::PCIBridge, "", "",
                                      NicVendor::AMD, NicProduct::AINIC);
    pen_netdev_no_mgmt.add_nic_port(SmiNicPort("eth0", "0000:a1:00.1", "", ""));
    check("pensando with ports but no mgmt function == NETDEV",
          pen_netdev_no_mgmt.capabilities() == SMI_NIC_CAP_NETDEV);

    SmiNic bcm("", "0000:e1:00.0", NicType::Ethernet, "", "", NicVendor::Broadcom);
    bcm.add_nic_port(SmiNicPort("bnxt0", "0000:e1:00.0", "", ""));
    check("broadcom capabilities == NETDEV", bcm.capabilities() == SMI_NIC_CAP_NETDEV);
    check("broadcom capabilities lacks FWCTL", (bcm.capabilities() & SMI_NIC_CAP_FWCTL) == 0);
    check("broadcom kind is OTHER", bcm.kind() == SMI_NIC_KIND_OTHER);

    SmiNic bare("", "0000:00:00.0");
    check("portless non-fwctl capabilities == 0", bare.capabilities() == 0);
    check("a NIC of unknown vendor and product is OTHER", bare.kind() == SMI_NIC_KIND_OTHER);

    // A fabric endpoint has no host port, so the ifoe.cmd.N nodes are the only
    // thing separating MODE: fwctl-only from MODE: unknown on the row.
    fs::path ualoe_root = make_tmp_root();
    TmpRootGuard_t ualoe_root_guard(ualoe_root);
    fs::path with_cmd = ualoe_root / "0001:01:00.1";
    fs::create_directories(with_cmd);
    std::ofstream(with_cmd / "mcdi_logging") << "0\n";
    std::ofstream(with_cmd / "ifoe.cfg.0") << "\n";
    std::ofstream(with_cmd / "ifoe.cmd.0") << "\n";

    fs::path without_cmd = ualoe_root / "0002:01:00.1";
    fs::create_directories(without_cmd);
    std::ofstream(without_cmd / "mcdi_logging") << "0\n";
    std::ofstream(without_cmd / "ifoe.cfg.0") << "\n";

    SmiNicUALoE ualoe("0001:01:00.1", with_cmd.string());
    check("ualoe endpoint capabilities == FWCTL", ualoe.capabilities() == SMI_NIC_CAP_FWCTL);
    check("ualoe endpoint kind is UALOE", ualoe.kind() == SMI_NIC_KIND_UALOE);

    SmiNicUALoE ualoe_no_cmd("0002:01:00.1", without_cmd.string());
    check("ualoe endpoint without a command node lacks FWCTL",
          (ualoe_no_cmd.capabilities() & SMI_NIC_CAP_FWCTL) == 0);
    check("ualoe endpoint kind does not depend on FWCTL",
          ualoe_no_cmd.kind() == SMI_NIC_KIND_UALOE);

    SmiNicUALoE ualoe_no_path("0003:01:00.1", "");
    check("ualoe endpoint with no sysfs path lacks FWCTL",
          (ualoe_no_path.capabilities() & SMI_NIC_CAP_FWCTL) == 0);
    check("ualoe endpoint has zero ports", ualoe.nic_ports_num() == 0);
    check("ualoe endpoint port type is Fabric", ualoe.port_type() == "Fabric");

    // Identity falls back to port 0's VPD image. A fabric endpoint has no port,
    // so this is the only coverage of that empty case; without it the fallback
    // indexes an empty vector on every portless device.
    check("ualoe endpoint product name is absent", !ualoe.product_name().has_value());
    check("ualoe endpoint part number is absent", !ualoe.part_number().has_value());
    check("ualoe endpoint serial number is absent", !ualoe.serial_number().has_value());
  }

  // ---- The four identity accessors share one VPD read per NIC ----
  {
    fs::path cache_root = make_tmp_root();
    TmpRootGuard_t cache_guard(cache_root);
    const fs::path bus = cache_root / "bus";
    fs::create_directories(bus);
    write_fake_vpd(bus, "NAME-1", "PN-1", "SN-1");
    SmiNic nic("", "0000:03:00.0", NicType::Fabric, "", bus.string(), NicVendor::AMD,
               NicProduct::AINIC);

    check("first accessor reads the serial",
          nic.serial_number() == std::optional<std::string>("SN-1"));
    write_fake_vpd(bus, "NAME-2", "PN-2", "SN-2");
    check("a later accessor reuses the first read",
          (nic.product_name() == std::optional<std::string>("NAME-1")) &&
              (nic.part_number() == std::optional<std::string>("PN-1")));
    fs::remove(bus / "vpd");
    check("readability keeps the first read", nic.is_vpd_readable());
  }

  // A port added after the first read brings its own VPD into the answer.
  {
    fs::path late_root = make_tmp_root();
    TmpRootGuard_t late_guard(late_root);
    const fs::path bus = late_root / "bus";
    const fs::path port_bus = late_root / "port";
    fs::create_directories(bus);
    fs::create_directories(port_bus);
    write_fake_vpd(port_bus, "PORT-NAME", "PORT-PN", "PORT-SN");
    SmiNic nic("", "0000:03:00.0", NicType::Fabric, "", bus.string(), NicVendor::AMD,
               NicProduct::AINIC);

    check("before a port exists the serial is absent", !nic.serial_number().has_value());
    nic.add_nic_port(SmiNicPort("eth0", "0000:04:00.0", "", port_bus.string()));
    check("a port added later is read",
          nic.serial_number() == std::optional<std::string>("PORT-SN"));
  }

  return nic_test::report();
}
