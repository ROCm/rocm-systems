/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Unit tests for topology construction internals (graph/topo.cc), driven with
// hand-built systems and XML trees. Add further topology test cases here.

#include "graph/topo.h"
#include "graph/xml.h"
// rome_models.h relies on its includer for ncclResult_t and the topo types.
#include "graph/rome_models.h"
#include "comm.h"  // struct ncclComm, for the ncclTopoComputeP2pChannelsPerPeer case
#include "graph.h" // ncclTopoComputeP2pChannelsPerPeer
#include "gtest/gtest.h"

#include "../common/ProcessIsolatedTestRunner.hpp"
#include "../common/TopoRailPlane.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

// busIdToInt64 is an internal helper (declared in utils.h).
ncclResult_t busIdToInt64(const char* busId, int64_t* id);

// ncclTopoAddXGMI is a non-static internal symbol in graph/topo.cc that is not
// exposed through any header. It is only visible to tests in Debug builds (the
// rccl-UnitTestsFixturesDebug target). Declare it here, guarded identically to
// its definition.
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
ncclResult_t ncclTopoAddXGMI(struct ncclXmlNode* node,
                             struct ncclTopoSystem* system,
                             const char* parentBusId, int systemId);
#endif

namespace RcclUnitTesting {

class TopoTest : public ::testing::Test {
protected:
  static constexpr int kMaxXmlNodes = 128;

  void SetUp() override {
    system =
        static_cast<struct ncclTopoSystem*>(calloc(1, sizeof(struct ncclTopoSystem)));
    ASSERT_NE(system, nullptr);
    ASSERT_EQ(xmlAlloc(&xml, kMaxXmlNodes), ncclSuccess);
    ASSERT_EQ(xmlAddNode(xml, nullptr, "system", &root), ncclSuccess);
  }

  void TearDown() override {
    free(system);
    system = nullptr;
    free(xml);
    xml = nullptr;
  }

  // Register a host so ncclGetSystemId() maps a host_hash to a deterministic
  // systemId, independent of XML traversal order.
  void registerHost(int systemId, uint64_t hostHash) {
    if (systemId >= system->nHosts) system->nHosts = systemId + 1;
    system->hostHashes[systemId] = hostHash;
  }

  // v2.30 attaches XGMI links to the DEV node ncclTopoAddXGMI() looks up at
  // NCCL_TOPO_ID(systemId, busId), so build DEV nodes (and set dev.gcn) directly.
  struct ncclTopoNode* addGpu(int systemId, const char* busId, const char* gcn,
                              int /*rank*/, int dev) {
    int64_t bus = 0;
    EXPECT_EQ(busIdToInt64(busId, &bus), ncclSuccess);
    struct ncclTopoNode* devNode = nullptr;
    EXPECT_EQ(ncclTopoCreateNode(system, &devNode, DEV, NCCL_TOPO_ID(systemId, bus)),
              ncclSuccess);
    if (devNode) {
      strncpy(devNode->dev.gcn, gcn, GCN_ARCH_NAME_LEN - 1);
      devNode->dev.gcn[GCN_ARCH_NAME_LEN - 1] = '\0';
      devNode->dev.dev = dev;
    }
    return devNode;
  }

  // <cpu host_hash="0x..."> — resolves to a systemId during traversal.
  struct ncclXmlNode* addCpu(uint64_t hostHash) {
    struct ncclXmlNode* cpu = nullptr;
    EXPECT_EQ(xmlAddNode(xml, root, "cpu", &cpu), ncclSuccess);
    char hash[32];
    snprintf(hash, sizeof(hash), "0x%llx",
             static_cast<unsigned long long>(hostHash));
    EXPECT_EQ(xmlSetAttr(cpu, "host_hash", hash), ncclSuccess);
    return cpu;
  }

  // <pci busid="..."> — the parent node whose bus id identifies the local GPU
  // for any link entries nested below it.
  struct ncclXmlNode* addGpuHolder(struct ncclXmlNode* parent,
                                   const char* busId) {
    struct ncclXmlNode* pci = nullptr;
    EXPECT_EQ(xmlAddNode(xml, parent, "pci", &pci), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(pci, "busid", busId), ncclSuccess);
    return pci;
  }

  // GPU-to-GPU link entry connecting to a peer GPU. Default tclass 0x03 (VGA);
  // xml.cc now also writes PCI_ACCELERATOR_CLASS ("0x120000") for AMD GPUs.
  struct ncclXmlNode* addGpuLink(struct ncclXmlNode* holder, const char* targetBusId,
                                 int count, const char* tclass = "0x03") {
    struct ncclXmlNode* link = nullptr;
    EXPECT_EQ(xmlAddNode(xml, holder, "xgmi", &link), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(link, "target", targetBusId), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(link, "tclass", tclass), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(link, "count", count), ncclSuccess);
    return link;
  }

  // Rebuild the fixture XML tree. Needed when one TEST_F walks several CPU
  // model-id cases and each case has to start from an empty <system>, or when the tree outgrows
  // kMaxXmlNodes.
  void resetXml(int maxNodes = kMaxXmlNodes) {
    free(xml);
    xml = nullptr;
    root = nullptr;
    ASSERT_EQ(xmlAlloc(&xml, maxNodes), ncclSuccess);
    ASSERT_EQ(xmlAddNode(xml, nullptr, "system", &root), ncclSuccess);
  }

  // <cpu> with the attributes ncclTopoGetSystemFromXml() requires; defaults to a non-Rome Turin host.
  struct ncclXmlNode* addSystemCpu(uint64_t hostHash, int numaId = 0,
                                   const char* vendor = "AuthenticAMD", int familyId = 26,
                                   int modelId = 2) {
    struct ncclXmlNode* cpu = nullptr;
    EXPECT_EQ(xmlAddNode(xml, root, "cpu", &cpu), ncclSuccess);
    char hash[32];
    snprintf(hash, sizeof(hash), "0x%llx",
             static_cast<unsigned long long>(hostHash));
    EXPECT_EQ(xmlSetAttr(cpu, "host_hash", hash), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(cpu, "numaid", numaId), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(cpu, "arch", "x86_64"), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(cpu, "vendor", vendor), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(cpu, "familyid", familyId), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(cpu, "modelid", modelId), ncclSuccess);
    return cpu;
  }

  // GPU <pci> node (with nested <gpu>) under a CPU, returning the pci node so
  // callers can attach <xgmi> link entries below it.
  struct ncclXmlNode* addGpuPci(struct ncclXmlNode* parent, const char* busId,
                                const char* gcn, int rank, int dev,
                                int mloPart = NCCL_TOPO_UNDEF) {
    struct ncclXmlNode* pci = nullptr;
    EXPECT_EQ(xmlAddNode(xml, parent, "pci", &pci), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(pci, "busid", busId), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(pci, "class", "0x03"), ncclSuccess); // 0x03 -> GPU
    EXPECT_EQ(xmlSetAttrInt(pci, "link_width", 16), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(pci, "link_speed", "16.0 GT/s PCIe"), ncclSuccess);
    addGpuUnderPci(pci, gcn, rank, dev, mloPart);
    return pci;
  }

  struct ncclXmlNode* addGpuUnderPci(struct ncclXmlNode* pci, const char* gcn,
                                     int rank, int dev,
                                     int mloPart = NCCL_TOPO_UNDEF) {
    struct ncclXmlNode* gpu = nullptr;
    EXPECT_EQ(xmlAddNode(xml, pci, "gpu", &gpu), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(gpu, "sm", 304), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(gpu, "gcn", gcn), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(gpu, "arch", 0), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(gpu, "rank", rank), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(gpu, "dev", dev), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(gpu, "gdr", 1), ncclSuccess);
    if (mloPart != NCCL_TOPO_UNDEF) {
      EXPECT_EQ(xmlSetAttrInt(gpu, "mlopart", mloPart), ncclSuccess);
    }
    return gpu;
  }

  // <pci class="0x060400"> — a PCIe switch. Endpoints under two of these nested
  // below a common switch are PATH_PXB apart, the rail-local GPU/NIC shape on an
  // 8-GPU MI300X node.
  struct ncclXmlNode* addPciBridge(struct ncclXmlNode* parent, const char* busId) {
    struct ncclXmlNode* pci = nullptr;
    EXPECT_EQ(xmlAddNode(xml, parent, "pci", &pci), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(pci, "busid", busId), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(pci, "class", "0x060400"), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(pci, "link_width", 16), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(pci, "link_speed", "16.0 GT/s PCIe"), ncclSuccess);
    return pci;
  }

  // <pci class="0x020700"><nic><net gdr="1"/></nic></pci> — a GDR-capable IB HCA.
  // When withGinRma is true, also attach matching <gin> and <rma> children.
  struct ncclXmlNode* addNic(struct ncclXmlNode* parent, const char* busId, int dev,
                             int gdr = 1, bool withGinRma = false, int speed = 200000) {
    struct ncclXmlNode* pci = nullptr;
    EXPECT_EQ(xmlAddNode(xml, parent, "pci", &pci), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(pci, "busid", busId), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(pci, "class", "0x020700"), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(pci, "link_width", 16), ncclSuccess);
    EXPECT_EQ(xmlSetAttr(pci, "link_speed", "16.0 GT/s PCIe"), ncclSuccess);
    struct ncclXmlNode* nic = nullptr;
    EXPECT_EQ(xmlAddNode(xml, pci, "nic", &nic), ncclSuccess);
    struct ncclXmlNode* net = nullptr;
    EXPECT_EQ(xmlAddNode(xml, nic, "net", &net), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(net, "dev", dev), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(net, "speed", speed), ncclSuccess);
    EXPECT_EQ(xmlSetAttrInt(net, "gdr", gdr), ncclSuccess);
    if (withGinRma) {
      for (const char* name : {"gin", "rma"}) {
        struct ncclXmlNode* sub = nullptr;
        EXPECT_EQ(xmlAddNode(xml, nic, name, &sub), ncclSuccess);
        EXPECT_EQ(xmlSetAttrInt(sub, "dev", dev), ncclSuccess);
        EXPECT_EQ(xmlSetAttrInt(sub, "speed", speed), ncclSuccess);
        EXPECT_EQ(xmlSetAttrInt(sub, "gdr", gdr), ncclSuccess);
      }
    }
    return pci;
  }

  // A node of a single rail, the shape the MLO-partition cases need.
  struct ncclTopoSystem* buildRailSystem(uint64_t host, int nGpus, bool partitioned) {
    addRail(addSystemCpu(host), /*rail=*/0, nGpus, partitioned);
    return buildSystem(host);
  }

  // ncclTopoGetSystemFromXml() leaves netGdrLevel zeroed; initTransportsRank() is what
  // arms the "use the default level" sentinel, so do the same before computing paths.
  struct ncclTopoSystem* buildSystem(uint64_t host) {
    struct ncclTopoSystem* built = nullptr;
    EXPECT_EQ(RcclUnitTesting::fillMissingRailPlane(xml), ncclSuccess);
    EXPECT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
    if (built) built->netGdrLevel = -2;
    return built;
  }

  // XGMI link entries name their peer by bus id, so a caller that links two rails needs this.
  static void railGpuBusId(int rail, char* busId, size_t len) {
    snprintf(busId, len, "0000:%02x:00.0", 0x0c + rail * 0x10);
  }

  // One rail of a rail-optimised node: a GPU carrying nGpus HIP devices and a NIC, on separate legs
  // of their own PCIe switch, which puts a GPU at PATH_PXB from the NIC of its rail and at PATH_PHB
  // from any other one. GPU and NIC of a rail share the dev index, which is what marks them a pair.
  // With partitioned=true the HIP devices are CPX partitions (mlopart 0..nGpus-1).
  // Returns the GPU's pci node, to attach <xgmi> entries below it.
  struct ncclXmlNode* addRail(struct ncclXmlNode* cpu, int rail, int nGpus = 1,
                              bool partitioned = false) {
    const int busBase = 0x0b + rail * 0x10;
    char switchBus[32], gpuLegBus[32], nicLegBus[32], gpuBus[32], nicBus[32];
    snprintf(switchBus, sizeof(switchBus), "0000:%02x:00.0", busBase);
    snprintf(gpuLegBus, sizeof(gpuLegBus), "0000:%02x:01.0", busBase);
    snprintf(nicLegBus, sizeof(nicLegBus), "0000:%02x:02.0", busBase);
    railGpuBusId(rail, gpuBus, sizeof(gpuBus));
    snprintf(nicBus, sizeof(nicBus), "0000:%02x:00.0", busBase + 2);

    struct ncclXmlNode* pciSwitch = addPciBridge(cpu, switchBus);
    struct ncclXmlNode* gpuPci =
        addGpuPci(addPciBridge(pciSwitch, gpuLegBus), gpuBus, "gfx942", /*rank=*/rail, /*dev=*/rail,
                  partitioned ? 0 : NCCL_TOPO_UNDEF);
    for (int p = 1; p < nGpus; p++) {
      addGpuUnderPci(gpuPci, "gfx942", /*rank=*/rail + p, /*dev=*/rail + p,
                     partitioned ? p : NCCL_TOPO_UNDEF);
    }
    addNic(addPciBridge(pciSwitch, nicLegBus), nicBus, /*dev=*/rail);
    return gpuPci;
  }

  // A GPU and a NIC in one PCI domain but on separate root ports, with no PCIe switch above
  // either: their only common ancestor is the host bridge, so ncclTopoSetPaths() rates the pair
  // PATH_PHB even though a single root complex holds both. This is the gfx1250 shape
  // rcclRewriteSameDomainNetPaths() corrects. nParts > 0 makes the HIP devices MLOPart partitions
  // sharing the one PCI function.
  void addSameDomainGpuNic(struct ncclXmlNode* cpu, int domain, int dev, int baseRank,
                           const char* gcn, int nParts) {
    char gpuBus[32], nicBus[32];
    snprintf(gpuBus, sizeof(gpuBus), "%04x:04:00.0", domain);
    snprintf(nicBus, sizeof(nicBus), "%04x:03:00.0", domain);
    struct ncclXmlNode* gpuPci = addGpuPci(cpu, gpuBus, gcn, baseRank, baseRank,
                                           nParts > 0 ? 0 : NCCL_TOPO_UNDEF);
    for (int p = 1; p < nParts; p++) addGpuUnderPci(gpuPci, gcn, baseRank + p, baseRank + p, p);
    addNic(cpu, nicBus, dev);
  }

  // A gfx1250 GPU in gpuDomain and a NIC (net + gin + rma) in nicDomain, each on its own root port
  // off the host bridge, as on Helios: every NIC is PATH_PHB from every GPU before the rewrite.
  void addGpuAndGinNic(struct ncclXmlNode* cpu, int gpuDomain, int nicDomain, int dev, int rank,
                       const char* gcn, bool addGpu = true, int speed = 200000) {
    char gpuBus[32], nicBus[32];
    snprintf(gpuBus, sizeof(gpuBus), "%04x:04:00.0", gpuDomain);
    snprintf(nicBus, sizeof(nicBus), "%04x:03:00.0", nicDomain);
    if (addGpu) addGpuPci(cpu, gpuBus, gcn, rank, rank, NCCL_TOPO_UNDEF);
    addNic(cpu, nicBus, dev, /*gdr=*/1, /*withGinRma=*/true, speed);
  }

  // NET/GIN/RMA nodes are numbered in XML traversal order, so locate one by the PCI domain of its
  // NIC rather than assuming that order matches the order the domains were added in.
  static int nodeIndexForDomain(struct ncclTopoSystem* s, int type, int domain) {
    for (int n = 0; n < s->nodes[type].count; n++) {
      if (NCCL_BUSID_DOMAIN(s->nodes[type].nodes[n].net.busId) == (uint64_t)domain) return n;
    }
    return -1;
  }

  // A rejected NIC yields zero devices so every rank can report the error after its count allgather.
  void checkCrossDomainGinNic(const char* gcn, int expectedCount, bool expectPhb = false) {
    const uint64_t host = 0xf5;
    struct ncclXmlNode* cpu = addSystemCpu(host);
    addGpuAndGinNic(cpu, /*gpuDomain=*/1, /*nicDomain=*/2, /*dev=*/0, /*rank=*/0, gcn);
    struct ncclTopoSystem* built = buildSystemWithPaths(host);
    ASSERT_NE(built, nullptr);

    if (expectPhb) {
      struct ncclTopoNode* gpu = built->nodes[GPU].nodes;
      for (int type : {GIN, RMA}) {
        SCOPED_TRACE(testing::Message() << "type " << topoNodeTypeStr[type]);
        EXPECT_EQ(gpu->paths[type][0].type, PATH_PHB);
        EXPECT_EQ(built->nodes[type].nodes[0].paths[GPU][0].type, PATH_PHB);
      }
    }

    std::unique_ptr<struct ncclComm> comm(new ncclComm());
    comm->topo = built;
    comm->rank = 0;
    comm->nRanks = 1;

    int devs[NCCL_TOPO_MAX_NODES];
    int count = -1;
    std::fill(std::begin(devs), std::end(devs), -1);
    EXPECT_EQ(ncclTopoGetLocalGinDevs(comm.get(), devs, &count), ncclSuccess);
    EXPECT_EQ(count, expectedCount);
    count = -1;
    std::fill(std::begin(devs), std::end(devs), -1);
    EXPECT_EQ(ncclTopoGetLocalRmaDevs(comm.get(), devs, &count), ncclSuccess);
    EXPECT_EQ(count, expectedCount);
    ncclTopoFree(built);
  }

  // The same pair, but hung directly off one shared PCIe switch instead of the host bridge, which
  // ncclTopoSetPaths() rates PATH_PIX. That is nearer than the PATH_PXB the same-domain rewrite
  // installs, so it is the shape that shows whether the rewrite's fromType guards hold.
  void addSharedBridgeGpuNic(struct ncclXmlNode* cpu, int domain, int dev, int baseRank,
                             const char* gcn, int nParts) {
    char switchBus[32], gpuBus[32], nicBus[32];
    snprintf(switchBus, sizeof(switchBus), "%04x:02:00.0", domain);
    snprintf(gpuBus, sizeof(gpuBus), "%04x:04:00.0", domain);
    snprintf(nicBus, sizeof(nicBus), "%04x:03:00.0", domain);
    struct ncclXmlNode* pciSwitch = addPciBridge(cpu, switchBus);
    struct ncclXmlNode* gpuPci =
        addGpuPci(pciSwitch, gpuBus, gcn, baseRank, baseRank, nParts > 0 ? 0 : NCCL_TOPO_UNDEF);
    for (int p = 1; p < nParts; p++) addGpuUnderPci(gpuPci, gcn, baseRank + p, baseRank + p, p);
    addNic(pciSwitch, nicBus, dev);
  }

  // One host of a UALoE fabric clique: gfx1250 GPUs, each with a NIC under its own
  // PCIe switch, and one <xgmi> entry per local peer stamped the way xml.cc stamps amd-smi's
  // report. amd-smi only sees the GPUs of its own host, so no entry names another host's GPU, and
  // every host reuses the same bus ids. With fabricSupported=0 the entries are 1-hop XGMI instead.
  // fabricBwGbps, when given, is the fabric_bw_gbps text on every entry; nullptr leaves it off, as in
  // topologies dumped before the attribute existed.
  static constexpr int kFabricGpusPerHost = 4;
  // XML nodes addFabricHost() adds without optional GIN/RMA children; keep in sync with it.
  static constexpr int kFabricGpuXmlNodes = 3;  // PCIe switch, GPU <pci>, <gpu>
  static constexpr int kFabricNicXmlNodes = 3;  // NIC <pci>, <nic>, <net>
  static constexpr int kFabricPeerEntries = kFabricGpusPerHost - 1;
  static constexpr int kFabricHostXmlNodes =
      1 /* <cpu> */ + kFabricGpusPerHost * (kFabricGpuXmlNodes + kFabricPeerEntries + kFabricNicXmlNodes);
  static void fabricGpuBusId(int g, char* busId, size_t len, int pciDomain) {
    snprintf(busId, len, "%04x:%02x:00.0", pciDomain, 0x11 + g * 0x10);
  }
  void addFabricHost(uint64_t hostHash, int baseRank, int fabricSupported, const char* fabricBwGbps = nullptr,
                     bool withGinRma = false, int pciDomain = 0) {
    struct ncclXmlNode* cpu = addSystemCpu(hostHash);
    struct ncclXmlNode* gpus[kFabricGpusPerHost] = {};
    for (int g = 0; g < kFabricGpusPerHost; g++) {
      char switchBus[32], gpuBus[32], nicBus[32];
      snprintf(switchBus, sizeof(switchBus), "%04x:%02x:00.0", pciDomain, 0x10 + g * 0x10);
      fabricGpuBusId(g, gpuBus, sizeof(gpuBus), pciDomain);
      snprintf(nicBus, sizeof(nicBus), "%04x:%02x:00.0", pciDomain, 0x12 + g * 0x10);
      struct ncclXmlNode* pciSwitch = addPciBridge(cpu, switchBus);
      struct ncclXmlNode* gpuPci = addGpuPci(pciSwitch, gpuBus, "gfx1250", baseRank + g, /*dev=*/g);
      EXPECT_EQ(xmlGetSub(gpuPci, "gpu", &gpus[g]), ncclSuccess);
      addNic(pciSwitch, nicBus, /*dev=*/g, /*gdr=*/1, withGinRma);
    }
    for (int g = 0; g < kFabricGpusPerHost; g++) {
      for (int p = 0; p < kFabricGpusPerHost; p++) {
        if (p == g) continue;
        char peerBus[32];
        fabricGpuBusId(p, peerBus, sizeof(peerBus), pciDomain);
        struct ncclXmlNode* link = addGpuLink(gpus[g], peerBus, /*count=*/1, PCI_ACCELERATOR_CLASS);
        EXPECT_EQ(xmlSetAttrInt(link, "fabric_supported", fabricSupported), ncclSuccess);
        if (fabricBwGbps != nullptr) EXPECT_EQ(xmlSetAttr(link, "fabric_bw_gbps", fabricBwGbps), ncclSuccess);
      }
    }
  }

  struct ncclTopoSystem* buildSystemWithPaths(uint64_t host) {
    struct ncclTopoSystem* built = buildSystem(host);
    if (built == nullptr) return nullptr;
    EXPECT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
    return built;
  }

  // What ncclTopoGetSystem() stamps on the fused <system>: 1 when the comm spans cliques (scale-out).
  void setCrossClique(int crossClique) {
    EXPECT_EQ(xmlSetAttrInt(root, "cross_clique", crossClique), ncclSuccess);
  }

  // Two fused hosts of one clique, both stamped with the same fabric_supported.
  struct ncclTopoSystem* buildTwoFabricHosts(uint64_t hostA, uint64_t hostB, int fabricSupported,
                                             int crossClique = 1, const char* fabricBwGbps = nullptr) {
    setCrossClique(crossClique);
    addFabricHost(hostA, /*baseRank=*/0, fabricSupported, fabricBwGbps);
    addFabricHost(hostB, /*baseRank=*/kFabricGpusPerHost, fabricSupported, fabricBwGbps);
    return buildSystemWithPaths(hostA);
  }

  static struct ncclTopoLink* findLinkOfType(struct ncclTopoNode* from,
                                             struct ncclTopoNode* to, int type) {
    if (from == nullptr || to == nullptr) return nullptr;
    for (int i = 0; i < from->nlinks; i++) {
      if (from->links[i].type == type && from->links[i].remNode == to)
        return &from->links[i];
    }
    return nullptr;
  }

  static struct ncclTopoLink* findLink(struct ncclTopoNode* from,
                                       struct ncclTopoNode* to) {
    return findLinkOfType(from, to, LINK_NVL);
  }

  static struct ncclTopoLink* findSysLink(struct ncclTopoNode* from, struct ncclTopoNode* to) {
    if (from == nullptr || to == nullptr) return nullptr;
    for (int i = 0; i < from->nlinks; i++) {
      if (from->links[i].type == LINK_SYS && from->links[i].remNode == to) return &from->links[i];
    }
    return nullptr;
  }

  // Calls f(path, source, target) for every computed path entry of every node.
  template <typename F>
  static void forEachPath(struct ncclTopoSystem* s, F&& f) {
    for (int t1 = 0; t1 < NCCL_TOPO_NODE_TYPES; t1++) {
      for (int n = 0; n < s->nodes[t1].count; n++) {
        struct ncclTopoNode* source = s->nodes[t1].nodes + n;
        for (int t2 = 0; t2 < NCCL_TOPO_NODE_TYPES; t2++) {
          struct ncclTopoLinkList* paths = source->paths[t2];
          if (paths == nullptr) continue;
          for (int i = 0; i < s->nodes[t2].count; i++) f(paths + i, source, s->nodes[t2].nodes + i);
        }
      }
    }
  }

  // Each hop has to leave the node the previous hop reached, starting at source, and the last one
  // has to reach target.
  static void expectPathReaches(const struct ncclTopoLinkList* path,
                                const struct ncclTopoNode* source,
                                const struct ncclTopoNode* target) {
    ASSERT_NE(path->list, nullptr);
    for (int h = 0; h < path->count; h++) {
      const struct ncclTopoNode* from = h == 0 ? source : path->list[h - 1]->remNode;
      bool found = false;
      for (int l = 0; l < from->nlinks; l++) found |= (from->links + l == path->list[h]);
      EXPECT_TRUE(found) << "hop " << h << " does not leave the node it starts from";
    }
    EXPECT_EQ(path->list[path->count - 1]->remNode, target);
  }

  static int countLinksTo(struct ncclTopoNode* from, struct ncclTopoNode* to, int type) {
    int n = 0;
    for (int i = 0; i < from->nlinks; i++) n += from->links[i].type == type && from->links[i].remNode == to;
    return n;
  }

  // Two cross-clique fabric hosts with fabric_bw_gbps=attr on every entry (absent for nullptr): each DEV must
  // have exactly one link to the shared NVS in each direction, however many peer entries it has.
  void expectFabricSwitchBandwidth(const char* attr, float expectedBw) {
    struct ncclTopoSystem* built =
        buildTwoFabricHosts(0x12520, 0x12521, /*fabricSupported=*/1, /*crossClique=*/1, attr);
    ASSERT_NE(built, nullptr);
    ASSERT_EQ(built->nodes[NVS].count, 1);
    struct ncclTopoNode* nvs = built->nodes[NVS].nodes;
    for (int d = 0; d < built->nodes[DEV].count; d++) {
      struct ncclTopoNode* dev = built->nodes[DEV].nodes + d;
      ASSERT_EQ(countLinksTo(dev, nvs, LINK_NVL), 1) << "DEV " << d;
      ASSERT_EQ(countLinksTo(nvs, dev, LINK_NVL), 1) << "DEV " << d;
      EXPECT_FLOAT_EQ(findLink(dev, nvs)->bw, expectedBw) << "DEV " << d;
      EXPECT_FLOAT_EQ(findLink(nvs, dev)->bw, expectedBw) << "DEV " << d;
    }
    ncclTopoFree(built);
  }

  // Takes ownership of built: direct DEV<->DEV links inside each host, none across hosts, no switch.
  void expectDirectPeerLinksOnly(struct ncclTopoSystem* built) {
    ASSERT_NE(built, nullptr);
    EXPECT_EQ(built->nodes[NVS].count, 0);
    const float linkBw = ncclTopoXGMISpeed("gfx1250");
    for (int d = 0; d < built->nodes[DEV].count; d++) {
      struct ncclTopoNode* dev = built->nodes[DEV].nodes + d;
      for (int p = 0; p < built->nodes[DEV].count; p++) {
        if (p == d) continue;
        struct ncclTopoNode* peer = built->nodes[DEV].nodes + p;
        struct ncclTopoLink* link = findLink(dev, peer);
        if (NCCL_TOPO_ID_SYSTEM_ID(dev->id) == NCCL_TOPO_ID_SYSTEM_ID(peer->id)) {
          ASSERT_NE(link, nullptr) << "DEV " << d << " -> DEV " << p;
          EXPECT_FLOAT_EQ(link->bw, linkBw) << "DEV " << d << " -> DEV " << p;
        } else {
          EXPECT_EQ(link, nullptr) << "DEV " << d << " -> DEV " << p << " links across hosts";
        }
      }
    }
    ncclTopoFree(built);
  }

  struct ncclTopoSystem* system = nullptr;
  struct ncclXml* xml = nullptr;
  struct ncclXmlNode* root = nullptr;
};

// Encoding lives in headers; these run on every platform.
TEST_F(TopoTest, MloPartBusId_DoesNotClobberPciFunction) {
  int64_t busFn1 = 0;
  ASSERT_EQ(busIdToInt64("0000:01:00.1", &busFn1), ncclSuccess);
  const int64_t enc0 = NCCL_TOPO_MLOPART_BUSID(busFn1, 0);
  const int64_t enc7 = NCCL_TOPO_MLOPART_BUSID(busFn1, 7);
  EXPECT_NE(enc7, enc0);
  EXPECT_EQ(enc0 & ~NCCL_TOPO_MLOPART_MASK, busFn1);
  EXPECT_EQ(enc7 & ~NCCL_TOPO_MLOPART_MASK, busFn1);
}

// NCCL 2.31.2 (35671f4): Granite Rapids (0xAD/0xAE) and Sierra Forest (0xAF) have
// lower CPUID model IDs than Emerald Rapids (0xCF). The old `modelId >= 0xCF` test
// classified them as Sapphire Rapids, so dual-socket SYS (UPI) bandwidth was 22 GB/s
// instead of 40 GB/s and graph search could under-count channels. Drive a two-NUMA
// Intel XML through ncclTopoGetSystemFromXml() and check CPU model plus the SYS link.
TEST_F(TopoTest, IntelCpu_GnrSrfMapToErpAndUseErpUpiBandwidth) {
  struct Case {
    const char* name;
    int familyId;
    int modelId;
    int expectedModel;
    float expectedSysBw;
  };
  const Case cases[] = {
    {"GraniteRapids", 6, 0xAD, NCCL_TOPO_CPU_MODEL_INTEL_ERP, ERP_QPI_BW},
    {"GraniteRapidsD", 6, 0xAE, NCCL_TOPO_CPU_MODEL_INTEL_ERP, ERP_QPI_BW},
    {"SierraForest", 6, 0xAF, NCCL_TOPO_CPU_MODEL_INTEL_ERP, ERP_QPI_BW},
    // Pins the hole between 0xAF and 0xCF. A rewrite to `modelId >= 0xAD` would
    // still pass GNR/SRF/ERP while promoting this id (and 0xB0..0xCE) to ERP.
    {"RaptorLake", 6, 0xB7, NCCL_TOPO_CPU_MODEL_INTEL_SRP, SRP_QPI_BW},
    {"EmeraldRapids", 6, 0xCF, NCCL_TOPO_CPU_MODEL_INTEL_ERP, ERP_QPI_BW},
    {"SapphireRapids", 6, 0x8F, NCCL_TOPO_CPU_MODEL_INTEL_SRP, SRP_QPI_BW},
    {"Skylake", 6, 0x55, NCCL_TOPO_CPU_MODEL_INTEL_SKL, SKL_QPI_BW},
    {"Broadwell", 6, 0x3F, NCCL_TOPO_CPU_MODEL_INTEL_BDW, BDW_QPI_BW},
    // Pins family 6. Dropping that conjunct would classify this GNR model id as ERP.
    {"NetburstGnrModel", 15, 0xAD, NCCL_TOPO_CPU_MODEL_INTEL_BDW, BDW_QPI_BW},
  };

  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    ASSERT_NO_FATAL_FAILURE(resetXml());
    const uint64_t host = 0x2e31;
    addSystemCpu(host, /*numaId=*/0, "GenuineIntel", c.familyId, c.modelId);
    addSystemCpu(host, /*numaId=*/1, "GenuineIntel", c.familyId, c.modelId);

    struct ncclTopoSystem* built = nullptr;
    ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
    ASSERT_NE(built, nullptr);
    ASSERT_EQ(built->nodes[CPU].count, 2);

    for (int i = 0; i < 2; i++) {
      EXPECT_EQ(built->nodes[CPU].nodes[i].cpu.arch, NCCL_TOPO_CPU_ARCH_X86) << c.name;
      EXPECT_EQ(built->nodes[CPU].nodes[i].cpu.vendor, NCCL_TOPO_CPU_VENDOR_INTEL) << c.name;
      EXPECT_EQ(built->nodes[CPU].nodes[i].cpu.model, c.expectedModel) << c.name;
    }

    struct ncclTopoLink* sys01 = findSysLink(&built->nodes[CPU].nodes[0], &built->nodes[CPU].nodes[1]);
    struct ncclTopoLink* sys10 = findSysLink(&built->nodes[CPU].nodes[1], &built->nodes[CPU].nodes[0]);
    ASSERT_NE(sys01, nullptr) << c.name;
    ASSERT_NE(sys10, nullptr) << c.name;
    EXPECT_FLOAT_EQ(sys01->bw, c.expectedSysBw) << c.name;
    EXPECT_FLOAT_EQ(sys10->bw, c.expectedSysBw) << c.name;

    ncclTopoFree(built);
  }
}

// ncclTopoAddXGMI() is only built on HIP/AMD platforms, so guard these tests
// with the same macro; the #else branch keeps the suite linkable elsewhere.
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

// Positive: a single gfx1250 system with two GPUs gets a bidirectional link at
// the expected bandwidth.
TEST_F(TopoTest, Gfx1250_SingleSystem_BidirectionalLink) {
  const uint64_t host = 0xa1;
  registerHost(0, host);

  struct ncclTopoNode* g0 = addGpu(0, "0000:01:00.0", "gfx1250", 0, 0);
  struct ncclTopoNode* g1 = addGpu(0, "0000:02:00.0", "gfx1250", 1, 1);
  ASSERT_NE(g0, nullptr);
  ASSERT_NE(g1, nullptr);

  struct ncclXmlNode* cpu = addCpu(host);
  addGpuLink(addGpuHolder(cpu, "0000:01:00.0"), "0000:02:00.0", 8);
  addGpuLink(addGpuHolder(cpu, "0000:02:00.0"), "0000:01:00.0", 8);

  ASSERT_EQ(ncclTopoAddXGMI(root, system, nullptr, 0), ncclSuccess);

  struct ncclTopoLink* l01 = findLink(g0, g1);
  struct ncclTopoLink* l10 = findLink(g1, g0);
  ASSERT_NE(l01, nullptr);
  ASSERT_NE(l10, nullptr);
  EXPECT_FLOAT_EQ(l01->bw, 8 * ncclTopoXGMISpeed("gfx1250"));
  EXPECT_FLOAT_EQ(l10->bw, 8 * ncclTopoXGMISpeed("gfx1250"));
}

// Positive (regression): two heterogeneous systems whose GPUs reuse identical
// local bus ids. Links must connect GPUs within the same system only — without
// system-id namespacing, host B's links would incorrectly resolve to host A's
// GPUs.
TEST_F(TopoTest, MultiSystem_SameBusIds_LinksStayWithinSystem) {
  const uint64_t hostA = 0xaa;
  const uint64_t hostB = 0xbb;
  registerHost(0, hostA);
  registerHost(1, hostB);

  // Both systems deliberately use the same local bus ids.
  struct ncclTopoNode* a0 = addGpu(0, "0000:01:00.0", "gfx1250", 0, 0);
  struct ncclTopoNode* a1 = addGpu(0, "0000:02:00.0", "gfx1250", 1, 1);
  struct ncclTopoNode* b0 = addGpu(1, "0000:01:00.0", "gfx1250", 2, 0);
  struct ncclTopoNode* b1 = addGpu(1, "0000:02:00.0", "gfx1250", 3, 1);
  ASSERT_NE(a0, nullptr);
  ASSERT_NE(a1, nullptr);
  ASSERT_NE(b0, nullptr);
  ASSERT_NE(b1, nullptr);

  struct ncclXmlNode* cpuA = addCpu(hostA);
  addGpuLink(addGpuHolder(cpuA, "0000:01:00.0"), "0000:02:00.0", 8);
  addGpuLink(addGpuHolder(cpuA, "0000:02:00.0"), "0000:01:00.0", 8);

  struct ncclXmlNode* cpuB = addCpu(hostB);
  addGpuLink(addGpuHolder(cpuB, "0000:01:00.0"), "0000:02:00.0", 8);
  addGpuLink(addGpuHolder(cpuB, "0000:02:00.0"), "0000:01:00.0", 8);

  ASSERT_EQ(ncclTopoAddXGMI(root, system, nullptr, 0), ncclSuccess);

  // Intra-system links exist for both hosts.
  EXPECT_NE(findLink(a0, a1), nullptr);
  EXPECT_NE(findLink(a1, a0), nullptr);
  EXPECT_NE(findLink(b0, b1), nullptr);
  EXPECT_NE(findLink(b1, b0), nullptr);

  // No cross-system links despite identical local bus ids.
  EXPECT_EQ(findLink(a0, b0), nullptr);
  EXPECT_EQ(findLink(a0, b1), nullptr);
  EXPECT_EQ(findLink(a1, b0), nullptr);
  EXPECT_EQ(findLink(a1, b1), nullptr);
  EXPECT_EQ(findLink(b0, a0), nullptr);
  EXPECT_EQ(findLink(b0, a1), nullptr);
  EXPECT_EQ(findLink(b1, a0), nullptr);
  EXPECT_EQ(findLink(b1, a1), nullptr);
}

// Positive (architecture-agnostic): the same flow works for a non-gfx1250
// architecture and uses that architecture's link speed.
TEST_F(TopoTest, GenericArch_SingleSystem_LinkCreated) {
  const uint64_t host = 0x42;
  registerHost(0, host);

  struct ncclTopoNode* g0 = addGpu(0, "0000:01:00.0", "gfx942", 0, 0);
  struct ncclTopoNode* g1 = addGpu(0, "0000:02:00.0", "gfx942", 1, 1);
  ASSERT_NE(g0, nullptr);
  ASSERT_NE(g1, nullptr);

  struct ncclXmlNode* cpu = addCpu(host);
  addGpuLink(addGpuHolder(cpu, "0000:01:00.0"), "0000:02:00.0", 4);

  ASSERT_EQ(ncclTopoAddXGMI(root, system, nullptr, 0), ncclSuccess);

  struct ncclTopoLink* l = findLink(g0, g1);
  ASSERT_NE(l, nullptr);
  EXPECT_FLOAT_EQ(l->bw, 4 * ncclTopoXGMISpeed("gfx942"));
}

// Negative: the local (parent) GPU referenced by the link node does not exist.
// The builder must report an internal error.
TEST_F(TopoTest, Negative_MissingLocalGpu_ReturnsError) {
  const uint64_t host = 0x1;
  registerHost(0, host);

  // Only the target GPU exists; the parent (bus 0000:01:00.0) does not.
  addGpu(0, "0000:02:00.0", "gfx1250", 1, 1);

  struct ncclXmlNode* cpu = addCpu(host);
  addGpuLink(addGpuHolder(cpu, "0000:01:00.0"), "0000:02:00.0", 8);

  EXPECT_EQ(ncclTopoAddXGMI(root, system, nullptr, 0), ncclInternalError);
}

// Negative (isolation): the link target bus id exists only in another system.
// With system-id namespacing the lookup must not cross the system boundary, so
// no link is created and traversal still succeeds.
TEST_F(TopoTest, Negative_TargetInOtherSystem_NoLink) {
  const uint64_t hostA = 0xaa;
  const uint64_t hostB = 0xbb;
  registerHost(0, hostA);
  registerHost(1, hostB);

  struct ncclTopoNode* a0 = addGpu(0, "0000:01:00.0", "gfx1250", 0, 0);
  struct ncclTopoNode* b1 = addGpu(1, "0000:02:00.0", "gfx1250", 3, 1);
  ASSERT_NE(a0, nullptr);
  ASSERT_NE(b1, nullptr);

  // System 0's GPU targets a bus id that only exists in system 1.
  struct ncclXmlNode* cpuA = addCpu(hostA);
  addGpuLink(addGpuHolder(cpuA, "0000:01:00.0"), "0000:02:00.0", 8);

  ASSERT_EQ(ncclTopoAddXGMI(root, system, nullptr, 0), ncclSuccess);

  EXPECT_EQ(findLink(a0, b1), nullptr);
  EXPECT_EQ(a0->nlinks, 0);
}

// Negative: a required attribute (count) is missing from the link entry.
TEST_F(TopoTest, Negative_MissingCountAttr_ReturnsError) {
  const uint64_t host = 0x1;
  registerHost(0, host);

  addGpu(0, "0000:01:00.0", "gfx1250", 0, 0);
  addGpu(0, "0000:02:00.0", "gfx1250", 1, 1);

  struct ncclXmlNode* cpu = addCpu(host);
  struct ncclXmlNode* holder = addGpuHolder(cpu, "0000:01:00.0");

  struct ncclXmlNode* link = nullptr;
  ASSERT_EQ(xmlAddNode(xml, holder, "xgmi", &link), ncclSuccess);
  ASSERT_EQ(xmlSetAttr(link, "target", "0000:02:00.0"), ncclSuccess);
  ASSERT_EQ(xmlSetAttr(link, "tclass", "0x03"), ncclSuccess);
  // Intentionally omit the "count" attribute.

  EXPECT_EQ(ncclTopoAddXGMI(root, system, nullptr, 0), ncclInternalError);
}

// End-to-end: drive the full ncclTopoGetSystemFromXml() entry point with a
// complete single-node topology and verify the resulting system has the
// expected XGMI links. This exercises the ncclTopoAddXGMI() call site inside
// ncclTopoGetSystemFromXml (not just the function in isolation).
TEST_F(TopoTest, GetSystemFromXml_SingleSystem_BuildsLinks) {
  const uint64_t host = 0x1234;

  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pci0 = addGpuPci(cpu, "0000:01:00.0", "gfx942", 0, 0);
  struct ncclXmlNode* pci1 = addGpuPci(cpu, "0000:02:00.0", "gfx942", 1, 1);
  addGpuLink(pci0, "0000:02:00.0", 8);
  addGpuLink(pci1, "0000:01:00.0", 8);

  struct ncclTopoSystem* built = nullptr;
  ASSERT_EQ(RcclUnitTesting::fillMissingRailPlane(xml), ncclSuccess);
  ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
  ASSERT_NE(built, nullptr);

  int64_t bus0 = 0, bus1 = 0;
  ASSERT_EQ(busIdToInt64("0000:01:00.0", &bus0), ncclSuccess);
  ASSERT_EQ(busIdToInt64("0000:02:00.0", &bus1), ncclSuccess);

  // XGMI links attach to DEV nodes (stored at NCCL_TOPO_ID(systemId, busId));
  // GPU rank nodes live at a separate NCCL_TOPO_GPU_LOCAL_ID.
  struct ncclTopoNode* d0 = nullptr;
  struct ncclTopoNode* d1 = nullptr;
  ASSERT_EQ(ncclTopoGetNode(built, &d0, DEV, NCCL_TOPO_ID(0, bus0)), ncclSuccess);
  ASSERT_EQ(ncclTopoGetNode(built, &d1, DEV, NCCL_TOPO_ID(0, bus1)), ncclSuccess);
  ASSERT_NE(d0, nullptr);
  ASSERT_NE(d1, nullptr);

  struct ncclTopoLink* l01 = findLink(d0, d1);
  struct ncclTopoLink* l10 = findLink(d1, d0);
  ASSERT_NE(l01, nullptr);
  ASSERT_NE(l10, nullptr);
  EXPECT_FLOAT_EQ(l01->bw, 8 * ncclTopoXGMISpeed("gfx942"));
  EXPECT_FLOAT_EQ(l10->bw, 8 * ncclTopoXGMISpeed("gfx942"));

  ncclTopoFree(built);
}

// Under the 2.30 DEV model a direct XGMI GPU->GPU path is the 3-hop
// GPU-DEV-DEV-GPU route, typed PATH_NVL — the predicate the matching fixes use.
TEST_F(TopoTest, DevModel_DirectXgmiPath_IsThreeHopNvl) {
  const uint64_t host = 0x55;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pci0 = addGpuPci(cpu, "0000:01:00.0", "gfx942", 0, 0);
  struct ncclXmlNode* pci1 = addGpuPci(cpu, "0000:02:00.0", "gfx942", 1, 1);
  addGpuLink(pci0, "0000:02:00.0", 8);
  addGpuLink(pci1, "0000:01:00.0", 8);

  struct ncclTopoSystem* built = nullptr;
  ASSERT_EQ(RcclUnitTesting::fillMissingRailPlane(xml), ncclSuccess);
  ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
  ASSERT_EQ(built->nodes[GPU].count, 2);

  // paths[GPU] is indexed by GPU node index; GPU 0 -> GPU 1 is direct.
  struct ncclTopoLinkList* p01 = built->nodes[GPU].nodes[0].paths[GPU] + 1;
  EXPECT_EQ(p01->type, PATH_NVL);
  EXPECT_EQ(p01->count, 3);

  ncclTopoFree(built);
}

// An indirect XGMI route (through a middle GPU's DEV) is the 4-hop path and must
// not be mistaken for a direct link; the count<=3 filters depend on this.
TEST_F(TopoTest, DevModel_IndirectXgmiPath_IsFourHops) {
  const uint64_t host = 0x56;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pci0 = addGpuPci(cpu, "0000:01:00.0", "gfx942", 0, 0);
  struct ncclXmlNode* pci1 = addGpuPci(cpu, "0000:02:00.0", "gfx942", 1, 1);
  struct ncclXmlNode* pci2 = addGpuPci(cpu, "0000:03:00.0", "gfx942", 2, 2);
  // Chain 0<->1 and 1<->2 are direct XGMI; 0 and 2 are not directly linked.
  addGpuLink(pci0, "0000:02:00.0", 8);
  addGpuLink(pci1, "0000:01:00.0", 8);
  addGpuLink(pci1, "0000:03:00.0", 8);
  addGpuLink(pci2, "0000:02:00.0", 8);

  struct ncclTopoSystem* built = nullptr;
  ASSERT_EQ(RcclUnitTesting::fillMissingRailPlane(xml), ncclSuccess);
  ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
  ASSERT_EQ(built->nodes[GPU].count, 3);

  auto idxByRank = [&](int rank) -> int {
    for (int i = 0; i < built->nodes[GPU].count; i++)
      if (built->nodes[GPU].nodes[i].gpu.rank == rank) return i;
    return -1;
  };
  int i0 = idxByRank(0), i2 = idxByRank(2);
  ASSERT_GE(i0, 0);
  ASSERT_GE(i2, 0);

  struct ncclTopoLinkList* p02 = built->nodes[GPU].nodes[i0].paths[GPU] + i2;
  EXPECT_EQ(p02->count, 4);
  EXPECT_GT(p02->count, 3); // excluded by the direct-XGMI filter

  ncclTopoFree(built);
}

TEST_F(TopoTest, GetSystemFromXml_MloPartOnNonzeroPhysicalFunction) {
  const uint64_t host = 0x77;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pci = addGpuPci(cpu, "0000:03:00.1", "gfx942", 0, 0, /*mloPart=*/0);
  struct ncclXmlNode* gpu0 = nullptr;
  ASSERT_EQ(xmlGetSub(pci, "gpu", &gpu0), ncclSuccess);
  struct ncclXmlNode* gpu1 = addGpuUnderPci(pci, "gfx942", 1, 1, /*mloPart=*/1);
  addGpuLink(gpu0, "0000:03:00.1", 1, PCI_ACCELERATOR_CLASS);
  addGpuLink(gpu1, "0000:03:00.0", 1, PCI_ACCELERATOR_CLASS);

  struct ncclTopoSystem* built = nullptr;
  ASSERT_EQ(RcclUnitTesting::fillMissingRailPlane(xml), ncclSuccess);
  ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[DEV].count, 2);
  EXPECT_NE(findLink(built->nodes[DEV].nodes, built->nodes[DEV].nodes + 1), nullptr);
  EXPECT_NE(findLink(built->nodes[DEV].nodes + 1, built->nodes[DEV].nodes), nullptr);
  ncclTopoFree(built);
}

// CPX: eight HIP partitions (mlopart 0-7) hang off the physical function-0 PCI
// node. Overlay bits must stay above the PCI function nibble.
TEST_F(TopoTest, GetSystemFromXml_CpxEightMlopartsUnderPhysicalPci) {
  const uint64_t host = 0xc0;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pci = addGpuPci(cpu, "0000:0c:00.0", "gfx942", 0, 0, /*mloPart=*/0);
  struct ncclXmlNode* gpu0 = nullptr;
  ASSERT_EQ(xmlGetSub(pci, "gpu", &gpu0), ncclSuccess);
  ASSERT_NE(gpu0, nullptr);
  struct ncclXmlNode* gpus[NCCL_TOPO_MLOPART_DEV_MAX] = {};
  gpus[0] = gpu0;
  for (int p = 1; p < NCCL_TOPO_MLOPART_DEV_MAX; p++) {
    gpus[p] = addGpuUnderPci(pci, "gfx942", p, p, p);
  }
  for (int p = 0; p < NCCL_TOPO_MLOPART_DEV_MAX; p++) {
    char tgt[32];
    snprintf(tgt, sizeof(tgt), "0000:0c:00.%d", (p + 1) % NCCL_TOPO_MLOPART_DEV_MAX);
    addGpuLink(gpus[p], tgt, 1, PCI_ACCELERATOR_CLASS);
  }

  struct ncclTopoSystem* built = nullptr;
  ASSERT_EQ(RcclUnitTesting::fillMissingRailPlane(xml), ncclSuccess);
  ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[DEV].count, NCCL_TOPO_MLOPART_DEV_MAX);
  ASSERT_EQ(built->nodes[GPU].count, NCCL_TOPO_MLOPART_DEV_MAX);

  int64_t bus0 = 0;
  ASSERT_EQ(busIdToInt64("0000:0c:00.0", &bus0), ncclSuccess);
  for (int p = 0; p < NCCL_TOPO_MLOPART_DEV_MAX; p++) {
    struct ncclTopoNode* dev = nullptr;
    ASSERT_EQ(ncclTopoGetNode(built, &dev, DEV,
                              NCCL_TOPO_ID(0, NCCL_TOPO_MLOPART_BUSID(bus0, p))),
              ncclSuccess);
    ASSERT_NE(dev, nullptr);
    EXPECT_EQ(NCCL_TOPO_ID_LOCAL_ID(dev->id) & 0xf, 0);
    EXPECT_NE(findLink(dev, built->nodes[DEV].nodes + (p + 1) % NCCL_TOPO_MLOPART_DEV_MAX), nullptr);
  }

  ncclTopoFree(built);
}

// Two CPX partitions of one physical device are XGMI peers: sysfs reports the link between their
// PCI functions and ncclTopoAddXGMI() wires it onto their DEV nodes. ncclTopoAddGpuSub() used to
// also connect the siblings with LINK_LOC, and since PATH_LOC outranks PATH_NVL in the path search
// that shadowed the real XGMI links, hiding the peer from everything keyed on PATH_NVL (P2P channel
// counts, XGMI classification) and leaving it with the PCIe fallbacks.
//
// The hop is rated at MLOPART_LOC_BW, not at the width sysfs reports: the report carries an
// inter-device XGMI width, while the partitions actually reach each other over the much wider
// on-package fabric, and ncclTopoSearch's followPath() spends link bw as a budget. The report here
// names four widths so the test can tell the two apart -- a sibling link left at 4 * the XGMI
// width would pass any assertion that only pinned it to one.
TEST_F(TopoTest, MloPartSiblingPath_IsNvlAtOnPackageBw) {
  const uint64_t host = 0xc1;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pci = addGpuPci(cpu, "0000:0c:00.0", "gfx942", 0, 0, /*mloPart=*/0);
  struct ncclXmlNode* gpu0 = nullptr;
  ASSERT_EQ(xmlGetSub(pci, "gpu", &gpu0), ncclSuccess);
  ASSERT_NE(gpu0, nullptr);
  struct ncclXmlNode* gpu1 = addGpuUnderPci(pci, "gfx942", 1, 1, /*mloPart=*/1);
  // A partition is addressed by its PCI function nibble, so partition 1 is function 1.
  addGpuLink(gpu0, "0000:0c:00.1", 4, PCI_ACCELERATOR_CLASS);
  addGpuLink(gpu1, "0000:0c:00.0", 4, PCI_ACCELERATOR_CLASS);

  struct ncclTopoSystem* built = nullptr;
  ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[DEV].count, 2);
  ASSERT_EQ(built->nodes[GPU].count, 2);

  struct ncclTopoLink* l01 = findLink(built->nodes[DEV].nodes, built->nodes[DEV].nodes + 1);
  struct ncclTopoLink* l10 = findLink(built->nodes[DEV].nodes + 1, built->nodes[DEV].nodes);
  ASSERT_NE(l01, nullptr);
  ASSERT_NE(l10, nullptr);
  EXPECT_FLOAT_EQ(l01->bw, MLOPART_LOC_BW);
  EXPECT_FLOAT_EQ(l10->bw, MLOPART_LOC_BW);
  // The XGMI link is the only one between the siblings: a LINK_LOC entry alongside it is what
  // used to shadow it in the path search.
  EXPECT_EQ(findLinkOfType(built->nodes[DEV].nodes, built->nodes[DEV].nodes + 1, LINK_LOC), nullptr);
  EXPECT_EQ(findLinkOfType(built->nodes[DEV].nodes + 1, built->nodes[DEV].nodes, LINK_LOC), nullptr);

  ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
  struct ncclTopoLinkList* p01 = built->nodes[GPU].nodes[0].paths[GPU] + 1;
  EXPECT_EQ(p01->type, PATH_NVL);
  EXPECT_FLOAT_EQ(p01->bw, MLOPART_LOC_BW);

  ncclTopoFree(built);
}

// A platform that reports no XGMI between the partitions of one device must not leave them
// unreachable: ncclTopoConnectMloPartSiblings() links whatever the XGMI pass left unconnected.
TEST_F(TopoTest, MloPartSiblings_LinkedWhenXgmiUnreported) {
  const uint64_t host = 0xc2;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pci = addGpuPci(cpu, "0000:0c:00.0", "gfx942", 0, 0, /*mloPart=*/0);
  addGpuUnderPci(pci, "gfx942", 1, 1, /*mloPart=*/1);
  // No addGpuLink() calls: the partitions have no XGMI entries in the XML.

  struct ncclTopoSystem* built = nullptr;
  ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[DEV].count, 2);
  ASSERT_EQ(built->nodes[GPU].count, 2);

  struct ncclTopoLink* l01 = findLink(built->nodes[DEV].nodes, built->nodes[DEV].nodes + 1);
  struct ncclTopoLink* l10 = findLink(built->nodes[DEV].nodes + 1, built->nodes[DEV].nodes);
  ASSERT_NE(l01, nullptr);
  ASSERT_NE(l10, nullptr);
  EXPECT_FLOAT_EQ(l01->bw, MLOPART_LOC_BW);
  EXPECT_FLOAT_EQ(l10->bw, MLOPART_LOC_BW);
  EXPECT_EQ(findLinkOfType(built->nodes[DEV].nodes, built->nodes[DEV].nodes + 1, LINK_LOC), nullptr);
  EXPECT_EQ(findLinkOfType(built->nodes[DEV].nodes + 1, built->nodes[DEV].nodes, LINK_LOC), nullptr);

  ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
  struct ncclTopoLinkList* p01 = built->nodes[GPU].nodes[0].paths[GPU] + 1;
  EXPECT_EQ(p01->type, PATH_NVL);

  ncclTopoFree(built);
}

// A one-sided XGMI report (partition 0 names partition 1, not the reverse) leaves the pair with a
// link in one direction only, since ncclTopoAddXGMI() connects just the reporting DEV for a GPU
// target. Both directions must end at MLOPART_LOC_BW regardless. The reported one must be re-rated
// rather than topped up: ncclTopoConnectNodes() accumulates, so adding to it would leave 0->1
// above the on-package bw while 1->0 sat at it, and the two ranks of the pair would then read
// different bandwidths off their directional paths.
TEST_F(TopoTest, MloPartSiblings_OneSidedXgmiRatesBothDirectionsAtOnPackageBw) {
  const uint64_t host = 0xc3;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pci = addGpuPci(cpu, "0000:0c:00.0", "gfx942", 0, 0, /*mloPart=*/0);
  struct ncclXmlNode* gpu0 = nullptr;
  ASSERT_EQ(xmlGetSub(pci, "gpu", &gpu0), ncclSuccess);
  ASSERT_NE(gpu0, nullptr);
  addGpuUnderPci(pci, "gfx942", 1, 1, /*mloPart=*/1);
  // Only partition 0 reports the link; partition 1 gets no <xgmi> entry.
  addGpuLink(gpu0, "0000:0c:00.1", 4, PCI_ACCELERATOR_CLASS);

  struct ncclTopoSystem* built = nullptr;
  ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[DEV].count, 2);
  ASSERT_EQ(built->nodes[GPU].count, 2);

  struct ncclTopoLink* l01 = findLink(built->nodes[DEV].nodes, built->nodes[DEV].nodes + 1);
  struct ncclTopoLink* l10 = findLink(built->nodes[DEV].nodes + 1, built->nodes[DEV].nodes);
  ASSERT_NE(l01, nullptr);
  ASSERT_NE(l10, nullptr);
  EXPECT_FLOAT_EQ(l01->bw, MLOPART_LOC_BW);
  EXPECT_FLOAT_EQ(l10->bw, MLOPART_LOC_BW);

  ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
  struct ncclTopoLinkList* p01 = built->nodes[GPU].nodes[0].paths[GPU] + 1;
  struct ncclTopoLinkList* p10 = built->nodes[GPU].nodes[1].paths[GPU];
  EXPECT_EQ(p01->type, PATH_NVL);
  EXPECT_EQ(p10->type, PATH_NVL);
  EXPECT_FLOAT_EQ(p01->bw, p10->bw);

  ncclTopoFree(built);
}

// All eight CPX partitions of one physical device are XGMI peers, but a platform only has to
// report the links it observes. An eight-partition device that reports a ring names 8 of the 56
// ordered pairs and leaves the other 48 to ncclTopoConnectMloPartSiblings(), which is the only
// case that exercises the N-way mesh it builds. Every pair must come out LINK_NVL at
// MLOPART_LOC_BW, reported or not. A partitioned node is where rating these hops at an XGMI width
// does real damage: ncclTopoSearch's followPath() spends link bw as a budget, and 56 hops of it
// walk the balanced-tree search down the whole speed array.
TEST_F(TopoTest, MloPartSiblings_EightPartitionsFormFullNvlMesh) {
  const uint64_t host = 0xc4;
  const int nParts = NCCL_TOPO_MLOPART_DEV_MAX;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pci = addGpuPci(cpu, "0000:0c:00.0", "gfx942", 0, 0, /*mloPart=*/0);
  struct ncclXmlNode* gpus[NCCL_TOPO_MLOPART_DEV_MAX] = {};
  ASSERT_EQ(xmlGetSub(pci, "gpu", &gpus[0]), ncclSuccess);
  ASSERT_NE(gpus[0], nullptr);
  for (int p = 1; p < nParts; p++) gpus[p] = addGpuUnderPci(pci, "gfx942", p, p, p);
  // Only the ring is reported: partition p names its successor and nothing else.
  for (int p = 0; p < nParts; p++) {
    char tgt[32];
    snprintf(tgt, sizeof(tgt), "0000:0c:00.%d", (p + 1) % nParts);
    addGpuLink(gpus[p], tgt, 4, PCI_ACCELERATOR_CLASS);
  }

  struct ncclTopoSystem* built = nullptr;
  ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[DEV].count, nParts);
  ASSERT_EQ(built->nodes[GPU].count, nParts);

  // Every ordered pair, so the assertion does not depend on which DEV node holds which partition.
  for (int a = 0; a < nParts; a++) {
    for (int b = 0; b < nParts; b++) {
      if (a == b) continue;
      struct ncclTopoLink* link = findLink(built->nodes[DEV].nodes + a, built->nodes[DEV].nodes + b);
      ASSERT_NE(link, nullptr) << "no XGMI link from DEV " << a << " to DEV " << b;
      EXPECT_FLOAT_EQ(link->bw, MLOPART_LOC_BW) << "DEV " << a << " to DEV " << b;
    }
  }

  ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
  for (int a = 0; a < nParts; a++) {
    for (int b = 0; b < nParts; b++) {
      if (a == b) continue;
      struct ncclTopoLinkList* path = built->nodes[GPU].nodes[a].paths[GPU] + b;
      EXPECT_EQ(path->type, PATH_NVL) << "GPU " << a << " to GPU " << b;
      EXPECT_FLOAT_EQ(path->bw, MLOPART_LOC_BW) << "GPU " << a << " to GPU " << b;
    }
  }

  ncclTopoFree(built);
}

// parseRome4P2H() sets RCCL_TOPO_4P2H_ROME from romeTopo.nLinks as soon as a system has more than
// four GPUs, whether or not one of its models matched, and ncclTopoCompute() then caps the ring at
// 2 channels. The partitions of one physical device are not a hive: while they were PATH_LOC the
// link count stayed 0 and the flag never armed, and retyping them must not change that. Eight
// partitions is the shape that reaches it -- five to eight ranks on one device -- and the cost of
// getting it wrong is a ring 64x narrower than the one the search would otherwise build.
TEST_F(TopoTest, MloPartSiblings_DoNotCountAsRomeHiveLinks) {
  const uint64_t host = 0xc6;
  const int nParts = NCCL_TOPO_MLOPART_DEV_MAX;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pci = addGpuPci(cpu, "0000:0c:00.0", "gfx942", 0, 0, /*mloPart=*/0);
  struct ncclXmlNode* gpus[NCCL_TOPO_MLOPART_DEV_MAX] = {};
  ASSERT_EQ(xmlGetSub(pci, "gpu", &gpus[0]), ncclSuccess);
  ASSERT_NE(gpus[0], nullptr);
  for (int p = 1; p < nParts; p++) gpus[p] = addGpuUnderPci(pci, "gfx942", p, p, p);
  for (int p = 0; p < nParts; p++) {
    char tgt[32];
    snprintf(tgt, sizeof(tgt), "0000:0c:00.%d", (p + 1) % nParts);
    addGpuLink(gpus[p], tgt, 4, PCI_ACCELERATOR_CLASS);
  }

  struct ncclTopoSystem* built = nullptr;
  ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[GPU].count, nParts);
  ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
  ASSERT_FALSE(built->type & RCCL_TOPO_4P2H_ROME);

  struct ncclTopoGraph graph;
  memset(&graph, 0, sizeof(graph));
  graph.pattern = NCCL_TOPO_PATTERN_RING;
  graph.minChannels = 1;
  graph.maxChannels = MAXCHANNELS / 2;
  ASSERT_EQ(parseRome4P2H(built, &graph, nullptr), ncclSuccess);
  EXPECT_FALSE(built->type & RCCL_TOPO_4P2H_ROME)
    << "partitions of one device were taken for a Rome 4P2H hive, capping the ring at 2 channels";

  ncclTopoFree(built);
}

// What the collective search makes of a node that is one device's partitions. Rating the
// on-package hop at MLOPART_LOC_BW hands ncclTopoSearch a hop roughly 54 XGMI widths deep, and the
// risk in that is the search spending it: followPath() charges every channel bwIntra against each
// link it crosses, so a channel that claimed the hop's rating -- or anything near it -- would both
// misdescribe what one channel can carry and let the count run on until the rating was used up,
// which on this fixture is over a hundred channels before the hop pushes back at all. It must stay
// bounded by the caller's cap instead, for the ring and the tree alike.
TEST_F(TopoTest, MloPartSiblings_OneDeviceRingAndTreeStayWithinTheChannelCap) {
  const uint64_t host = 0xc8;
  const int nParts = NCCL_TOPO_MLOPART_DEV_MAX;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pci = addGpuPci(cpu, "0000:0c:00.0", "gfx942", 0, 0, /*mloPart=*/0);
  struct ncclXmlNode* gpus[NCCL_TOPO_MLOPART_DEV_MAX] = {};
  ASSERT_EQ(xmlGetSub(pci, "gpu", &gpus[0]), ncclSuccess);
  ASSERT_NE(gpus[0], nullptr);
  for (int p = 1; p < nParts; p++) gpus[p] = addGpuUnderPci(pci, "gfx942", p, p, p);
  for (int p = 0; p < nParts; p++) {
    char tgt[32];
    snprintf(tgt, sizeof(tgt), "0000:0c:00.%d", (p + 1) % nParts);
    addGpuLink(gpus[p], tgt, 4, PCI_ACCELERATOR_CLASS);
  }

  struct ncclTopoSystem* built = nullptr;
  ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[GPU].count, nParts);
  ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
  built->nRanks = nParts;
  ASSERT_EQ(ncclTopoSearchInit(built), ncclSuccess);

  // Several caps rather than one, all well under the hundred-odd the rating alone would allow, so
  // that what is pinned is the count tracking the cap rather than one number that a count coming
  // from somewhere else could still happen to match.
  const int caps[] = {4, 8, 16, 32};
  const float xgmiWidth = ncclTopoXGMISpeed("gfx942");
  ASSERT_GT(MLOPART_LOC_BW / xgmiWidth, (float)caps[sizeof(caps) / sizeof(caps[0]) - 1]);

  const int patterns[] = {NCCL_TOPO_PATTERN_RING, NCCL_TOPO_PATTERN_BALANCED_TREE};
  for (int pattern : patterns) {
    for (int cap : caps) {
      struct ncclTopoGraph graph;
      memset(&graph, 0, sizeof(graph));
      graph.pattern = pattern;
      graph.minChannels = 1;
      graph.maxChannels = cap;
      ASSERT_EQ(ncclTopoCompute(built, &graph), ncclSuccess) << "pattern " << pattern << " cap " << cap;

      EXPECT_EQ(graph.nChannels, cap)
        << "pattern " << pattern << ": channel count did not follow the cap";
      // Each of them worth one XGMI hop, not a share of the hop's rating. speedArrayIntra tops out
      // at the width, so a channel rated above it did not come from that array; one rated below it
      // means the search could not lay the channel at full width and settled for less.
      EXPECT_FLOAT_EQ(graph.bwIntra, xgmiWidth) << "pattern " << pattern << " cap " << cap;
    }
  }

  ncclTopoFree(built);
}

// ncclTopoConnectMloPartSiblings() walks every DEV node and rewrites the bw of the links it finds,
// so it has to be selective about which ones: a node with more than one physical device carries
// inter-device XGMI links on the same DEV nodes, and those must keep the width sysfs reported for
// them. Two partitioned devices with a wider link between them than within them separate the two
// ratings -- a pass that re-rated by DEV node rather than by sibling would pull the inter-device
// link up to MLOPART_LOC_BW and hand the graph search a budget no XGMI link can deliver.
TEST_F(TopoTest, MloPartSiblings_LeaveInterDeviceXgmiAtItsReportedWidth) {
  const uint64_t host = 0xc5;
  const int interDeviceCount = 8;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pciA = addGpuPci(cpu, "0000:0c:00.0", "gfx942", /*rank=*/0, /*dev=*/0, /*mloPart=*/0);
  struct ncclXmlNode* gpuA0 = nullptr;
  ASSERT_EQ(xmlGetSub(pciA, "gpu", &gpuA0), ncclSuccess);
  ASSERT_NE(gpuA0, nullptr);
  struct ncclXmlNode* gpuA1 = addGpuUnderPci(pciA, "gfx942", /*rank=*/1, /*dev=*/1, /*mloPart=*/1);
  struct ncclXmlNode* pciB = addGpuPci(cpu, "0000:22:00.0", "gfx942", /*rank=*/2, /*dev=*/2, /*mloPart=*/0);
  struct ncclXmlNode* gpuB0 = nullptr;
  ASSERT_EQ(xmlGetSub(pciB, "gpu", &gpuB0), ncclSuccess);
  ASSERT_NE(gpuB0, nullptr);
  struct ncclXmlNode* gpuB1 = addGpuUnderPci(pciB, "gfx942", /*rank=*/3, /*dev=*/3, /*mloPart=*/1);

  // Within each device, the partitions report each other at four widths.
  addGpuLink(gpuA0, "0000:0c:00.1", 4, PCI_ACCELERATOR_CLASS);
  addGpuLink(gpuA1, "0000:0c:00.0", 4, PCI_ACCELERATOR_CLASS);
  addGpuLink(gpuB0, "0000:22:00.1", 4, PCI_ACCELERATOR_CLASS);
  addGpuLink(gpuB1, "0000:22:00.0", 4, PCI_ACCELERATOR_CLASS);
  // Between the devices, a wider link, so the two ratings cannot be confused.
  addGpuLink(gpuA0, "0000:22:00.0", interDeviceCount, PCI_ACCELERATOR_CLASS);
  addGpuLink(gpuB0, "0000:0c:00.0", interDeviceCount, PCI_ACCELERATOR_CLASS);

  struct ncclTopoSystem* built = nullptr;
  ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[DEV].count, 4);
  ASSERT_EQ(built->nodes[GPU].count, 4);

  // Address the partitions by rank rather than by node index, which the XML ordering does not pin.
  struct ncclTopoNode* gpuOfRank[4] = {};
  for (int i = 0; i < built->nodes[GPU].count; i++) {
    struct ncclTopoNode* gpu = built->nodes[GPU].nodes + i;
    ASSERT_GE(gpu->gpu.rank, 0);
    ASSERT_LT(gpu->gpu.rank, 4);
    gpuOfRank[gpu->gpu.rank] = gpu;
  }
  for (int r = 0; r < 4; r++) {
    ASSERT_NE(gpuOfRank[r], nullptr) << "no GPU node for rank " << r;
    ASSERT_NE(gpuOfRank[r]->gpu.parent, nullptr) << "rank " << r << " has no DEV node";
  }

  const float interDeviceBw = interDeviceCount * ncclTopoXGMISpeed("gfx942");
  ASSERT_NE(interDeviceBw, MLOPART_LOC_BW);
  // ranks 0,1 partition one device; ranks 2,3 the other.
  const int siblingPairs[2][2] = {{0, 1}, {2, 3}};
  for (auto& pair : siblingPairs) {
    EXPECT_TRUE(ncclTopoIsMloPartSibling(gpuOfRank[pair[0]], gpuOfRank[pair[1]]));
    for (int d = 0; d < 2; d++) {
      struct ncclTopoNode* from = gpuOfRank[pair[d]]->gpu.parent;
      struct ncclTopoNode* to = gpuOfRank[pair[1 - d]]->gpu.parent;
      struct ncclTopoLink* link = findLink(from, to);
      ASSERT_NE(link, nullptr) << "no sibling link for ranks " << pair[d] << " -> " << pair[1 - d];
      EXPECT_FLOAT_EQ(link->bw, MLOPART_LOC_BW) << "ranks " << pair[d] << " -> " << pair[1 - d];
    }
  }

  // The reported hop between the two devices keeps its own width in both directions.
  EXPECT_FALSE(ncclTopoIsMloPartSibling(gpuOfRank[0], gpuOfRank[2]));
  struct ncclTopoLink* lAB = findLink(gpuOfRank[0]->gpu.parent, gpuOfRank[2]->gpu.parent);
  struct ncclTopoLink* lBA = findLink(gpuOfRank[2]->gpu.parent, gpuOfRank[0]->gpu.parent);
  ASSERT_NE(lAB, nullptr);
  ASSERT_NE(lBA, nullptr);
  EXPECT_FLOAT_EQ(lAB->bw, interDeviceBw);
  EXPECT_FLOAT_EQ(lBA->bw, interDeviceBw);

  ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
  struct ncclTopoLinkList* pSibling = gpuOfRank[0]->paths[GPU] + (gpuOfRank[1] - built->nodes[GPU].nodes);
  struct ncclTopoLinkList* pInterDevice = gpuOfRank[0]->paths[GPU] + (gpuOfRank[2] - built->nodes[GPU].nodes);
  EXPECT_EQ(pSibling->type, PATH_NVL);
  EXPECT_FLOAT_EQ(pSibling->bw, MLOPART_LOC_BW);
  EXPECT_EQ(pInterDevice->type, PATH_NVL);
  EXPECT_FLOAT_EQ(pInterDevice->bw, interDeviceBw);

  ncclTopoFree(built);
}

// What a sibling peer resolves to in P2P channels per peer. ncclTopoGetNchannels() derives that
// count for a real XGMI hop by dividing the path bw by one XGMI width, which an on-package hop has
// no width to be read out of, so it states MLOPART_P2P_NCHANNELS instead. Without that branch the
// division reads MLOPART_LOC_BW as a ~54-link stack and a sibling peer resolves to 4 * that, which
// is what the width-derived figure below stands in for.
TEST_F(TopoTest, MloPartSiblings_PerPeerChannelsComeFromTheMloPartCount) {
  const uint64_t host = 0xc7;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pci = addGpuPci(cpu, "0000:0c:00.0", "gfx942", /*rank=*/0, /*dev=*/0, /*mloPart=*/0);
  struct ncclXmlNode* gpu0 = nullptr;
  ASSERT_EQ(xmlGetSub(pci, "gpu", &gpu0), ncclSuccess);
  ASSERT_NE(gpu0, nullptr);
  struct ncclXmlNode* gpu1 = addGpuUnderPci(pci, "gfx942", /*rank=*/1, /*dev=*/1, /*mloPart=*/1);
  addGpuLink(gpu0, "0000:0c:00.1", 4, PCI_ACCELERATOR_CLASS);
  addGpuLink(gpu1, "0000:0c:00.0", 4, PCI_ACCELERATOR_CLASS);

  struct ncclTopoSystem* built = nullptr;
  ASSERT_EQ(ncclTopoGetSystemFromXml(xml, &built, host), ncclSuccess);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[GPU].count, 2);
  ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);

  // ncclComm is several MB (channels[MAXCHANNELS] and the planner's wip plan), so heap-allocate
  // it rather than put it on the test thread's stack. Same reason as P2pChannelsComm.
  std::unique_ptr<struct ncclComm> comm(new ncclComm());
  memset(comm.get(), 0, sizeof(*comm));
  comm->topo = built;
  comm->rank = 0;
  comm->nRanks = 2;
  comm->nNodes = 1;
  comm->config.maxP2pPeers = NCCL_CONFIG_UNDEF_INT;

  ASSERT_EQ(ncclTopoComputeP2pChannelsPerPeer(comm.get()), ncclSuccess);
  const int widthDerived = 4 * (int)(MLOPART_LOC_BW / ncclTopoXGMISpeed("gfx942"));
  ASSERT_NE(widthDerived, MLOPART_P2P_NCHANNELS) << "the two ratings must be distinguishable";
  EXPECT_EQ(comm->p2pnChannelsPerPeer, MLOPART_P2P_NCHANNELS);
  EXPECT_EQ(comm->p2pMaxPeers, 2) << "an unset maxP2pPeers resolves to the rank count";

  ncclTopoFree(built);
}

// GDR for an MLOPart partition is a property of the physical GPU: every CPX partition is a HIP
// logical device behind one PCI function, so a NIC one switch away is PATH_PXB for all of them and
// GDR must be enabled for all of them. Before the rework ncclTopoCheckGdr() refused GDR to any
// partition, and ncclTopoComputePaths() then diverted those GPU<->NET paths through the local CPU,
// degrading PXB to PHB on exactly the entries parseRomeSystem() matches its gdrLevel presets on.
TEST_F(TopoTest, CheckGdr_CpxPartitionsUsePhysicalGpuDistance) {
  struct ncclTopoSystem* built = buildRailSystem(0xd0, NCCL_TOPO_MLOPART_DEV_MAX, /*partitioned=*/true);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
  ASSERT_EQ(built->nodes[GPU].count, NCCL_TOPO_MLOPART_DEV_MAX);
  ASSERT_EQ(built->nodes[NET].count, 1);

  const int64_t netId = built->nodes[NET].nodes[0].id;
  for (int p = 0; p < NCCL_TOPO_MLOPART_DEV_MAX; p++) {
    struct ncclTopoNode* gpu = built->nodes[GPU].nodes + p;
    SCOPED_TRACE(testing::Message() << "partition " << p << " mlopart " << gpu->gpu.mloPart);
    enum ncclTopoGdrMode mode = ncclTopoGdrModeDisable;
    ASSERT_EQ(ncclTopoCheckGdr(built, gpu->gpu.rank, netId, /*read=*/0, &mode), ncclSuccess);
    EXPECT_NE(mode, ncclTopoGdrModeDisable);
    // The decision must leave the rail-local hop alone rather than divert it through the CPU,
    // and it must agree with the physical device's own distance to the same NIC.
    ASSERT_NE(gpu->gpu.parent, nullptr);
    EXPECT_EQ(gpu->paths[NET][0].type, PATH_PXB);
    EXPECT_EQ(gpu->paths[NET][0].type, gpu->gpu.parent->paths[NET][0].type);
  }

  ncclTopoFree(built);
}

// A partition's own GPU->NET entry is not evidence about the hardware: ncclTopoComputePaths()
// rewrites it through the local CPU whenever some earlier decision refused GDR. The physical
// device is still one switch from the NIC, so the GDR verdict must be read from the parent DEV
// node and stay unchanged. Diverting the entry by hand stands in for that rewrite.
TEST_F(TopoTest, CheckGdr_MloPartIgnoresDivertedPartitionPath) {
  struct ncclTopoSystem* built = buildRailSystem(0xd1, NCCL_TOPO_MLOPART_DEV_MAX, /*partitioned=*/true);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
  ASSERT_EQ(built->nodes[NET].count, 1);

  const int64_t netId = built->nodes[NET].nodes[0].id;
  struct ncclTopoNode* gpu = built->nodes[GPU].nodes + 3;
  ASSERT_NE(gpu->gpu.parent, nullptr);
  ASSERT_NE(gpu->gpu.mloPart, NCCL_TOPO_UNDEF);

  enum ncclTopoGdrMode mode = ncclTopoGdrModeDisable;
  ASSERT_EQ(ncclTopoCheckGdr(built, gpu->gpu.rank, netId, /*read=*/0, &mode), ncclSuccess);
  ASSERT_NE(mode, ncclTopoGdrModeDisable) << "precondition: GDR is on before the path is diverted";

  gpu->paths[NET][0].type = PATH_PHB;
  ASSERT_EQ(ncclTopoCheckGdr(built, gpu->gpu.rank, netId, /*read=*/0, &mode), ncclSuccess);
  EXPECT_NE(mode, ncclTopoGdrModeDisable);
  EXPECT_EQ(gpu->gpu.parent->paths[NET][0].type, PATH_PXB);

  ncclTopoFree(built);
}

// The parent-DEV lookup is scoped to partitions. An ordinary GPU keeps reading its own entry, so
// a diverted path still means no GDR and the non-partitioned behaviour is left alone.
TEST_F(TopoTest, CheckGdr_NonMloPartGpuStillUsesOwnPath) {
  struct ncclTopoSystem* built = buildRailSystem(0xd2, /*nGpus=*/1, /*partitioned=*/false);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
  ASSERT_EQ(built->nodes[GPU].count, 1);
  ASSERT_EQ(built->nodes[NET].count, 1);

  const int64_t netId = built->nodes[NET].nodes[0].id;
  struct ncclTopoNode* gpu = built->nodes[GPU].nodes;
  ASSERT_EQ(gpu->gpu.mloPart, NCCL_TOPO_UNDEF);

  enum ncclTopoGdrMode mode = ncclTopoGdrModeDisable;
  ASSERT_EQ(ncclTopoCheckGdr(built, gpu->gpu.rank, netId, /*read=*/0, &mode), ncclSuccess);
  ASSERT_NE(mode, ncclTopoGdrModeDisable) << "precondition: GDR is on before the path is diverted";

  gpu->paths[NET][0].type = PATH_PHB;
  ASSERT_EQ(ncclTopoCheckGdr(built, gpu->gpu.rank, netId, /*read=*/0, &mode), ncclSuccess);
  EXPECT_EQ(mode, ncclTopoGdrModeDisable);

  ncclTopoFree(built);
}

// DPX node of two rails: each GPU carries two partitions and has its own NIC, and the GPUs are XGMI
// peers. A partition reaches the other rail's NIC through a partition of that rail (PXN), whose
// buffers the NIC reads, so GDR is the relay's call. The PXN mark lives on the partition's own
// GPU->NET entry while its parent DEV keeps the raw PHB distance; reading only the DEV refused GDR,
// which diverted the relay through the CPU here and sent net.cc's shared p2p buffers to host memory
// in the relay's process ("PXN should not use host buffers for data").
TEST_F(TopoTest, CheckGdr_MloPartPxnRelayUsesRelayDistance) {
  // NCCL_PXN_DISABLE gates the PXN rewrite and NCCL_PARAM caches it for the whole process.
  RUN_ISOLATED_TEST_WITH_ENV(
      "CheckGdr_MloPartPxnRelayUsesRelayDistance",
      [this]() {
        const uint64_t host = 0xd3;
        const int kParts = 2;
        // Rails 0 and 2 keep the HIP dev indices 0-1 and 2-3 apart, as on the node that hit this.
        const int rails[2] = {0, 2};
        struct ncclXmlNode* cpu = addSystemCpu(host);
        struct ncclXmlNode* gpuPci[2];
        char gpuBus[2][32];
        for (int r = 0; r < 2; r++) {
          gpuPci[r] = addRail(cpu, rails[r], kParts, /*partitioned=*/true);
          railGpuBusId(rails[r], gpuBus[r], sizeof(gpuBus[r]));
        }
        // XGMI entries hang off each partition's <gpu>; a target function picks the peer partition.
        for (int r = 0; r < 2; r++) {
          for (int s = 0; s < gpuPci[r]->nSubs; s++) {
            struct ncclXmlNode* gpu = gpuPci[r]->subs[s];
            if (strcmp(gpu->name, "gpu") != 0) continue;
            for (int p = 0; p < kParts; p++) {
              char target[32];
              strcpy(target, gpuBus[1 - r]);
              target[strlen(target) - 1] = '0' + p;
              addGpuLink(gpu, target, /*count=*/8, PCI_ACCELERATOR_CLASS);
            }
          }
        }

        struct ncclTopoSystem* built = buildSystemWithPaths(host);
        ASSERT_NE(built, nullptr);
        ASSERT_EQ(built->nodes[GPU].count, 2 * kParts);
        ASSERT_EQ(built->nodes[NET].count, 2);

        for (int g = 0; g < built->nodes[GPU].count; g++) {
          struct ncclTopoNode* gpu = built->nodes[GPU].nodes + g;
          ASSERT_NE(gpu->gpu.mloPart, NCCL_TOPO_UNDEF);
          ASSERT_NE(gpu->gpu.parent, nullptr);
          for (int n = 0; n < built->nodes[NET].count; n++) {
            struct ncclTopoNode* net = built->nodes[NET].nodes + n;
            // addRail numbers a rail's NIC like its partition 0.
            const bool ownRail = gpu->gpu.dev / kParts == net->net.dev / kParts;
            SCOPED_TRACE(testing::Message() << "gpu dev " << gpu->gpu.dev << " net dev " << net->net.dev
                                            << (ownRail ? " (own rail)" : " (other rail)"));
            if (ownRail) {
              EXPECT_EQ(gpu->paths[NET][n].type, PATH_PXB);
            } else {
              EXPECT_EQ(gpu->paths[NET][n].type, PATH_PXN);
              EXPECT_EQ(gpu->gpu.parent->paths[NET][n].type, PATH_PHB);
            }
            enum ncclTopoGdrMode mode = ncclTopoGdrModeDisable;
            ASSERT_EQ(ncclTopoCheckGdr(built, gpu->gpu.rank, net->id, /*read=*/1, &mode), ncclSuccess);
            EXPECT_NE(mode, ncclTopoGdrModeDisable);
          }
        }

        ncclTopoFree(built);
      },
      {{"NCCL_PXN_DISABLE", "0"}});
}

// rcclRewriteSameDomainNetPaths() reclassifies a GPU/NIC pair sharing a PCI domain from PHB to PXB
// on gfx1250, where the domain is one root complex and the host-bridge hop the BFS walked is not
// the cost PHB stands for. It is keyed on the physical device because ncclTopoGdrDistance() reads
// the parent DEV entry for a partition: rewriting only the GPU nodes leaves the GDR verdict on the
// original PHB, and the no-GDR diversion in ncclTopoComputePaths() then puts the entry back to PHB.
TEST_F(TopoTest, SameDomainNetPaths_Gfx1250PromotesPhysicalDeviceAndPartitions) {
  const uint64_t host = 0xf0;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  addSameDomainGpuNic(cpu, /*domain=*/1, /*dev=*/0, /*baseRank=*/0, "gfx1250", /*nParts=*/2);
  addSameDomainGpuNic(cpu, /*domain=*/2, /*dev=*/1, /*baseRank=*/2, "gfx1250", /*nParts=*/2);

  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[GPU].count, 4);
  ASSERT_EQ(built->nodes[NET].count, 2);

  for (int g = 0; g < built->nodes[GPU].count; g++) {
    struct ncclTopoNode* gpu = built->nodes[GPU].nodes + g;
    const int domain = (int)NCCL_BUSID_DOMAIN(NCCL_TOPO_ID_LOCAL_ID(gpu->id));
    const int local = nodeIndexForDomain(built, NET, domain);
    SCOPED_TRACE(testing::Message() << "gpu " << g << " domain " << domain);
    ASSERT_GE(local, 0);
    ASSERT_NE(gpu->gpu.parent, nullptr);

    const int dev = (int)(gpu->gpu.parent - built->nodes[DEV].nodes);

    // The physical device carries the promotion and the partition agrees with it, so the GDR
    // decision and the graph search read the same distance.
    EXPECT_EQ(gpu->gpu.parent->paths[NET][local].type, PATH_PXB);
    EXPECT_EQ(gpu->paths[NET][local].type, PATH_PXB);

    // The NIC's own view has to match. ncclTopoGetLocal(system, NET, n, GPU, ...) and net.localGpu
    // read NET->GPU when a NIC picks the GPU nearest to it, so a one-directional rewrite would
    // promote the GPU's view while leaving the NIC still seeing a host-bridge hop.
    EXPECT_EQ(built->nodes[NET].nodes[local].paths[GPU][g].type, PATH_PXB);
    EXPECT_EQ(built->nodes[NET].nodes[local].paths[DEV][dev].type, PATH_PXB);

    // A NIC in another domain really is across the host bridge and has to stay PHB, otherwise the
    // search loses the locality this rewrite exists to expose.
    for (int n = 0; n < built->nodes[NET].count; n++) {
      if (n == local) continue;
      EXPECT_EQ(gpu->paths[NET][n].type, PATH_PHB);
      EXPECT_EQ(gpu->gpu.parent->paths[NET][n].type, PATH_PHB);
      EXPECT_EQ(built->nodes[NET].nodes[n].paths[GPU][g].type, PATH_PHB);
      EXPECT_EQ(built->nodes[NET].nodes[n].paths[DEV][dev].type, PATH_PHB);
    }

    // PXB is below the default netGdrLevel (PATH_P2C), so the promotion has to turn GDR on.
    enum ncclTopoGdrMode mode = ncclTopoGdrModeDisable;
    ASSERT_EQ(ncclTopoCheckGdr(built, gpu->gpu.rank, built->nodes[NET].nodes[local].id, /*read=*/0,
                               &mode),
              ncclSuccess);
    EXPECT_NE(mode, ncclTopoGdrModeDisable);
  }

  ncclTopoFree(built);
}

// The rewrite is gfx1250-only. Every other architecture keeps the distance the PCIe tree actually
// describes, so the same shape stays PHB and GDR stays off.
TEST_F(TopoTest, SameDomainNetPaths_OtherArchKeepsPhb) {
  const uint64_t host = 0xf1;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  addSameDomainGpuNic(cpu, /*domain=*/1, /*dev=*/0, /*baseRank=*/0, "gfx942", /*nParts=*/2);

  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[GPU].count, 2);
  ASSERT_EQ(built->nodes[NET].count, 1);

  for (int g = 0; g < built->nodes[GPU].count; g++) {
    struct ncclTopoNode* gpu = built->nodes[GPU].nodes + g;
    SCOPED_TRACE(testing::Message() << "gpu " << g);
    ASSERT_NE(gpu->gpu.parent, nullptr);
    // Pin the partition entry as well as the physical device's: ncclTopoGdrDistance() reads the
    // parent for a partition, so a rewrite leaking onto the GPU nodes would otherwise go unseen.
    // Both directions, since nothing else here would catch a leak onto the NIC's own entries.
    const int dev = (int)(gpu->gpu.parent - built->nodes[DEV].nodes);
    EXPECT_EQ(gpu->gpu.parent->paths[NET][0].type, PATH_PHB);
    EXPECT_EQ(gpu->paths[NET][0].type, PATH_PHB);
    EXPECT_EQ(built->nodes[NET].nodes[0].paths[GPU][g].type, PATH_PHB);
    EXPECT_EQ(built->nodes[NET].nodes[0].paths[DEV][dev].type, PATH_PHB);

    enum ncclTopoGdrMode mode = ncclTopoGdrModeDisable;
    ASSERT_EQ(ncclTopoCheckGdr(built, gpu->gpu.rank, built->nodes[NET].nodes[0].id, /*read=*/0,
                               &mode),
              ncclSuccess);
    EXPECT_EQ(mode, ncclTopoGdrModeDisable);
  }

  ncclTopoFree(built);
}

// An SPX gfx1250 device is one whole GPU rather than a set of CPX partitions, so its mloPart stays
// NCCL_TOPO_UNDEF and ncclTopoGdrDistance() reads the GPU's own NET entry instead of the parent
// DEV's. GDR therefore already worked for this shape before the rework; what the DEV-keyed rewrite
// adds is that the physical device agrees with its GPU, so the graph search and the GDR decision
// cannot read different distances for the same hardware.
//
// A second domain is required here specifically: for an SPX GPU, ncclTopoGdrDistance() reads the
// GPU's own entry rather than a parent's, so a rewrite that leaked past the domain match (e.g. the
// `gpu->gpu.parent != dev` guard in rcclRewriteSameDomainNetPaths() being dropped) would promote the
// far NIC's entry directly, and nothing downstream re-derives it from a parent to catch the leak.
// The single-domain form of this test cannot see that: there is no "wrong domain" NIC to check.
TEST_F(TopoTest, SameDomainNetPaths_Gfx1250UnpartitionedGpu) {
  const uint64_t host = 0xf2;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  addSameDomainGpuNic(cpu, /*domain=*/1, /*dev=*/0, /*baseRank=*/0, "gfx1250", /*nParts=*/0);
  addSameDomainGpuNic(cpu, /*domain=*/2, /*dev=*/1, /*baseRank=*/1, "gfx1250", /*nParts=*/0);

  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);
  // One DEV per GPU: ncclTopoAddGpuSub() creates the physical device whether or not the HIP
  // devices are partitions, so the DEV-keyed rewrite has the same nodes to walk either way.
  ASSERT_EQ(built->nodes[GPU].count, 2);
  ASSERT_EQ(built->nodes[DEV].count, 2);
  ASSERT_EQ(built->nodes[NET].count, 2);

  for (int g = 0; g < built->nodes[GPU].count; g++) {
    struct ncclTopoNode* gpu = built->nodes[GPU].nodes + g;
    const int domain = (int)NCCL_BUSID_DOMAIN(NCCL_TOPO_ID_LOCAL_ID(gpu->id));
    const int local = nodeIndexForDomain(built, NET, domain);
    SCOPED_TRACE(testing::Message() << "gpu " << g << " domain " << domain);
    ASSERT_GE(local, 0);
    ASSERT_EQ(gpu->gpu.mloPart, NCCL_TOPO_UNDEF);
    ASSERT_NE(gpu->gpu.parent, nullptr);

    const int dev = (int)(gpu->gpu.parent - built->nodes[DEV].nodes);

    EXPECT_EQ(gpu->paths[NET][local].type, PATH_PXB);
    EXPECT_EQ(gpu->gpu.parent->paths[NET][local].type, PATH_PXB);
    EXPECT_EQ(built->nodes[NET].nodes[local].paths[GPU][g].type, PATH_PXB);
    EXPECT_EQ(built->nodes[NET].nodes[local].paths[DEV][dev].type, PATH_PXB);

    enum ncclTopoGdrMode mode = ncclTopoGdrModeDisable;
    ASSERT_EQ(ncclTopoCheckGdr(built, gpu->gpu.rank, built->nodes[NET].nodes[local].id, /*read=*/0,
                               &mode),
              ncclSuccess);
    EXPECT_NE(mode, ncclTopoGdrModeDisable);

    // The NIC in the other domain is not this GPU's, and there is no parent-DEV re-check to save a
    // leaked promotion for an SPX GPU, so this pair has to stay untouched.
    for (int n = 0; n < built->nodes[NET].count; n++) {
      if (n == local) continue;
      EXPECT_EQ(gpu->paths[NET][n].type, PATH_PHB);
      EXPECT_EQ(gpu->gpu.parent->paths[NET][n].type, PATH_PHB);
      EXPECT_EQ(built->nodes[NET].nodes[n].paths[GPU][g].type, PATH_PHB);
      EXPECT_EQ(built->nodes[NET].nodes[n].paths[DEV][dev].type, PATH_PHB);

      enum ncclTopoGdrMode crossMode = ncclTopoGdrModeDefault;
      ASSERT_EQ(ncclTopoCheckGdr(built, gpu->gpu.rank, built->nodes[NET].nodes[n].id, /*read=*/0,
                                 &crossMode),
                ncclSuccess);
      EXPECT_EQ(crossMode, ncclTopoGdrModeDisable);
    }
  }

  ncclTopoFree(built);
}

// The rewrite promotes PATH_PHB and nothing else. A gfx1250 GPU and NIC hanging off one shared PCIe
// switch are already PATH_PIX, which is nearer than the PATH_PXB the promotion installs, so the
// fromType guards have to leave the pair alone. Without them the rewrite would demote a
// switch-local pair to PXB purely because the two share a PCI domain, losing the locality the
// graph search reads out of the path type. GDR is on either way, so only the type catches this.
TEST_F(TopoTest, SameDomainNetPaths_Gfx1250KeepsNearerPixPath) {
  const uint64_t host = 0xf3;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  addSharedBridgeGpuNic(cpu, /*domain=*/1, /*dev=*/0, /*baseRank=*/0, "gfx1250", /*nParts=*/2);

  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[GPU].count, 2);
  ASSERT_EQ(built->nodes[NET].count, 1);

  for (int g = 0; g < built->nodes[GPU].count; g++) {
    struct ncclTopoNode* gpu = built->nodes[GPU].nodes + g;
    SCOPED_TRACE(testing::Message() << "gpu " << g);
    ASSERT_NE(gpu->gpu.parent, nullptr);
    const int dev = (int)(gpu->gpu.parent - built->nodes[DEV].nodes);

    EXPECT_EQ(gpu->paths[NET][0].type, PATH_PIX);
    EXPECT_EQ(gpu->gpu.parent->paths[NET][0].type, PATH_PIX);
    EXPECT_EQ(built->nodes[NET].nodes[0].paths[GPU][g].type, PATH_PIX);
    EXPECT_EQ(built->nodes[NET].nodes[0].paths[DEV][dev].type, PATH_PIX);

    enum ncclTopoGdrMode mode = ncclTopoGdrModeDisable;
    ASSERT_EQ(ncclTopoCheckGdr(built, gpu->gpu.rank, built->nodes[NET].nodes[0].id, /*read=*/0,
                               &mode),
              ncclSuccess);
    EXPECT_NE(mode, ncclTopoGdrModeDisable);
  }

  ncclTopoFree(built);
}

// The ring search caps the GPU-to-NIC path type it accepts with this helper (ROCM-30906), so on a
// rail-optimised node the answer has to be the switch-local NIC and not the NIC of another rail.
TEST_F(TopoTest, GpuMaxLocalNetPath_RailSystemStopsAtTheLocalNic) {
  const uint64_t host = 0xe0;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  addRail(cpu, /*rail=*/0);
  addRail(cpu, /*rail=*/1);

  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[GPU].count, 2);
  ASSERT_EQ(built->nodes[NET].count, 2);

  // Keyed on the dev index the two nodes of a rail share, so the case stays about rail identity
  // whatever order the GPUs and the NICs were appended in.
  for (int g = 0; g < built->nodes[GPU].count; g++) {
    struct ncclTopoLinkList* paths = built->nodes[GPU].nodes[g].paths[NET];
    for (int n = 0; n < built->nodes[NET].count; n++) {
      SCOPED_TRACE(testing::Message() << "gpu " << g << " net " << n);
      const bool ownRail = built->nodes[NET].nodes[n].net.dev == built->nodes[GPU].nodes[g].gpu.dev;
      EXPECT_EQ(paths[n].type, ownRail ? PATH_PXB : PATH_PHB);
    }
  }

  int maxPath = PATH_DIS;
  ASSERT_EQ(ncclTopoGetGpuMaxLocalNetPath(built, &maxPath), ncclSuccess);
  EXPECT_EQ(maxPath, PATH_PXB);

  ncclTopoFree(built);
}

// The cap holds for the whole node, so the GPU with the worst of the local NICs sets it: here one
// GPU shares a switch with a NIC and the other reaches both NICs across the CPU only.
TEST_F(TopoTest, GpuMaxLocalNetPath_GpuOffTheRailsWidensTheBound) {
  const uint64_t host = 0xe1;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  addRail(cpu, /*rail=*/0);
  addGpuPci(cpu, "0000:1c:00.0", "gfx942", /*rank=*/1, /*dev=*/1);

  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[GPU].count, 2);
  ASSERT_EQ(built->nodes[NET].count, 1);

  int maxPath = PATH_DIS;
  ASSERT_EQ(ncclTopoGetGpuMaxLocalNetPath(built, &maxPath), ncclSuccess);
  EXPECT_EQ(maxPath, PATH_PHB);

  ncclTopoFree(built);
}

// A relay entry has to raise the answer even where every GPU has a nearer NIC of its own, or a
// search bounded by it would never reach the step at which relays are accepted. The relay is
// written by hand, the way CheckGdr_MloPartIgnoresDivertedPartitionPath stands in for a diverted
// path, because PXN is off by default in this tree and NCCL_PARAM caches that per process.
TEST_F(TopoTest, GpuMaxLocalNetPath_RelayRaisesTheBoundToPxn) {
  const uint64_t host = 0xe2;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  addRail(cpu, /*rail=*/0);
  addRail(cpu, /*rail=*/1);

  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[GPU].count, 2);
  ASSERT_EQ(built->nodes[NET].count, 2);

  for (int g = 0; g < built->nodes[GPU].count; g++) {
    struct ncclTopoLinkList* paths = built->nodes[GPU].nodes[g].paths[NET];
    SCOPED_TRACE(testing::Message() << "gpu " << g);
    for (int n = 0; n < built->nodes[NET].count; n++)
      if (paths[n].type == PATH_PHB) paths[n].type = PATH_PXN;
    EXPECT_EQ(std::min(paths[0].type, paths[1].type), PATH_PXB);
    EXPECT_EQ(std::max(paths[0].type, paths[1].type), PATH_PXN);
  }

  int maxPath = PATH_DIS;
  ASSERT_EQ(ncclTopoGetGpuMaxLocalNetPath(built, &maxPath), ncclSuccess);
  EXPECT_EQ(maxPath, PATH_PXN);

  ncclTopoFree(built);
}

// With no NIC in the system a GPU never gets a paths[NET] array at all, since those are allocated
// as the search from each NIC reaches a node. The answer then has to be PATH_LOC, where PATH_DIS
// would leave the ring search with no bound whatsoever.
TEST_F(TopoTest, GpuMaxLocalNetPath_NodeWithoutNicsBoundsNothing) {
  const uint64_t host = 0xe3;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  addGpuPci(cpu, "0000:0c:00.0", "gfx942", /*rank=*/0, /*dev=*/0);

  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[GPU].count, 1);
  ASSERT_EQ(built->nodes[NET].count, 0);

  int maxPath = PATH_DIS;
  ASSERT_EQ(ncclTopoGetGpuMaxLocalNetPath(built, &maxPath), ncclSuccess);
  EXPECT_EQ(maxPath, PATH_LOC);

  ncclTopoFree(built);
}

// The ring graph of a two-rail node has to come out on the NIC of each GPU (ROCM-30906). The
// search widens the GPU-to-NIC path type before it tries the two-NIC form of a ring, so without a
// cap it settles on PATH_PHB, where both legs fit on one NIC and the second GPU loses GDR.
TEST_F(TopoTest, RingSearch_TwoRailNode_StaysOnTheLocalNicPathType) {
  // NCCL_CROSS_NIC decides whether the cap applies at all and NCCL_PARAM caches it for the whole
  // process, so the body runs in a child with the default value pinned.
  RUN_ISOLATED_TEST_WITH_ENV(
      "RingSearch_TwoRailNode_StaysOnTheLocalNicPathType",
      [this]() {
        const uint64_t host = 0xe4;
        struct ncclXmlNode* cpu = addSystemCpu(host);
        struct ncclXmlNode* gpu0 = addRail(cpu, /*rail=*/0);
        struct ncclXmlNode* gpu1 = addRail(cpu, /*rail=*/1);

        // A ring needs a way from GPU to GPU the cap admits as well, which XGMI is and PCIe is not.
        char gpu0Bus[32], gpu1Bus[32];
        railGpuBusId(0, gpu0Bus, sizeof(gpu0Bus));
        railGpuBusId(1, gpu1Bus, sizeof(gpu1Bus));
        addGpuLink(gpu0, gpu1Bus, /*count=*/8);
        addGpuLink(gpu1, gpu0Bus, /*count=*/8);

        struct ncclTopoSystem* built = buildSystemWithPaths(host);
        ASSERT_NE(built, nullptr);
        ASSERT_EQ(built->nodes[GPU].count, 2);
        ASSERT_EQ(built->nodes[NET].count, 2);

        // Two nodes of two GPUs, which is what makes the search look for net legs at all.
        built->nRanks = 2 * built->nodes[GPU].count;
        built->inter = 1;

        struct ncclTopoGraph ring;
        memset(&ring, 0, sizeof(ring));
        ring.id = 0;
        ring.pattern = NCCL_TOPO_PATTERN_RING;
        ring.minChannels = 1;
        ring.maxChannels = MAXCHANNELS / 2;

        ASSERT_EQ(ncclTopoSearchInit(built), ncclSuccess);
        ASSERT_EQ(ncclTopoCompute(built, &ring), ncclSuccess);
        // Both legs of the ring on the NIC of their own GPU: the only form the cap leaves, and one
        // no preset order can produce, unlike typeInter which starts at PATH_PXB.
        EXPECT_EQ(ring.crossNic, 2);
        EXPECT_EQ(ring.typeInter, PATH_PXB);

        ncclTopoFree(built);
      },
      {{"NCCL_CROSS_NIC", "2"}});
}

TEST_F(TopoTest, CheckP2p_LevelXgmiRejectsPhbPeer) {
  RUN_ISOLATED_TEST_WITH_ENV(
      "CheckP2p_LevelXgmiRejectsPhbPeer",
      [this]() {
        ::unsetenv("NCCL_P2P_DISABLE");
        const uint64_t host = 0xe6;
        struct ncclXmlNode* cpu = addSystemCpu(host);
        addGpuPci(cpu, "0000:0c:00.0", "gfx942", /*rank=*/0, /*dev=*/0);
        addGpuPci(cpu, "0000:1c:00.0", "gfx942", /*rank=*/1, /*dev=*/1);

        struct ncclTopoSystem* built = buildSystemWithPaths(host);
        ASSERT_NE(built, nullptr);
        ASSERT_EQ(built->nodes[GPU].count, 2);
        ASSERT_EQ(built->nodes[GPU].nodes[0].paths[GPU][1].type, PATH_PHB);

        int p2p = -1;
        ASSERT_EQ(ncclTopoCheckP2p(nullptr, built, 0, 1, &p2p, nullptr,
                                   nullptr, nullptr, nullptr),
                  ncclSuccess);
        EXPECT_EQ(p2p, 0);

        ncclTopoFree(built);
      },
      {{"NCCL_P2P_LEVEL", "XGMI"}});
}

TEST_F(TopoTest, ComputePaths_CpxPeersUseXgmiPath) {
  RUN_ISOLATED_TEST(
      "ComputePaths_CpxPeersUseXgmiPath",
      [this]() {
        ::unsetenv("NCCL_P2P_DISABLE");
        ::unsetenv("NCCL_P2P_LEVEL");
        ::unsetenv("NCCL_TOPO_SPLIT_MLOPART");
        const uint64_t host = 0xe5;
        struct ncclTopoSystem* built =
            buildRailSystem(host, /*nGpus=*/2, /*partitioned=*/true);
        ASSERT_NE(built, nullptr);
        ASSERT_EQ(built->nodes[GPU].count, 2);
        ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);

        // Split CPX partitions get their own DEV nodes, linked over XGMI.
        EXPECT_EQ(built->nodes[GPU].nodes[0].paths[GPU][1].type, PATH_NVL);
        EXPECT_GT(built->nodes[GPU].nodes[0].paths[GPU][1].count, 0);
        EXPECT_EQ(built->nodes[GPU].nodes[1].paths[GPU][0].type, PATH_NVL);
        EXPECT_GT(built->nodes[GPU].nodes[1].paths[GPU][0].count, 0);

        ncclTopoFree(built);
      });
}

TEST_F(TopoTest, ComputePaths_UnsplitCpxPeersUseLocalPath) {
  RUN_ISOLATED_TEST_WITH_ENV(
      "ComputePaths_UnsplitCpxPeersUseLocalPath",
      [this]() {
        ::unsetenv("NCCL_P2P_DISABLE");
        ::unsetenv("NCCL_P2P_LEVEL");
        const uint64_t host = 0xe8;
        struct ncclTopoSystem* built =
            buildRailSystem(host, /*nGpus=*/2, /*partitioned=*/true);
        ASSERT_NE(built, nullptr);
        ASSERT_EQ(built->nodes[GPU].count, 2);
        ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);

        // Unsplit partitions share one DEV node, so distinct ranks are
        // PATH_LOC apart, the same value as the NCCL_P2P_DISABLE level.
        ASSERT_EQ(built->nodes[GPU].nodes[0].gpu.parent,
                  built->nodes[GPU].nodes[1].gpu.parent);
        EXPECT_EQ(built->nodes[GPU].nodes[0].paths[GPU][1].type, PATH_LOC);
        EXPECT_GT(built->nodes[GPU].nodes[0].paths[GPU][1].count, 0);
        EXPECT_EQ(built->nodes[GPU].nodes[1].paths[GPU][0].type, PATH_LOC);
        EXPECT_GT(built->nodes[GPU].nodes[1].paths[GPU][0].count, 0);

        ncclTopoFree(built);
      },
      {{"NCCL_TOPO_SPLIT_MLOPART", "0"}});
}

TEST_F(TopoTest, ComputePaths_P2pDisableDivertsUnsplitCpxPeers) {
  RUN_ISOLATED_TEST_WITH_ENV(
      "ComputePaths_P2pDisableDivertsUnsplitCpxPeers",
      [this]() {
        const uint64_t host = 0xe8;
        struct ncclTopoSystem* built =
            buildRailSystem(host, /*nGpus=*/2, /*partitioned=*/true);
        ASSERT_NE(built, nullptr);
        ASSERT_EQ(built->nodes[GPU].count, 2);
        ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
        ASSERT_EQ(built->nodes[GPU].nodes[0].gpu.parent,
                  built->nodes[GPU].nodes[1].gpu.parent);

        for (int g = 0; g < built->nodes[GPU].count; g++) {
          EXPECT_EQ(built->nodes[GPU].nodes[g].paths[GPU][g].type, PATH_LOC);
          EXPECT_EQ(built->nodes[GPU].nodes[g].paths[GPU][g].count, 0);
        }
        EXPECT_GT(built->nodes[GPU].nodes[0].paths[GPU][1].type, PATH_LOC);
        EXPECT_GT(built->nodes[GPU].nodes[1].paths[GPU][0].type, PATH_LOC);
        int peerP2p = -1;
        ASSERT_EQ(ncclTopoCheckP2p(nullptr, built, 0, 1, &peerP2p, nullptr,
                                   nullptr, nullptr, nullptr),
                  ncclSuccess);
        EXPECT_EQ(peerP2p, 0);

        ncclTopoFree(built);
      },
      {{"NCCL_TOPO_SPLIT_MLOPART", "0"}, {"NCCL_P2P_DISABLE", "1"}});
}

TEST_F(TopoTest, ComputePaths_P2pDisableDivertsCpxPeersButPreservesSelfPath) {
  // NCCL_P2P_DISABLE is cached process-wide. Isolate the test so it is the
  // first P2P policy lookup and cannot affect other topology tests.
  RUN_ISOLATED_TEST_WITH_ENV(
      "ComputePaths_P2pDisableDivertsCpxPeersButPreservesSelfPath",
      [this]() {
        const uint64_t host = 0xe5;
        struct ncclTopoSystem* built =
            buildRailSystem(host, /*nGpus=*/2, /*partitioned=*/true);
        ASSERT_NE(built, nullptr);
        ASSERT_EQ(built->nodes[GPU].count, 2);
        ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);

        // Disabling P2P must not replace a GPU's zero-hop self path with a
        // route through the CPU.
        for (int g = 0; g < built->nodes[GPU].count; g++) {
          EXPECT_EQ(built->nodes[GPU].nodes[g].paths[GPU][g].type, PATH_LOC);
          EXPECT_EQ(built->nodes[GPU].nodes[g].paths[GPU][g].count, 0);
        }
        int selfP2p = -1;
        ASSERT_EQ(ncclTopoCheckP2p(nullptr, built, 0, 0, &selfP2p, nullptr,
                                   nullptr, nullptr, nullptr),
                  ncclSuccess);
        EXPECT_EQ(selfP2p, 1);

        // NCCL_P2P_DISABLE must divert the local CPX peer path through the CPU.
        EXPECT_GT(built->nodes[GPU].nodes[0].paths[GPU][1].type, PATH_LOC);
        EXPECT_GT(built->nodes[GPU].nodes[0].paths[GPU][1].count, 0);
        EXPECT_GT(built->nodes[GPU].nodes[1].paths[GPU][0].type, PATH_LOC);
        EXPECT_GT(built->nodes[GPU].nodes[1].paths[GPU][0].count, 0);
        int peerP2p = -1;
        ASSERT_EQ(ncclTopoCheckP2p(nullptr, built, 0, 1, &peerP2p, nullptr,
                                   nullptr, nullptr, nullptr),
                  ncclSuccess);
        EXPECT_EQ(peerP2p, 0);

        ncclTopoFree(built);
      },
      {{"NCCL_P2P_DISABLE", "1"}});
}

// Path link lists are sized to the hops they hold, not to NCCL_TOPO_MAX_HOPS (AICOMRCCL-2016).
TEST_F(TopoTest, ComputePaths_SizesLinkListsToHopCount) {
  const uint64_t host = 0x2016;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  addRail(cpu, /*rail=*/0);
  addRail(cpu, /*rail=*/1);
  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);

  int nonEmpty = 0;
  forEachPath(built, [&](struct ncclTopoLinkList* path, struct ncclTopoNode* source,
                         struct ncclTopoNode* target) {
    EXPECT_LE(path->count, path->capacity);
    // This topology has no cycles, so a list is reserved once when the search reaches its node and
    // grows at most once more, when a diversion rewrites it.
    EXPECT_LE(path->capacity, 2 * path->count + 2);
    if (path->count == 0) return;
    nonEmpty++;
    expectPathReaches(path, source, target);
  });
  EXPECT_GT(nonEmpty, 0);

  ncclTopoFree(built);
}

// Without GDR the GPU-to-NIC path is rebuilt through the CPU, which is longer than the entries the
// direct path reserved, so its link list has to grow (AICOMRCCL-2016).
TEST_F(TopoTest, ComputePaths_GrowsDivertedPathBeyondInitialReserve) {
  const uint64_t host = 0x2017;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  struct ncclXmlNode* pciSwitch = addPciBridge(addPciBridge(cpu, "0000:0a:00.0"), "0000:0b:00.0");
  addGpuPci(addPciBridge(pciSwitch, "0000:0b:01.0"), "0000:0c:00.0", "gfx942", /*rank=*/0, /*dev=*/0);
  struct ncclXmlNode* nicPci = addNic(addPciBridge(pciSwitch, "0000:0b:02.0"), "0000:0d:00.0", /*dev=*/0);

  // With GDR the path stays direct, so its list keeps the size the search reserved.
  struct ncclTopoSystem* direct = buildSystemWithPaths(host);
  ASSERT_NE(direct, nullptr);
  ASSERT_EQ(direct->nodes[GPU].count, 1);
  ASSERT_EQ(direct->nodes[NET].count, 1);
  ASSERT_LT(direct->nodes[GPU].nodes->paths[NET][0].type, PATH_PHB)
      << "precondition: with GDR the path stays below the CPU";
  const int reserved = direct->nodes[GPU].nodes->paths[NET][0].capacity;
  ncclTopoFree(direct);

  ASSERT_EQ(xmlSetAttrInt(nicPci->subs[0]->subs[0], "gdr", 0), ncclSuccess);
  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[GPU].count, 1);
  ASSERT_EQ(built->nodes[NET].count, 1);

  struct ncclTopoNode* gpu = built->nodes[GPU].nodes;
  struct ncclTopoNode* net = built->nodes[NET].nodes;
  ASSERT_NE(gpu->gpu.parent, nullptr);
  int localCpu = -1;
  ASSERT_EQ(ncclGetLocalCpu(built, 0, &localCpu), ncclSuccess);
  ASSERT_GE(localCpu, 0);

  struct ncclTopoLinkList* path = gpu->paths[NET];
  ASSERT_EQ(path->type, PATH_PHB) << "precondition: without GDR the path goes through the CPU";
  EXPECT_EQ(path->count, gpu->paths[CPU][localCpu].count +
                             built->nodes[CPU].nodes[localCpu].paths[NET][0].count);
  EXPECT_GT(path->count, reserved) << "the diverted path must not fit in the list the search reserved";
  EXPECT_LE(path->count, path->capacity);
  expectPathReaches(path, gpu, net);

  ncclTopoFree(built);
}

// Removing a node shifts the node array under every computed path, so it is refused until the
// paths are dropped, and the topology must still recompute afterwards (AICOMRCCL-2016).
TEST_F(TopoTest, RemoveNode_RefusedWhilePathsComputed) {
  const uint64_t host = 0x2018;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  addRail(cpu, /*rail=*/0);
  addRail(cpu, /*rail=*/1);
  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[NET].count, 2);

  // Removing NET 0 shifts NET 1 down, so every link to it has to follow.
  struct ncclTopoNode* survivor = built->nodes[NET].nodes + 1;
  const int64_t survivorId = survivor->id;
  std::vector<struct ncclTopoNode*> survivorPeers;
  for (int t = 0; t < NCCL_TOPO_NODE_TYPES; t++) {
    if (t == NET) continue;
    for (int n = 0; n < built->nodes[t].count; n++) {
      struct ncclTopoNode* node = built->nodes[t].nodes + n;
      for (int l = 0; l < node->nlinks; l++) {
        if (node->links[l].remNode == survivor) survivorPeers.push_back(node);
      }
    }
  }
  ASSERT_FALSE(survivorPeers.empty());

  auto linkTargets = [&]() {
    std::vector<std::vector<struct ncclTopoNode*>> targets;
    for (int t = 0; t < NCCL_TOPO_NODE_TYPES; t++) {
      for (int n = 0; n < built->nodes[t].count; n++) {
        struct ncclTopoNode* node = built->nodes[t].nodes + n;
        targets.emplace_back();
        for (int l = 0; l < node->nlinks; l++) targets.back().push_back(node->links[l].remNode);
      }
    }
    return targets;
  };
  const auto linksBefore = linkTargets();
  ASSERT_EQ(ncclTopoRemoveNode(built, NET, 0), ncclInternalError);
  EXPECT_EQ(built->nodes[NET].count, 2);
  EXPECT_EQ(linkTargets(), linksBefore) << "a refused removal must not touch any link";

  ncclTopoRemovePaths(built);
  for (int t1 = 0; t1 < NCCL_TOPO_NODE_TYPES; t1++) {
    for (int n = 0; n < built->nodes[t1].count; n++) {
      for (int t2 = 0; t2 < NCCL_TOPO_NODE_TYPES; t2++) {
        EXPECT_EQ(built->nodes[t1].nodes[n].paths[t2], nullptr);
      }
    }
  }
  ASSERT_EQ(ncclTopoRemoveNode(built, NET, 0), ncclSuccess);
  ASSERT_EQ(built->nodes[NET].count, 1);
  EXPECT_EQ(built->nodes[NET].nodes[0].id, survivorId);
  for (struct ncclTopoNode* peer : survivorPeers) {
    bool linked = false;
    for (int l = 0; l < peer->nlinks; l++) linked |= (peer->links[l].remNode == built->nodes[NET].nodes);
    EXPECT_TRUE(linked) << "node " << peer->type << "/" << peer->id << " lost its link to the shifted NET";
  }
  for (int t = 0; t < NCCL_TOPO_NODE_TYPES; t++) {
    for (int n = 0; n < built->nodes[t].count; n++) {
      struct ncclTopoNode* node = built->nodes[t].nodes + n;
      for (int l = 0; l < node->nlinks; l++) {
        const struct ncclTopoNode* remNode = node->links[l].remNode;
        const struct ncclTopoNodeSet* remSet = built->nodes + remNode->type;
        EXPECT_LT(remNode - remSet->nodes, remSet->count)
            << "node " << t << "/" << n << " still links past the live nodes of type " << remNode->type;
      }
    }
  }
  EXPECT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);

  ncclTopoFree(built);
}

// Communicator init computes paths more than once, freeing and rebuilding every link list each
// time; the result must not depend on the round (AICOMRCCL-2016).
TEST_F(TopoTest, ComputePaths_RecomputeKeepsPaths) {
  const uint64_t host = 0x2019;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  addRail(cpu, /*rail=*/0);
  addRail(cpu, /*rail=*/1);
  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);

  struct PathEntry {
    int count;
    int capacity;
    int type;
    float bw;
    std::vector<struct ncclTopoLink*> hops;
  };
  auto snapshot = [&]() {
    std::vector<PathEntry> entries;
    forEachPath(built, [&](struct ncclTopoLinkList* path, struct ncclTopoNode*, struct ncclTopoNode*) {
      entries.push_back({path->count, path->capacity, path->type, path->bw,
                         std::vector<struct ncclTopoLink*>(path->list, path->list + path->count)});
    });
    return entries;
  };

  const std::vector<PathEntry> first = snapshot();
  ASSERT_FALSE(first.empty());
  for (int round = 1; round <= 2; round++) {
    SCOPED_TRACE(testing::Message() << "recompute round " << round);
    ASSERT_EQ(ncclTopoComputePaths(built, nullptr), ncclSuccess);
    const std::vector<PathEntry> again = snapshot();
    ASSERT_EQ(again.size(), first.size());
    for (size_t i = 0; i < first.size(); i++) {
      EXPECT_EQ(again[i].count, first[i].count) << "entry " << i;
      EXPECT_EQ(again[i].capacity, first[i].capacity) << "entry " << i;
      EXPECT_EQ(again[i].type, first[i].type) << "entry " << i;
      EXPECT_FLOAT_EQ(again[i].bw, first[i].bw) << "entry " << i;
      EXPECT_EQ(again[i].hops, first[i].hops) << "entry " << i;
    }
  }

  ncclTopoFree(built);
}

// UALoE fabric peers across MNNVL hosts share one NVS, so every cross-host GPU pair is PATH_NVL.
TEST_F(TopoTest, UaloeFabric_MultiHostCliqueSharesOneSwitch) {
  const uint64_t hostA = 0x1250a, hostB = 0x1250b;
  struct ncclTopoSystem* built = buildTwoFabricHosts(hostA, hostB, /*fabricSupported=*/1);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nHosts, 2);
  ASSERT_EQ(built->nodes[GPU].count, 2 * kFabricGpusPerHost);
  ASSERT_EQ(built->nodes[DEV].count, 2 * kFabricGpusPerHost);
  ASSERT_EQ(built->nodes[NVS].count, 1) << "every fused host must hang off the same switch";
  struct ncclTopoNode* nvs = built->nodes[NVS].nodes;

  // Each fabric peer entry adds one link width, which is what a hand-written topo file states as
  // count="3" on the GPU's NVS link.
  const float fabricBw = (kFabricGpusPerHost - 1) * ncclTopoXGMISpeed("gfx1250");
  for (int d = 0; d < built->nodes[DEV].count; d++) {
    struct ncclTopoNode* dev = built->nodes[DEV].nodes + d;
    struct ncclTopoLink* up = findLink(dev, nvs);
    struct ncclTopoLink* down = findLink(nvs, dev);
    ASSERT_NE(up, nullptr) << "DEV " << d;
    ASSERT_NE(down, nullptr) << "DEV " << d;
    EXPECT_FLOAT_EQ(up->bw, fabricBw) << "DEV " << d;
    EXPECT_FLOAT_EQ(down->bw, fabricBw) << "DEV " << d;
    for (int l = 0; l < dev->nlinks; l++) {
      EXPECT_NE(dev->links[l].remNode->type, DEV) << "DEV " << d << " kept a direct peer link";
    }
  }

  for (int g = 0; g < built->nodes[GPU].count; g++) {
    struct ncclTopoNode* gpu = built->nodes[GPU].nodes + g;
    for (int p = 0; p < built->nodes[GPU].count; p++) {
      if (p == g) continue;
      struct ncclTopoLinkList* path = gpu->paths[GPU] + p;
      SCOPED_TRACE(testing::Message() << "GPU " << g << " -> GPU " << p);
      EXPECT_EQ(path->type, PATH_NVL);
      bool viaNvs = false;
      for (int h = 0; h < path->count; h++) viaNvs |= path->list[h]->remNode == nvs;
      EXPECT_TRUE(viaNvs);
    }
  }

  ncclTopoFree(built);
}

// The same clique with a ring to search, as on a two-clique (cross-rack) job: the ring has to run
// over the fabric across both hosts instead of falling back to simple order.
TEST_F(TopoTest, UaloeFabric_MultiHostRingDoesNotFallBackToSimpleOrder) {
  const uint64_t hostA = 0x1250c, hostB = 0x1250d;
  struct ncclTopoSystem* built = buildTwoFabricHosts(hostA, hostB, /*fabricSupported=*/1);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[NET].count, 2 * kFabricGpusPerHost);

  // Two cliques of this size, which is what makes the search look for net legs at all.
  built->nRanks = 2 * built->nodes[GPU].count;
  built->inter = 1;

  struct ncclTopoGraph ring;
  memset(&ring, 0, sizeof(ring));
  ring.id = 0;
  ring.pattern = NCCL_TOPO_PATTERN_RING;
  ring.minChannels = 1;
  ring.maxChannels = MAXCHANNELS / 2;

  ASSERT_EQ(ncclTopoSearchInit(built), ncclSuccess);
  ASSERT_EQ(ncclTopoCompute(built, &ring), ncclSuccess);
  // The fallback is the only way to a bwIntra of 0.1 with typeIntra PATH_SYS.
  EXPECT_GT(ring.bwIntra, 0.1f);
  EXPECT_EQ(ring.typeIntra, PATH_NVL);
  EXPECT_GE(ring.nChannels, 1);

  ncclTopoFree(built);
}

// Without fabric_supported the entries are host-local XGMI: direct peer links, no switch.
TEST_F(TopoTest, UaloeFabric_XgmiEntriesKeepDirectPeerLinks) {
  const uint64_t hostA = 0x12510, hostB = 0x12511;
  struct ncclTopoSystem* built = buildTwoFabricHosts(hostA, hostB, /*fabricSupported=*/0);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nHosts, 2);
  EXPECT_EQ(built->nodes[NVS].count, 0);

  const float linkBw = ncclTopoXGMISpeed("gfx1250");
  for (int d = 0; d < built->nodes[DEV].count; d++) {
    struct ncclTopoNode* dev = built->nodes[DEV].nodes + d;
    for (int p = 0; p < built->nodes[DEV].count; p++) {
      if (p == d) continue;
      struct ncclTopoNode* peer = built->nodes[DEV].nodes + p;
      struct ncclTopoLink* link = findLink(dev, peer);
      if (NCCL_TOPO_ID_SYSTEM_ID(dev->id) == NCCL_TOPO_ID_SYSTEM_ID(peer->id)) {
        ASSERT_NE(link, nullptr) << "DEV " << d << " -> DEV " << p;
        EXPECT_FLOAT_EQ(link->bw, linkBw) << "DEV " << d << " -> DEV " << p;
      } else {
        EXPECT_EQ(link, nullptr) << "DEV " << d << " -> DEV " << p << " links across hosts";
      }
    }
  }

  ncclTopoFree(built);
}

// A comm inside one clique gets no switch even on fabric hosts: each host keeps its direct peer
// links and nothing links across hosts.
TEST_F(TopoTest, UaloeFabric_IntraCliqueCommKeepsDirectPeerLinks) {
  const uint64_t hostA = 0x1251b, hostB = 0x1251c;
  struct ncclTopoSystem* built =
      buildTwoFabricHosts(hostA, hostB, /*fabricSupported=*/1, /*crossClique=*/0);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nHosts, 2);
  EXPECT_EQ(built->nodes[NVS].count, 0);

  const float linkBw = ncclTopoXGMISpeed("gfx1250");
  for (int d = 0; d < built->nodes[DEV].count; d++) {
    struct ncclTopoNode* dev = built->nodes[DEV].nodes + d;
    for (int p = 0; p < built->nodes[DEV].count; p++) {
      if (p == d) continue;
      struct ncclTopoNode* peer = built->nodes[DEV].nodes + p;
      struct ncclTopoLink* link = findLink(dev, peer);
      if (NCCL_TOPO_ID_SYSTEM_ID(dev->id) == NCCL_TOPO_ID_SYSTEM_ID(peer->id)) {
        ASSERT_NE(link, nullptr) << "DEV " << d << " -> DEV " << p;
        EXPECT_FLOAT_EQ(link->bw, linkBw) << "DEV " << d << " -> DEV " << p;
      } else {
        EXPECT_EQ(link, nullptr) << "DEV " << d << " -> DEV " << p << " links across hosts";
      }
    }
  }

  ncclTopoFree(built);
}

// A single host keeps direct peer links even when amd-smi reports UALoE: there is no other host to
// reach, and a switch node would raise the search's starting bw to the sum of the fabric links.
TEST_F(TopoTest, UaloeFabric_SingleHostKeepsDirectPeerLinks) {
  const uint64_t host = 0x12512;
  setCrossClique(1);
  addFabricHost(host, /*baseRank=*/0, /*fabricSupported=*/1);
  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nHosts, 1);
  EXPECT_EQ(built->nodes[NVS].count, 0);

  const float linkBw = ncclTopoXGMISpeed("gfx1250");
  for (int d = 0; d < built->nodes[DEV].count; d++) {
    for (int p = 0; p < built->nodes[DEV].count; p++) {
      if (p == d) continue;
      struct ncclTopoLink* link = findLink(built->nodes[DEV].nodes + d, built->nodes[DEV].nodes + p);
      ASSERT_NE(link, nullptr) << "DEV " << d << " -> DEV " << p;
      EXPECT_FLOAT_EQ(link->bw, linkBw) << "DEV " << d << " -> DEV " << p;
    }
  }

  ncclTopoFree(built);
}

// The tree runs over the same fabric as the ring, so a cross-clique tree search must not fall
// back to simple order either.
TEST_F(TopoTest, UaloeFabric_MultiHostTreeDoesNotFallBackToSimpleOrder) {
  const uint64_t hostA = 0x12513, hostB = 0x12514;
  struct ncclTopoSystem* built = buildTwoFabricHosts(hostA, hostB, /*fabricSupported=*/1);
  ASSERT_NE(built, nullptr);

  built->nRanks = 2 * built->nodes[GPU].count;
  built->inter = 1;

  struct ncclTopoGraph tree;
  memset(&tree, 0, sizeof(tree));
  tree.id = 1;
  tree.pattern = NCCL_TOPO_PATTERN_BALANCED_TREE;
  tree.minChannels = 1;
  tree.maxChannels = MAXCHANNELS / 2;

  ASSERT_EQ(ncclTopoSearchInit(built), ncclSuccess);
  ASSERT_EQ(ncclTopoCompute(built, &tree), ncclSuccess);
  EXPECT_GT(tree.bwIntra, 0.1f);
  EXPECT_EQ(tree.typeIntra, PATH_NVL);
  EXPECT_GE(tree.nChannels, 1);

  ncclTopoFree(built);
}

// More hosts bring more GPUs to the one switch, not more bw: each GPU's link to it still sums only
// the fabric entries of its own host, and ring and tree both find the fabric.
TEST_F(TopoTest, UaloeFabric_ThreeHostCliqueSharesOneSwitch) {
  const uint64_t hosts[] = {0x12515, 0x12516, 0x12517};
  const int nHosts = sizeof(hosts) / sizeof(hosts[0]);
  setCrossClique(1);
  for (int h = 0; h < nHosts; h++) {
    addFabricHost(hosts[h], /*baseRank=*/h * kFabricGpusPerHost, /*fabricSupported=*/1);
  }
  struct ncclTopoSystem* built = buildSystemWithPaths(hosts[0]);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nHosts, nHosts);
  ASSERT_EQ(built->nodes[GPU].count, nHosts * kFabricGpusPerHost);
  ASSERT_EQ(built->nodes[NVS].count, 1);
  struct ncclTopoNode* nvs = built->nodes[NVS].nodes;

  const float fabricBw = (kFabricGpusPerHost - 1) * ncclTopoXGMISpeed("gfx1250");
  for (int d = 0; d < built->nodes[DEV].count; d++) {
    struct ncclTopoNode* dev = built->nodes[DEV].nodes + d;
    struct ncclTopoLink* up = findLink(dev, nvs);
    struct ncclTopoLink* down = findLink(nvs, dev);
    ASSERT_NE(up, nullptr) << "DEV " << d;
    ASSERT_NE(down, nullptr) << "DEV " << d;
    EXPECT_FLOAT_EQ(up->bw, fabricBw) << "DEV " << d;
    EXPECT_FLOAT_EQ(down->bw, fabricBw) << "DEV " << d;
  }
  for (int g = 0; g < built->nodes[GPU].count; g++) {
    for (int p = 0; p < built->nodes[GPU].count; p++) {
      if (p == g) continue;
      EXPECT_EQ(built->nodes[GPU].nodes[g].paths[GPU][p].type, PATH_NVL) << "GPU " << g << " -> GPU " << p;
    }
  }

  built->nRanks = 2 * built->nodes[GPU].count;
  built->inter = 1;
  ASSERT_EQ(ncclTopoSearchInit(built), ncclSuccess);
  const int patterns[] = {NCCL_TOPO_PATTERN_RING, NCCL_TOPO_PATTERN_BALANCED_TREE};
  for (int pattern : patterns) {
    struct ncclTopoGraph graph;
    memset(&graph, 0, sizeof(graph));
    graph.pattern = pattern;
    graph.minChannels = 1;
    graph.maxChannels = MAXCHANNELS / 2;
    ASSERT_EQ(ncclTopoCompute(built, &graph), ncclSuccess) << "pattern " << pattern;
    EXPECT_GT(graph.bwIntra, 0.1f) << "pattern " << pattern;
    EXPECT_EQ(graph.typeIntra, PATH_NVL) << "pattern " << pattern;
  }

  ncclTopoFree(built);
}

// A host whose entries lack fabric_supported keeps its direct links and stays off the switch. Its
// GPUs stay unreachable from the fabric hosts (PATH_DIS), as every cross-host pair was before the
// switch, while the fabric hosts still reach each other through it.
TEST_F(TopoTest, UaloeFabric_NonFabricHostStaysOffTheSwitch) {
  const uint64_t hostA = 0x12518, hostB = 0x12519, hostC = 0x1251a;
  setCrossClique(1);
  addFabricHost(hostA, /*baseRank=*/0, /*fabricSupported=*/1);
  addFabricHost(hostB, /*baseRank=*/kFabricGpusPerHost, /*fabricSupported=*/1);
  addFabricHost(hostC, /*baseRank=*/2 * kFabricGpusPerHost, /*fabricSupported=*/0);
  struct ncclTopoSystem* built = buildSystemWithPaths(hostA);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nHosts, 3);
  ASSERT_EQ(built->nodes[NVS].count, 1);
  struct ncclTopoNode* nvs = built->nodes[NVS].nodes;

  // Ranks below this are on the fabric hosts.
  const int firstNonFabricRank = 2 * kFabricGpusPerHost;
  for (int g = 0; g < built->nodes[GPU].count; g++) {
    struct ncclTopoNode* gpu = built->nodes[GPU].nodes + g;
    bool gFabric = gpu->gpu.rank < firstNonFabricRank;
    EXPECT_EQ(findLink(gpu->gpu.parent, nvs) != nullptr, gFabric) << "rank " << gpu->gpu.rank;
    for (int p = 0; p < built->nodes[GPU].count; p++) {
      if (p == g) continue;
      struct ncclTopoNode* peer = built->nodes[GPU].nodes + p;
      bool pFabric = peer->gpu.rank < firstNonFabricRank;
      struct ncclTopoLinkList* path = gpu->paths[GPU] + p;
      SCOPED_TRACE(testing::Message() << "rank " << gpu->gpu.rank << " -> rank " << peer->gpu.rank);
      bool viaNvs = false;
      for (int h = 0; h < path->count; h++) viaNvs |= path->list[h]->remNode == nvs;
      if (gFabric && pFabric) {
        EXPECT_EQ(path->type, PATH_NVL);
        EXPECT_TRUE(viaNvs);
      } else if (!gFabric && !pFabric) {
        EXPECT_EQ(path->type, PATH_NVL);
        EXPECT_FALSE(viaNvs);
      } else {
        EXPECT_EQ(path->type, PATH_DIS);
      }
    }
  }

  ncclTopoFree(built);
}

// fabric_bw_gbps is the bandwidth of the GPU as a whole: the DEV gets that, not that times its peer entries.
TEST_F(TopoTest, UaloeFabric_PlatformBandwidthIsOneLinkPerDev) {
  expectFabricSwitchBandwidth("900", 900.0f);
}

// A value that is not a positive number is as good as none: the per-entry default applies.
TEST_F(TopoTest, UaloeFabric_ZeroPlatformBandwidthUsesDefault) {
  expectFabricSwitchBandwidth("0", kFabricPeerEntries * ncclTopoXGMISpeed("gfx1250"));
}

TEST_F(TopoTest, UaloeFabric_NegativePlatformBandwidthUsesDefault) {
  expectFabricSwitchBandwidth("-1", kFabricPeerEntries * ncclTopoXGMISpeed("gfx1250"));
}

TEST_F(TopoTest, UaloeFabric_NanPlatformBandwidthUsesDefault) {
  expectFabricSwitchBandwidth("nan", kFabricPeerEntries * ncclTopoXGMISpeed("gfx1250"));
}

TEST_F(TopoTest, UaloeFabric_InfinitePlatformBandwidthUsesDefault) {
  expectFabricSwitchBandwidth("inf", kFabricPeerEntries * ncclTopoXGMISpeed("gfx1250"));
}

TEST_F(TopoTest, UaloeFabric_UnparsablePlatformBandwidthUsesDefault) {
  expectFabricSwitchBandwidth("fast", kFabricPeerEntries * ncclTopoXGMISpeed("gfx1250"));
}

// Each host's entries decide its own DEVs, so a host dumped without the attribute keeps the default.
TEST_F(TopoTest, UaloeFabric_PlatformBandwidthIsPerHost) {
  const uint64_t hostA = 0x12522, hostB = 0x12523;
  setCrossClique(1);
  addFabricHost(hostA, /*baseRank=*/0, /*fabricSupported=*/1, "900");
  addFabricHost(hostB, /*baseRank=*/kFabricGpusPerHost, /*fabricSupported=*/1);
  struct ncclTopoSystem* built = buildSystemWithPaths(hostA);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[NVS].count, 1);
  struct ncclTopoNode* nvs = built->nodes[NVS].nodes;

  for (int g = 0; g < built->nodes[GPU].count; g++) {
    struct ncclTopoNode* gpu = built->nodes[GPU].nodes + g;
    const bool onHostA = gpu->gpu.rank < kFabricGpusPerHost;
    const float expected = onHostA ? 900.0f : kFabricPeerEntries * ncclTopoXGMISpeed("gfx1250");
    struct ncclTopoLink* up = findLink(gpu->gpu.parent, nvs);
    ASSERT_NE(up, nullptr) << "rank " << gpu->gpu.rank;
    EXPECT_FLOAT_EQ(up->bw, expected) << "rank " << gpu->gpu.rank;
    struct ncclTopoLink* down = findLink(nvs, gpu->gpu.parent);
    ASSERT_NE(down, nullptr) << "rank " << gpu->gpu.rank;
    EXPECT_FLOAT_EQ(down->bw, expected) << "rank " << gpu->gpu.rank;
  }

  ncclTopoFree(built);
}

// The platform bandwidth belongs to the switch link only: where there is no switch, the direct peer links
// keep their per-entry bandwidth.
TEST_F(TopoTest, UaloeFabric_PlatformBandwidthIgnoredInsideOneClique) {
  expectDirectPeerLinksOnly(
      buildTwoFabricHosts(0x12524, 0x12525, /*fabricSupported=*/1, /*crossClique=*/0, "900"));
}

TEST_F(TopoTest, UaloeFabric_PlatformBandwidthIgnoredOnOneHost) {
  setCrossClique(1);
  addFabricHost(0x12526, /*baseRank=*/0, /*fabricSupported=*/1, "900");
  expectDirectPeerLinksOnly(buildSystemWithPaths(0x12526));
}

TEST_F(TopoTest, UaloeFabric_PlatformBandwidthIgnoredOnXgmiEntries) {
  expectDirectPeerLinksOnly(
      buildTwoFabricHosts(0x12527, 0x12528, /*fabricSupported=*/0, /*crossClique=*/1, "900"));
}

// A full clique puts every DEV on the shared NVS, so one BFS level from a GPU holds the other 143
// DEVs plus the CPU and NIC behind its PCI switch, more than NCCL_TOPO_MAX_NODES entries.
TEST_F(TopoTest, UaloeFabric_FullCliqueFitsPathFrontier) {
  const int nHosts = NCCL_TOPO_MAX_NODES / kFabricGpusPerHost;
  ASSERT_NO_FATAL_FAILURE(resetXml(1 /* <system> */ + nHosts * kFabricHostXmlNodes));
  setCrossClique(1);
  for (int h = 0; h < nHosts; h++) {
    addFabricHost(0x12600 + h, /*baseRank=*/h * kFabricGpusPerHost, /*fabricSupported=*/1);
  }
  struct ncclTopoSystem* built = buildSystemWithPaths(0x12600);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nHosts, nHosts);
  ASSERT_EQ(built->nodes[DEV].count, NCCL_TOPO_MAX_NODES);
  ASSERT_EQ(built->nodes[NVS].count, 1);

  int nonNvlPairs = 0;
  for (int g = 0; g < built->nodes[GPU].count; g++) {
    for (int p = 0; p < built->nodes[GPU].count; p++) {
      if (p != g && built->nodes[GPU].nodes[g].paths[GPU][p].type != PATH_NVL) nonNvlPairs++;
    }
  }
  EXPECT_EQ(nonNvlPairs, 0);

  ncclTopoFree(built);
}

// ROCM-34699 / PLAT-219049. On Helios every GPU and NIC hangs off the host bridge, so before the
// rewrite a GPU sees all NICs of its socket at PATH_PHB. With one rank per node, GIN then opened
// connections on ionic_0 and ionic_1 for GPU0 and spread its contexts over both, but a gfx1250 NIC
// can only DMA the GPU in its own PCI domain, and the cross-domain transfers hard-hung the host.
// GIN and RMA nodes now carry the NIC busId and get the same-domain rewrite NET already had.
TEST_F(TopoTest, SameDomainGinPaths_Gfx1250PicksOnlyTheAttachedNic) {
  const uint64_t host = 0xf4;
  struct ncclXmlNode* cpu = addSystemCpu(host);
  addGpuAndGinNic(cpu, /*gpuDomain=*/1, /*nicDomain=*/1, /*dev=*/0, /*rank=*/0, "gfx1250");
  addGpuAndGinNic(cpu, /*gpuDomain=*/1, /*nicDomain=*/2, /*dev=*/1, /*rank=*/0, "gfx1250", /*addGpu=*/false);

  struct ncclTopoSystem* built = buildSystemWithPaths(host);
  ASSERT_NE(built, nullptr);
  ASSERT_EQ(built->nodes[GPU].count, 1);
  ASSERT_EQ(built->nodes[GIN].count, 2);
  ASSERT_EQ(built->nodes[RMA].count, 2);

  struct ncclTopoNode* gpu = built->nodes[GPU].nodes;
  for (int type : {GIN, RMA}) {
    SCOPED_TRACE(testing::Message() << "type " << topoNodeTypeStr[type]);
    const int local = nodeIndexForDomain(built, type, 1);
    const int other = nodeIndexForDomain(built, type, 2);
    ASSERT_GE(local, 0);
    ASSERT_GE(other, 0);
    EXPECT_EQ(gpu->paths[type][local].type, PATH_PXB);
    EXPECT_EQ(built->nodes[type].nodes[local].paths[GPU][0].type, PATH_PXB);
    EXPECT_EQ(gpu->paths[type][other].type, PATH_PHB);
  }

  std::unique_ptr<struct ncclComm> comm(new ncclComm());
  comm->topo = built;
  comm->rank = 0;
  comm->nRanks = 1;

  int devs[NCCL_TOPO_MAX_NODES];
  int count = -1;
  std::fill(std::begin(devs), std::end(devs), -1);
  ASSERT_EQ(ncclTopoGetLocalGinDevs(comm.get(), devs, &count), ncclSuccess);
  EXPECT_EQ(count, 1);
  EXPECT_EQ(devs[0], built->nodes[GIN].nodes[nodeIndexForDomain(built, GIN, 1)].net.dev);
  count = -1;
  std::fill(std::begin(devs), std::end(devs), -1);
  ASSERT_EQ(ncclTopoGetLocalRmaDevs(comm.get(), devs, &count), ncclSuccess);
  EXPECT_EQ(count, 1);
  EXPECT_EQ(devs[0], built->nodes[RMA].nodes[nodeIndexForDomain(built, RMA, 1)].net.dev);

  ncclTopoFree(built);
}

// ncclTopoGetLocal ranks by bandwidth before path type, so a faster cross-domain NIC would
// outrank a same-domain NIC without pre-ranking domain filtering on gfx1250.
TEST_F(TopoTest, SameDomainGinPaths_Gfx1250PrefersSameDomainOverFasterCrossDomain) {
  RUN_ISOLATED_TEST(
      "SameDomainGinPaths_Gfx1250PrefersSameDomainOverFasterCrossDomain",
      [this]() {
        ::unsetenv("RCCL_ALLOW_CROSS_DOMAIN_NIC");
        const uint64_t host = 0xf8;
        struct ncclXmlNode* cpu = addSystemCpu(host);
        addGpuAndGinNic(cpu, /*gpuDomain=*/1, /*nicDomain=*/1, /*dev=*/0, /*rank=*/0, "gfx1250",
                        /*addGpu=*/true, /*speed=*/100000);
        addGpuAndGinNic(cpu, /*gpuDomain=*/1, /*nicDomain=*/2, /*dev=*/1, /*rank=*/0, "gfx1250",
                        /*addGpu=*/false, /*speed=*/400000);

        struct ncclTopoSystem* built = buildSystemWithPaths(host);
        ASSERT_NE(built, nullptr);

        // Confirm the cross-domain NIC is strictly faster (same-domain is below the 24 GB/s PCI
        // link cap), so bandwidth-first ranking would pick dev 1 without domain filtering.
        struct ncclTopoNode* gpu = built->nodes[GPU].nodes;
        for (int type : {GIN, RMA}) {
          const int local = nodeIndexForDomain(built, type, 1);
          const int other = nodeIndexForDomain(built, type, 2);
          ASSERT_GE(local, 0);
          ASSERT_GE(other, 0);
          ASSERT_LT(gpu->paths[type][local].bw, gpu->paths[type][other].bw);
        }

        std::unique_ptr<struct ncclComm> comm(new ncclComm());
        comm->topo = built;
        comm->rank = 0;
        comm->nRanks = 1;

        int devs[NCCL_TOPO_MAX_NODES];
        int count = -1;
        std::fill(std::begin(devs), std::end(devs), -1);
        ASSERT_EQ(ncclTopoGetLocalGinDevs(comm.get(), devs, &count), ncclSuccess);
        EXPECT_EQ(count, 1);
        EXPECT_EQ(devs[0], 0);
        count = -1;
        std::fill(std::begin(devs), std::end(devs), -1);
        ASSERT_EQ(ncclTopoGetLocalRmaDevs(comm.get(), devs, &count), ncclSuccess);
        EXPECT_EQ(count, 1);
        EXPECT_EQ(devs[0], 0);

        ncclTopoFree(built);
      });
}

// If the only GIN NIC left for a gfx1250 GPU is in another PCI domain (for example NCCL_IB_HCA
// names only the wrong NIC), report zero devices for the count allgather so every rank can refuse
// the connection without hanging peers. RCCL_ALLOW_CROSS_DOMAIN_NIC=1 lifts the guard.
TEST_F(TopoTest, CrossDomainGinNic_Gfx1250IsRefused) {
  // RCCL_PARAM caches the override for the whole process.
  RUN_ISOLATED_TEST(
      "CrossDomainGinNic_Gfx1250IsRefused",
      [this]() {
        ::unsetenv("RCCL_ALLOW_CROSS_DOMAIN_NIC");
        checkCrossDomainGinNic("gfx1250", 0);
      });
}

TEST_F(TopoTest, CrossDomainGinNic_Gfx1250TwoCrossDomainNicsRefused) {
  RUN_ISOLATED_TEST(
      "CrossDomainGinNic_Gfx1250TwoCrossDomainNicsRefused",
      [this]() {
        ::unsetenv("RCCL_ALLOW_CROSS_DOMAIN_NIC");
        const uint64_t host = 0xf9;
        struct ncclXmlNode* cpu = addSystemCpu(host);
        addGpuAndGinNic(cpu, /*gpuDomain=*/1, /*nicDomain=*/2, /*dev=*/0, /*rank=*/0, "gfx1250");
        addGpuAndGinNic(cpu, /*gpuDomain=*/1, /*nicDomain=*/3, /*dev=*/1, /*rank=*/0, "gfx1250",
                        /*addGpu=*/false);
        struct ncclTopoSystem* built = buildSystemWithPaths(host);
        ASSERT_NE(built, nullptr);

        std::unique_ptr<struct ncclComm> comm(new ncclComm());
        comm->topo = built;
        comm->rank = 0;
        comm->nRanks = 1;

        int devs[NCCL_TOPO_MAX_NODES];
        int count = -1;
        std::fill(std::begin(devs), std::end(devs), -1);
        ASSERT_EQ(ncclTopoGetLocalGinDevs(comm.get(), devs, &count), ncclSuccess);
        EXPECT_EQ(count, 0);
        count = -1;
        std::fill(std::begin(devs), std::end(devs), -1);
        ASSERT_EQ(ncclTopoGetLocalRmaDevs(comm.get(), devs, &count), ncclSuccess);
        EXPECT_EQ(count, 0);
        ncclTopoFree(built);
      });
}

TEST_F(TopoTest, CrossDomainGinNic_Gfx1250ZeroBusIdFailsOpen) {
  RUN_ISOLATED_TEST(
      "CrossDomainGinNic_Gfx1250ZeroBusIdFailsOpen",
      [this]() {
        ::unsetenv("RCCL_ALLOW_CROSS_DOMAIN_NIC");
        const uint64_t host = 0xfa;
        struct ncclXmlNode* cpu = addSystemCpu(host);
        addGpuAndGinNic(cpu, /*gpuDomain=*/1, /*nicDomain=*/2, /*dev=*/0, /*rank=*/0, "gfx1250");
        struct ncclTopoSystem* built = buildSystemWithPaths(host);
        ASSERT_NE(built, nullptr);
        for (int type : {GIN, RMA}) {
          ASSERT_EQ(built->nodes[type].count, 1);
          built->nodes[type].nodes[0].net.busId = 0;
        }

        std::unique_ptr<struct ncclComm> comm(new ncclComm());
        comm->topo = built;
        comm->rank = 0;
        comm->nRanks = 1;

        int devs[NCCL_TOPO_MAX_NODES];
        int count = -1;
        std::fill(std::begin(devs), std::end(devs), -1);
        ASSERT_EQ(ncclTopoGetLocalGinDevs(comm.get(), devs, &count), ncclSuccess);
        EXPECT_EQ(count, 1);
        EXPECT_EQ(devs[0], 0);
        count = -1;
        std::fill(std::begin(devs), std::end(devs), -1);
        ASSERT_EQ(ncclTopoGetLocalRmaDevs(comm.get(), devs, &count), ncclSuccess);
        EXPECT_EQ(count, 1);
        EXPECT_EQ(devs[0], 0);
        ncclTopoFree(built);
      });
}

TEST_F(TopoTest, CrossDomainGinNic_Gfx1250OverrideAllowsIt) {
  RUN_ISOLATED_TEST_WITH_ENV(
      "CrossDomainGinNic_Gfx1250OverrideAllowsIt",
      [this]() { checkCrossDomainGinNic("gfx1250", 1); },
      {{"RCCL_ALLOW_CROSS_DOMAIN_NIC", "1"}});
}

TEST_F(TopoTest, CrossDomainGinNic_OtherArchIsAllowed) {
  RUN_ISOLATED_TEST(
      "CrossDomainGinNic_OtherArchIsAllowed",
      [this]() {
        ::unsetenv("RCCL_ALLOW_CROSS_DOMAIN_NIC");
        checkCrossDomainGinNic("gfx942", 1, /*expectPhb=*/true);
      });
}

// MNNVL keeps GIN/RMA nodes from both hosts. Both hosts can number their first NIC dev 0, but
// only the local host's NIC busId is relevant to the GPU's PCI-domain check.
TEST_F(TopoTest, CrossDomainGinNic_FusedHostsMatchLocalNic) {
  RUN_ISOLATED_TEST(
      "CrossDomainGinNic_FusedHostsMatchLocalNic",
      [this]() {
        ::unsetenv("RCCL_ALLOW_CROSS_DOMAIN_NIC");
        const uint64_t hostA = 0xf6, hostB = 0xf7;
        ASSERT_NO_FATAL_FAILURE(resetXml(1 + 2 * (kFabricHostXmlNodes + 2 * kFabricGpusPerHost)));
        setCrossClique(1);
        addFabricHost(hostA, /*baseRank=*/0, /*fabricSupported=*/1, nullptr, /*withGinRma=*/true,
                      /*pciDomain=*/2);
        addFabricHost(hostB, /*baseRank=*/kFabricGpusPerHost, /*fabricSupported=*/1, nullptr,
                      /*withGinRma=*/true, /*pciDomain=*/0);
        struct ncclTopoSystem* built = buildSystemWithPaths(hostB);
        ASSERT_NE(built, nullptr);

        int localGpu = -1;
        for (int g = 0; g < built->nodes[GPU].count; g++) {
          if (built->nodes[GPU].nodes[g].gpu.rank == kFabricGpusPerHost) localGpu = g;
        }
        ASSERT_GE(localGpu, 0);
        const int localSystemId = NCCL_TOPO_ID_SYSTEM_ID(built->nodes[GPU].nodes[localGpu].id);
        for (int type : {GIN, RMA}) {
          SCOPED_TRACE(topoNodeTypeStr[type]);
          ASSERT_EQ(built->nodes[type].count, 2 * kFabricGpusPerHost);
          int remoteNic = -1, localNic = -1;
          for (int n = 0; n < built->nodes[type].count; n++) {
            struct ncclTopoNode* nic = built->nodes[type].nodes + n;
            if (nic->net.dev != 0) continue;
            if (NCCL_TOPO_ID_SYSTEM_ID(nic->id) == localSystemId) localNic = n;
            else remoteNic = n;
          }
          ASSERT_GE(remoteNic, 0);
          ASSERT_GE(localNic, 0);
          EXPECT_LT(remoteNic, localNic); // The old lookup matched this earlier dev 0.
          EXPECT_EQ(NCCL_BUSID_DOMAIN(built->nodes[type].nodes[remoteNic].net.busId), 2);
          EXPECT_EQ(NCCL_BUSID_DOMAIN(built->nodes[type].nodes[localNic].net.busId), 0);
        }

        std::unique_ptr<struct ncclComm> comm(new ncclComm());
        comm->topo = built;
        comm->rank = kFabricGpusPerHost;
        comm->nRanks = 2 * kFabricGpusPerHost;
        int devs[NCCL_TOPO_MAX_NODES];
        int count = -1;
        std::fill(std::begin(devs), std::end(devs), -1);
        ASSERT_EQ(ncclTopoGetLocalGinDevs(comm.get(), devs, &count), ncclSuccess);
        EXPECT_EQ(count, 1);
        EXPECT_EQ(devs[0], 0);
        count = -1;
        std::fill(std::begin(devs), std::end(devs), -1);
        ASSERT_EQ(ncclTopoGetLocalRmaDevs(comm.get(), devs, &count), ncclSuccess);
        EXPECT_EQ(count, 1);
        EXPECT_EQ(devs[0], 0);
        ncclTopoFree(built);
      });
}


#else // !(__HIP_PLATFORM_AMD__ || __HIPCC__)

// ncclTopoAddXGMI() is not built on non-HIP platforms, so register one skipped
// test instead so the suite still exists and links there.
TEST_F(TopoTest, XgmiTestsSkippedOnNonHipBuild) {
  GTEST_SKIP() << "ncclTopoAddXGMI is only built on HIP/AMD platforms";
}

#endif // __HIP_PLATFORM_AMD__ || __HIPCC__

} // namespace RcclUnitTesting
