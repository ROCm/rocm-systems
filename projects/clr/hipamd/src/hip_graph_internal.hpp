/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once
#include <algorithm>
#include <atomic>
#include <queue>
#include <stack>
#include <iostream>
#include <unordered_map>
#include <unordered_set>
#include <shared_mutex>
#include <vector>

#include "hip/hip_runtime.h"
#include "hip_internal.hpp"
#include "hip_graph_helper.hpp"
#include "hip_event.hpp"
#include "hip_platform.hpp"
#include "hip_mempool_impl.hpp"
#include "hip_vm.hpp"
#include "utils/nontemporal.hpp"

typedef struct ihipExtKernelEvents {
  hipEvent_t startEvent_;
  hipEvent_t stopEvent_;
} ihipExtKernelEvents;

namespace hip {
class Graph;
class GraphNode;
class GraphExecBase;
class GraphExecClassic;
class GraphExecSegmented;
class ChildGraphNode;
class UserObject;
class GraphKernelNode;
class GraphMemAllocNode;
typedef GraphNode* Node;
enum class GraphMemcpyNodeKind {
  None,
  ThreeD,
  OneD,
  FromSymbol,
  ToSymbol,
  Driver,
};

// Symbol nodes can switch to generic 1D operation through the 1D setter APIs.
inline bool IsMemcpy1DFamily(GraphMemcpyNodeKind kind) {
  return kind == GraphMemcpyNodeKind::OneD || kind == GraphMemcpyNodeKind::FromSymbol ||
         kind == GraphMemcpyNodeKind::ToSymbol;
}

// Compares two dependency lists as sets, mapping new nodes to old through newToOld.
inline bool HasMatchingDependencies(const std::vector<Node>& oldDependencies,
                                    const std::vector<Node>& newDependencies,
                                    const std::unordered_map<Node, Node>& newToOld) {
  if (newDependencies.size() != oldDependencies.size()) {
    return false;
  }
  const std::unordered_set<Node> oldDependencySet(oldDependencies.begin(), oldDependencies.end());
  for (const Node& newDep : newDependencies) {
    auto it = newToOld.find(newDep);
    if (it == newToOld.end() || oldDependencySet.find(it->second) == oldDependencySet.end()) {
      return false;
    }
  }
  return true;
}
hipError_t ihipGraphAddNode(hip::GraphNode* graphNode, hip::Graph* graph,
                            hip::GraphNode* const* pDependencies, size_t numDependencies,
                            bool capture = true, int devId = 0);

class UserObject : public amd::ReferenceCountedObject {
  typedef void (*UserCallbackDestructor)(void* data);

 public:
  // Graphs owns this user object.
  // In case if User object is about to be deleted (last release()), Pointer refering to it
  // should be cleared from Graph's list of user object.
  std::unordered_set<Graph*> owning_graphs_;

  UserObject(UserCallbackDestructor callback, void* data)
      : ReferenceCountedObject(), callback_(callback), data_(data) {
    amd::ScopedLock lock(UserObjectLock_);
    ObjectSet_.insert(this);
  }

  virtual ~UserObject() {
    amd::ScopedLock lock(UserObjectLock_);
    if (callback_ != nullptr) {
      callback_(data_);
    }
    ObjectSet_.erase(this);
    owning_graphs_.clear();
  }

  void increaseRefCount(const unsigned int refCount) {
    for (uint32_t i = 0; i < refCount; i++) {
      retain();
    }
  }

  void decreaseRefCount(const unsigned int refCount) {
    assert((refCount <= referenceCount()) && "count is bigger than refcount");
    for (uint32_t i = 0; i < refCount; i++) {
      release();
    }
  }

  static bool isUserObjvalid(UserObject* pUsertObj) {
    amd::ScopedLock lock(UserObjectLock_);
    auto it = ObjectSet_.find(pUsertObj);
    if (it == ObjectSet_.end()) {
      return false;
    }
    return true;
  }

  static void removeUSerObj(UserObject* pUsertObj) {
    amd::ScopedLock lock(UserObjectLock_);
    auto it = ObjectSet_.find(pUsertObj);
    if (it != ObjectSet_.end()) {
      ObjectSet_.erase(it);
    }
  }

 private:
  UserCallbackDestructor callback_;
  void* data_;
  //! Disable default operator=
  UserObject& operator=(const UserObject&) = delete;
  //! Disable copy constructor
  UserObject(const UserObject& obj) = delete;
  static std::unordered_set<UserObject*> ObjectSet_;
  static amd::Monitor UserObjectLock_;
};

class hipGraphNodeDOTAttribute {
 protected:
  const char* style_;
  const char* shape_;
  const char* label_;

  hipGraphNodeDOTAttribute(const char* style, const char* shape, const char* label) {
    style_ = style;
    shape_ = shape;
    label_ = label;
  }

  hipGraphNodeDOTAttribute() {
    style_ = "solid";
    shape_ = "rectangle";
    label_ = "";
  }

  hipGraphNodeDOTAttribute(const hipGraphNodeDOTAttribute& node) {
    style_ = node.style_;
    shape_ = node.shape_;
    label_ = node.label_;
  }

  virtual const char* GetShape(hipGraphDebugDotFlags flag) { return shape_; }

  virtual std::string GetLabel(hipGraphDebugDotFlags flag) { return label_; }

  virtual void PrintAttributes(std::ostream& out, hipGraphDebugDotFlags flag) {}
};

class GraphKernelArgManager : public amd::ReferenceCountedObject,
                              public amd::GraphKernelArgManager {
 public:
  GraphKernelArgManager() : amd::ReferenceCountedObject() {}
  ~GraphKernelArgManager() {
    for (auto kernarg : kernarg_graph_) {
      //! Release the kernel arg pools
      for (auto& element : kernarg.second) {
        kernarg.first->hostFree(element.kernarg_pool_addr_, element.kernarg_pool_size_);
      }
      kernarg.second.clear();
    }
  }

  //! Allocate kernel arg pool on device for the given size.
  bool AllocGraphKernargPool(size_t pool_size, amd::Device* device);

  // Allocate kernel args from current chunck for given size and alignment.
  // If kernel arg pool is full allocate new chunck and alloc kern args from new pool.
  address AllocKernArg(size_t size, size_t alignment, int devId) override;

  // Do HDP flush/When HDP flush register is invalid fallback to Readback
  void ReadBackOrFlush();

 private:
  struct KernelArgPoolGraph {
    KernelArgPoolGraph(address base_addr, size_t size)
        : kernarg_pool_addr_(base_addr), kernarg_pool_size_(size), kernarg_pool_offset_(0) {}
    address kernarg_pool_addr_;   //! Base address of the kernel arg pool
    size_t kernarg_pool_size_;    //! Size of the pool
    size_t kernarg_pool_offset_;  //! Current offset in the kernel arg alloc
  };
  bool device_kernarg_pool_ = false;  //! Indicate if kernel pool in device mem
  std::unordered_map<amd::Device*, std::vector<KernelArgPoolGraph>>
      kernarg_graph_;  //! Vector of allocated kernarg pool per device
  using KernelArgImpl = device::Settings::KernelArgImpl;
};

//! Per-GraphExecBase pool of HW event sets, taken from the device's pool and given back to it
//! when the graph is destroyed.
class GraphSignalManager : public amd::ReferenceCountedObject {
 public:
  GraphSignalManager() : amd::ReferenceCountedObject() {}
  ~GraphSignalManager();

  //! Take `num_sets` signal sets of `count` signals each at instantiate
  //! time, so launches never pay signal creation on the hot path.
  bool Prepopulate(amd::Device* device, int count, int num_sets);

  //! Acquire a ready signal set for a single launch. Pops from the free pool;
  //! takes a new set from the device only if the pool is unexpectedly empty.
  bool AcquireSet(amd::Device* device, int count, std::vector<void*>& out_set);

  //! Re-arm a used set and return it to the free pool. Called from the launch
  //! completion callback, which guarantees the launch's GPU work has finished.
  void ReleaseSet(amd::Device* device, std::vector<void*>& set);

 private:
  std::mutex lock_;
  //! Per-device stack of free signal sets available for reuse.
  std::unordered_map<amd::Device*, std::vector<std::vector<void*>>> free_sets_;
};

//! Records one signal set borrowed by a root or child graph during a launch.
//! The root completion callback collects these records across the hierarchy and
//! returns each set to the GraphSignalManager that owns it.
struct GraphLaunchSignalSet {
  GraphSignalManager* manager;
  amd::Device* device;
  std::vector<void*> signals;
};

class GraphNode : public hipGraphNodeDOTAttribute {
 protected:
  /// Copy Constructor. This is protected to prevent accidental copies causing unexpected behaviors.
  GraphNode(const GraphNode& node) : hipGraphNodeDOTAttribute(node) {
    type_ = node.type_;
    visited_ = false;
    id_ = node.id_;
    parentGraph_ = nullptr;
    amd::ScopedLock lock(nodeSetLock_);
    nodeSet_.insert(this);
    isEnabled_ = node.isEnabled_;
    dev_id_ = node.dev_id_;
    captureStream_ = node.captureStream_;
    captureSeq_ = node.captureSeq_;
  }

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphNode& operator=(const GraphNode&) = delete;

 public:
  GraphNode(hipGraphNodeType type, const char* style = "", const char* shape = "",
            const char* label = "")
      : hipGraphNodeDOTAttribute(style, shape, label),
        id_(0),
        type_(type),
        visited_(false),
        parentGraph_(nullptr),
        isEnabled_(1),
        dev_id_(ihipGetDevice()) {
    amd::ScopedLock lock(nodeSetLock_);
    nodeSet_.insert(this);
  }

  virtual ~GraphNode() {
    for (auto node : edges_) {
      node->RemoveDependency(this);
    }
    for (auto node : dependencies_) {
      node->RemoveEdge(this);
    }
    for (auto packet : gpuPackets_) {
      delete[] packet;
    }
    for (auto packet : gpuMetadataPackets_) {
      delete[] packet;
    }
    amd::ScopedLock lock(nodeSetLock_);
    nodeSet_.erase(this);
  }

  // check node validity
  static bool isNodeValid(GraphNode* pGraphNode) {
    amd::ScopedLock lock(nodeSetLock_);
    if (pGraphNode == nullptr || nodeSet_.find(pGraphNode) == nodeSet_.end()) {
      return false;
    }
    return true;
  }
  // Return gpu packet address to update with actual packet under capture.
  std::vector<uint8_t*>& GetAqlPackets() { return gpuPackets_; }
  // Return captured metadata-prefetch packets (parallel to gpuPackets_).
  std::vector<uint8_t*>& GetMetadataPackets() { return gpuMetadataPackets_; }
  void SetKernelName(const std::string* kernelName) { capturedKernelName_ = kernelName; }
  const std::string* GetKernelName() const { return capturedKernelName_; }
  size_t GetKerArgSize() const { return alignedKernArgSize_; }
  size_t GetKernargSegmentByteSize() const { return kernargSegmentByteSize_; }
  size_t GetKernargSegmentAlignment() const { return kernargSegmentAlignment_; }

  //! Capture packets and append them to the provided batch vectors without modifying existing
  //! entries. Each AQL packet appends one kernel-name entry and, when |batchMetadataPackets| is
  //! provided, one metadata entry. Metadata entries are nullptr when a packet produced no metadata
  //! (e.g. the device has no metadata ring buffer), keeping the vectors index-aligned. A successful
  //! return guarantees that at least one packet was captured.
  virtual hipError_t CaptureAndFormPacket(GraphKernelArgManager* kernArgMgr,
                                  std::vector<uint8_t*>* batchPackets = nullptr,
                                  std::vector<const std::string*>* batchKernelNames = nullptr,
                                  std::vector<uint8_t*>* batchMetadataPackets = nullptr,
                                  bool reuseKernargSlots = true) {
    auto capture_stream = hip::getNullStream(g_devices[dev_id_]->devices()[0]->context(), false);
    hipError_t status = CreateCommand(capture_stream);
    if (status != hipSuccess) {
      return status;
    }

    gpuPacketScratch_.clear();
    gpuMetadataPacketScratch_.clear();
    kernargSlotIndex_ = 0;
    captureCtx_.gpuPackets = &gpuPacketScratch_;
    captureCtx_.gpuMetadataPackets = &gpuMetadataPacketScratch_;
    captureCtx_.reusableGpuPackets = &gpuPackets_;
    captureCtx_.reusableGpuMetadataPackets = &gpuMetadataPackets_;
    captureCtx_.kernargSlots = &kernargSlots_;
    captureCtx_.kernargSlotIndex = &kernargSlotIndex_;
    captureCtx_.reuseKernargSlots = reuseKernargSlots;
    captureCtx_.kernArgMgr = kernArgMgr;
    captureCtx_.capturedKernelName = &capturedKernelName_;

    hipError_t capture_status = hipSuccess;
    for (auto& command : commands_) {
      if (capture_status == hipSuccess) {
        command->setPktCapturingState(true, &captureCtx_);
        // Enqueue command to capture GPU Packet. The packet is not submitted to the device.
        // The packet is stored in gpuPacket_ and submitted during graph launch.
        command->submit(*(command->queue())->vdev());
        if (command->status() < CL_COMPLETE) {
          capture_status = hipErrorOutOfMemory;
        }
      }
      command->release();
    }
    // Commands are captured and released. Clear them from the object.
    commands_.clear();

    if (capture_status == hipSuccess && gpuPacketScratch_.empty()) {
      capture_status = hipErrorUnknown;
    }
    if (capture_status != hipSuccess) {
      // Packet batches still point at this node's previous packets, including the buffers the
      // failed capture took over for reuse. Hand those back and free only the new buffers.
      auto restoreReusedPackets = [](std::vector<uint8_t*>& packets,
                                     std::vector<uint8_t*>& scratch) {
        for (size_t packetIndex = 0; packetIndex < scratch.size(); ++packetIndex) {
          if (packetIndex < packets.size() && packets[packetIndex] == nullptr) {
            packets[packetIndex] = scratch[packetIndex];
          } else {
            delete[] scratch[packetIndex];
          }
        }
        scratch.clear();
      };
      restoreReusedPackets(gpuPackets_, gpuPacketScratch_);
      restoreReusedPackets(gpuMetadataPackets_, gpuMetadataPacketScratch_);
      return capture_status;
    }

    // The metadata capture path appends one metadata packet per AQL packet, but
    // only on devices with a metadata ring buffer. Normalize to be pointer-parallel
    // with gpuPackets_ so downstream flattening can rely on a 1:1 index mapping.
    std::for_each(gpuPackets_.begin(), gpuPackets_.end(), [](auto p) { delete[] p; });
    std::for_each(gpuMetadataPackets_.begin(), gpuMetadataPackets_.end(),
                  [](auto p) { delete[] p; });
    gpuPackets_.clear();
    gpuMetadataPackets_.clear();
    gpuPackets_.swap(gpuPacketScratch_);
    gpuMetadataPackets_.swap(gpuMetadataPacketScratch_);

    if (gpuMetadataPackets_.empty()) {
      gpuMetadataPackets_.resize(gpuPackets_.size(), nullptr);
    }
    gpuPacketScratch_.reserve(gpuPackets_.size());
    gpuMetadataPacketScratch_.reserve(gpuMetadataPackets_.size());

    // Accumulate packets directly into the batch (only if batch vectors are provided)
    if (batchPackets != nullptr && batchKernelNames != nullptr) {
      for (size_t i = 0; i < gpuPackets_.size(); ++i) {
        batchPackets->push_back(gpuPackets_[i]);
        batchKernelNames->push_back(capturedKernelName_);
        if (batchMetadataPackets != nullptr) {
          batchMetadataPackets->push_back(
              i < gpuMetadataPackets_.size() ? gpuMetadataPackets_[i] : nullptr);
        }
      }
    }
    return hipSuccess;
  }
  hip::Stream* GetQueue() const { return stream_; }

  virtual void SetStream(hip::Stream* stream) { stream_ = stream; }
  //! Updates the grpah node with the execution stream
  void SetStream(
      const std::vector<hip::Stream*>& streams  //!< A pool of streams to use in graph's execution
  ) {
    assert(stream_id_ != -1 && "Stream ID wasn't initialized");
    stream_ = streams[stream_id_];
    // Reset the launch ID after the stream assignment
    launch_id_ = -1;
  }
  /// Create amd::command for the graph node
  virtual hipError_t CreateCommand(hip::Stream* stream) {
    commands_.clear();
    eventWaitList_.clear();
    stream_ = stream;
    return hipSuccess;
  }
  /// Return the node ID local to its containing graph
  int GetID() const { return id_; }
  /// Returns command for graph node
  virtual std::vector<amd::Command*>& GetCommands() { return commands_; }
  /// Returns graph node type
  hipGraphNodeType GetType() const { return type_; }
  /// Clone graph node
  virtual GraphNode* clone() const = 0;
  /// Returns graph node indegree
  size_t GetInDegree() const { return dependencies_.size(); }
  /// Returns graph node outdegree
  size_t GetOutDegree() const { return edges_.size(); }
  /// Returns graph node dependencies
  const std::vector<Node>& GetDependencies() const { return dependencies_; }

 private:
  friend class Graph;
  /// Update graph node dependecies
  void SetDependencies(std::vector<Node>& dependencies) {
    dependencies_.clear();
    for (auto entry : dependencies) {
      dependencies_.push_back(entry);
    }
  }
  /// Add graph node dependency
  void AddDependency(const Node& node) {
    dependencies_.push_back(node);
  }
  /// Remove graph node dependency
  void RemoveDependency(const Node& node) {
    dependencies_.erase(std::remove(dependencies_.begin(), dependencies_.end(), node),
                        dependencies_.end());
  }
  void RemoveEdge(const Node& childNode) {
    edges_.erase(std::remove(edges_.begin(), edges_.end(), childNode), edges_.end());
  }
  void AddEdge(const Node& childNode) {
    edges_.push_back(childNode);
  }
  /// Updates graph node children
  void SetEdges(std::vector<Node>& edges) {
    edges_.clear();
    for (auto entry : edges) {
      edges_.push_back(entry);
    }
  }

 public:
  /// Add edge, update parent node outdegree, child node indegree and dependency.
  void AddEdgeDep(const Node& childNode);
  /// Remove edge, update parent node outdegree, child node indegree and dependency.
  bool RemoveEdgeDep(const Node& childNode);
  /// Return graph node children
  const std::vector<Node>& GetEdges() const { return edges_; }
  /// Get topological sort of the nodes embedded as part of the graphnode(e.g. ChildGraph)
  virtual bool TopologicalOrder(std::vector<Node>& TopoOrder) { return true; }
  /// Update waitlist of the nodes embedded as part of the graphnode(e.g. ChildGraph)
  virtual void UpdateEventWaitLists(const amd::Command::EventWaitList& waitList) {
    eventWaitList_ = waitList;
    for (auto command : commands_) {
      command->updateEventWaitList(waitList);
    }
  }
  /// Enqueue commands part of the node
  virtual hipError_t EnqueueCommands(hip::Stream* stream) {
    // If the node is disabled it becomes empty node. To maintain ordering just enqueue marker.
    // Node can be enabled/disabled only for kernel, memcpy and memset nodes.
    if (!isEnabled_ && (type_ == hipGraphNodeTypeKernel || type_ == hipGraphNodeTypeMemcpy ||
                        type_ == hipGraphNodeTypeMemset)) {
      amd::Command* command =
          new amd::Marker(*stream, !kMarkerDisableFlush, eventWaitList_);
      for (auto& oldCommand : commands_) {
        oldCommand->release();
      }
      commands_.clear();
      commands_.push_back(command);
      command->enqueue();
      command->release();
      return hipSuccess;
    }
    for (auto& command : commands_) {
      command->enqueue();
      command->release();
    }
    return hipSuccess;
  }
  Graph* GetParentGraph() const { return parentGraph_; }
  GraphNode* GetOriginalNode() const { return originalNode_; }
  void SetCaptureOrigin(const void* stream, uint64_t seq) {
    captureStream_ = stream;
    captureSeq_ = seq;
  }
  const void* GetCaptureStream() const { return captureStream_; }
  uint64_t GetCaptureSeq() const { return captureSeq_; }
  //! True when committed params have stale packets from a failed recapture.
  bool NeedsRecapture() const { return needsRecapture_; }
  void SetNeedsRecapture(bool needsRecapture) { needsRecapture_ = needsRecapture; }
  virtual Graph* GetChildGraph() { return nullptr; }
  void SetParentGraph(Graph* graph) { parentGraph_ = graph; }
  virtual hipError_t SetParams(GraphNode* node) { return hipSuccess; }
  // Default true: only child-graph nodes carry nested topology to compare.
  virtual bool HasSameTopology(const GraphNode* node) const { return true; }
  // Default false: conservatively forces SetParams for node types without an override.
  virtual bool HasSameParams(const GraphNode* node) const { return false; }
  virtual GraphMemcpyNodeKind GetMemcpyNodeKind() const { return GraphMemcpyNodeKind::None; }
  virtual void SetCapturedPriority(int priority) {}
  virtual void GenerateDOT(std::ostream& fout, hipGraphDebugDotFlags flag) {}
  virtual void GenerateDOTNode(size_t graphId, std::ostream& fout, hipGraphDebugDotFlags flag) {
    fout << "\n";
    std::string nodeName = "graph_" + std::to_string(graphId) + "_node_" + std::to_string(GetID());
    fout << "\"" << nodeName << "\"";
    PrintAttributes(fout, flag);
    fout << "\n";
  }
  virtual void GenerateDOTNodeEdges(size_t graphId, std::ostream& fout,
                                    hipGraphDebugDotFlags flag) {
    for (auto node : edges_) {
      std::string toNodeName =
          "graph_" + std::to_string(graphId) + "_node_" + std::to_string(node->GetID());
      std::string fromNodeName =
          "graph_" + std::to_string(graphId) + "_node_" + std::to_string(GetID());
      fout << "\"" << fromNodeName << "\" -> \"" << toNodeName << "\"" << std::endl;
    }
  }
  virtual std::string GetLabel(hipGraphDebugDotFlags flag) override {
    return (std::to_string(id_) + "\n" + label_);
  }
  unsigned int GetEnabled() const { return isEnabled_; }
  void SetEnabled(unsigned int isEnabled) { isEnabled_ = isEnabled; }

  // Base implementation returns false; specific node types should override.
  virtual bool GraphCaptureEnabled() {
    return false;
  }
  virtual void PrintAttributes(std::ostream& out, hipGraphDebugDotFlags flag) override {
    out << "[";
    out << "style";
    out << "=\"";
    out << style_;
    out << "\"";
    out << "shape";
    out << "=\"";
    out << GetShape(flag);
    out << "\"";
    out << "label";
    out << "=\"";
    out << GetLabel(flag);
    if (DEBUG_HIP_GRAPH_DOT_PRINT) {
      if (DEBUG_HIP_GRAPH_DOT_PRINT >= 2) {
        out << "\nStreamId:" << stream_id_;
        out << "\nHW Queue:" << hw_queue_id_;
      }
      if (segment_id_ == -1) {
        out << "\nStreamId:" << stream_id_;
      }
      out << "\nSignalIsRequired: " << ((signal_is_required_) ? "true" : "false");
      out << "\nDeviceId:" << dev_id_;
    }
    out << "\"";
    if (DEBUG_HIP_GRAPH_DOT_PRINT) {
      if (segment_id_ != -1) {
        const char* colors[] = {"lightcoral", "lightblue", "lightgreen", "lightyellow",
                                "lightpink",  "lightgray", "lightcyan",  "lightsalmon"};
        int color_index = segment_id_ % (sizeof(colors) / sizeof(colors[0]));
        out << ",fillcolor=\"" << colors[color_index] << "\",style=\"filled\"";
      }
    }
    out << "];";
  }
  void SetDeviceId(int id) { dev_id_ = id; }
  int GetDeviceId() const { return dev_id_; }
  bool GetWait() const { return wait_; }
  void SetWait(bool wait) { wait_ = wait; }

 protected:
  // Declare Graph and GraphExecBase as friends of node for simpler access to GraphNode fields
  friend class Graph;
  friend class GraphExecBase;
  friend class GraphExecSegmented;
  hip::Stream* stream_ = nullptr;
  unsigned int id_;
  hipGraphNodeType type_;
  std::vector<amd::Command*> commands_;
  std::vector<Node> edges_;
  std::vector<Node> dependencies_;
  bool visited_;
  int32_t stream_id_ = -1;  //! Stream ID on which this node will be executed
  int hw_queue_id_ = -1; //! Hardware queue ID on which this node will be executed
  int32_t segment_id_ = -1;  //! Segment ID on which this node will be executed
  int32_t launch_id_ = -1;  //! Launch ID of this node in the entire graph execution sequence
  Graph* parentGraph_;
  static std::unordered_set<GraphNode*> nodeSet_;
  static amd::Monitor nodeSetLock_;
  static amd::Monitor WorkerThreadLock_;
  unsigned int isEnabled_;
  GraphNode* originalNode_ = nullptr;
  bool needsRecapture_ = false;       //!< Committed params, stale packets (see NeedsRecapture)
  bool signal_is_required_ = false;   //!< This node requires a signal on the command
  std::vector<uint8_t*> gpuPackets_;  //!< GPU Packet to enqueue during graph launch
  std::vector<uint8_t*> gpuMetadataPackets_;  //!< Metadata prefetch packets (parallel to gpuPackets_)
  std::vector<uint8_t*> gpuPacketScratch_;
  std::vector<uint8_t*> gpuMetadataPacketScratch_;
  std::vector<amd::GraphKernargSlot> kernargSlots_;
  size_t kernargSlotIndex_ = 0;
  amd::GraphPacketCaptureContext captureCtx_;  //!< Installed on commands during packet capture
  const std::string* capturedKernelName_ = nullptr;
  size_t alignedKernArgSize_ = 256;       //!< Aligned size required for kernel args
  size_t kernargSegmentByteSize_ = 512;   //!< Kernel arg segment byte size
  size_t kernargSegmentAlignment_ = 256;  //!< Kernel arg segment alignment
  int dev_id_;  //!< Device Id when node is created(dev id from capture stream/current device
                //!< when explicitly added)
  const void* captureStream_ = nullptr;  //!< Stream that captured this node, if any
  uint64_t captureSeq_ = 0;              //!< Position of this node on captureStream_
  bool wait_ = false;
  //! Dependencies to preserve when a disabled node has no command to carry its wait list.
  amd::Command::EventWaitList eventWaitList_;
};

class GraphEventWaitNode : public GraphNode {
  hipEvent_t event_;

 protected:
  /// Copy Constructor. This is protected to prevent accidental copies causing unexpected behaviors.
  GraphEventWaitNode(const GraphEventWaitNode& rhs) : GraphNode(rhs) { event_ = rhs.event_; }

 public:
  GraphEventWaitNode(hipEvent_t event)
      : GraphNode(hipGraphNodeTypeWaitEvent, "solid", "rectangle", "EVENT_WAIT"), event_(event) {}

  ~GraphEventWaitNode() {}

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphEventWaitNode& operator=(const GraphEventWaitNode&) = delete;

  GraphNode* clone() const override { return new GraphEventWaitNode(*this); }

  hipError_t CreateCommand(hip::Stream* stream) override {
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    hip::Event* e = reinterpret_cast<hip::Event*>(event_);
    commands_.reserve(1);
    amd::Command* command;
    status = e->streamWaitCommand(command, stream);
    commands_.emplace_back(command);
    return status;
  }

  hipError_t EnqueueCommands(hip::Stream* stream) override {
    if (!commands_.empty()) {
      commands_[0]->enqueue();
      commands_[0]->release();
    }
    return hipSuccess;
  }

  void GetParams(hipEvent_t* event) const { *event = event_; }

  hipError_t SetParams(hipEvent_t event) {
    event_ = event;
    return hipSuccess;
  }

  hipError_t SetParams(GraphNode* node) override {
    const GraphEventWaitNode* eventWaitNode = static_cast<GraphEventWaitNode const*>(node);
    return SetParams(eventWaitNode->event_);
  }
};

class Graph {
 public:
  //!< Contains mem alloc dptrs whose corresponding free node is not added to the graph.
  std::unordered_set<void*> memAllocNodePtrs_;
  static std::unordered_set<Graph*> graphSet_;
  static amd::Monitor graphSetLock_;
  //! Maps VA dptr to the exec graph that owns its AllocNode.
  //! Set by VirtualMemAllocNode::submit(), cleared by VirtualMemFreeNode::submit().
  //! Guarded by graphSetLock_. Enables cross-exec DecrementMemAllocNodeCount.
  static std::unordered_map<void*, Graph*> va_alloc_owner_;

  //! Returns true if this exec graph has a MemFreeNode for the given VA dptr.
  //! Used for exec-local has_matching_free and TopologicalOrder() checks.
  //! Defined after GraphMemFreeNode to allow the static_cast.
  bool HasMatchingFreeNode(void* dptr) const;

  //! Decrement the memalloc counter of the exec owning dptr's AllocNode, if any, then erase
  //! the va_alloc_owner_ entry. Called from hipFreeAsync / ihipFree so external frees allow
  //! AutoFreeOnLaunch relaunches even when AutoFreeOnLaunch is false.
  static void NotifyExternalFreeIfGraphOwned(void* dptr);

  //! Records a graph allocation that has no matching free node yet. Shared by the
  //! explicit and stream-capture paths so their bookkeeping cannot diverge.
  static void TrackMemAllocPtr(Graph* graph, void* dptr) {
    if (graph == nullptr || dptr == nullptr) return;
    amd::ScopedLock lock(graphSetLock_);
    graph->memAllocNodePtrs_.insert(dptr);
  }

  //! Finds and erases a tracked dptr across all graphs (an alloc may be freed in a
  //! different graph). Returns false if it is not a live unmatched allocation; both
  //! free paths reject that as hipErrorInvalidValue.
  static bool UntrackMemAllocPtr(void* dptr) {
    if (dptr == nullptr) return false;
    amd::ScopedLock lock(graphSetLock_);
    for (auto* g : graphSet_) {
      auto it = g->memAllocNodePtrs_.find(dptr);
      if (it != g->memAllocNodePtrs_.end()) {
        g->memAllocNodePtrs_.erase(it);
        return true;
      }
    }
    return false;
  }

  //! Returns true when this alloc VA has no matching explicit free node in the graph.
  //! GraphExecBase::TopologicalOrder includes only these in memAllocNodes_; alloc+free
  //! pairs are excluded so AutoFreeOnLaunch does not destroy the MemObjMap entry that
  //! VirtualMemFreeNode::submit() keeps alive for the remap-skip optimization.
  bool IsUnmatchedAlloc(void* dptr) const {
    amd::ScopedLock lock(graphSetLock_);
    return memAllocNodePtrs_.count(dptr) > 0;
  }
  Graph(hip::Device* device, const Graph* original = nullptr)
      : pOriginalGraph_(original),
        id_(nextID.fetch_add(1, std::memory_order_relaxed)),
        device_(device) {
    amd::ScopedLock lock(graphSetLock_);
    graphSet_.insert(this);
    mem_pool_ = device->GetGraphMemoryPool();
    graphInstantiated_ = false;
    roots_.resize(DEBUG_HIP_FORCE_GRAPH_QUEUES);
    leafs_.resize(DEBUG_HIP_FORCE_GRAPH_QUEUES);
    wait_order_.resize(DEBUG_HIP_FORCE_GRAPH_QUEUES);
    streams_dev_.reserve(g_devices.size());
  }
  void RemoveUserObjectFromOwingGraphs(UserObject* uObj) {
    for (auto& g : uObj->owning_graphs_) {
      if (g != this) {
        g->RemoveUserObjGraph(uObj);
      }
    }
  }
  virtual ~Graph() {
    for (auto node : vertices_) {
      delete node;
    }
    amd::ScopedLock lock(graphSetLock_);
    graphSet_.erase(this);
    for (auto it = va_alloc_owner_.begin(); it != va_alloc_owner_.end(); ) {
      if (it->second == this) it = va_alloc_owner_.erase(it);
      else ++it;
    }
    for (auto& userobj : graphUserObj_) {
      // Graph is destorying so remove it from user object's graph list.
      userobj.first->owning_graphs_.erase(this);
      // Bypass if graph owned refcount is more then actual refcount of user object
      if (static_cast<uint>(userobj.second) > userobj.first->referenceCount()) {
        continue;
      }
      // User object is about to die and hence remove it.
      if (userobj.first->referenceCount() == static_cast<uint>(userobj.second)) {
        RemoveUserObjectFromOwingGraphs(userobj.first);
      }
      // Release user object = # of times it is owned by this graph.
      for (int i = 0; i < userobj.second; i++) {
        if (userobj.first->referenceCount() >= 1) {
          userobj.first->release();
        }
      }
    }
    graphUserObj_.clear();
    memAllocNodePtrs_.clear();
  }

  void AddManualNodeDuringCapture(GraphNode* node) { capturedNodes_.insert(node); }

  std::unordered_set<GraphNode*> GetManualNodesDuringCapture() { return capturedNodes_; }

  GraphNode* AddExternalEventWaitNode(hip::GraphNode* pDependencies, size_t numDependencies,
    hipEvent_t event) {
    GraphNode* node = new GraphEventWaitNode(event);
    amd::ScopedLock lock(nodeLock_);
    for (size_t i = 0; i < numDependencies; i++) {
      pDependencies[i].AddEdgeDep(node);
    }
    AddNode(node);
    return node;
  }

  //! Serializes node and edge insertion; host threads capturing into this graph add nodes concurrently.
  amd::Monitor& NodeLock() { return nodeLock_; }

  void RemoveManualNodesDuringCapture() {
    capturedNodes_.erase(capturedNodes_.begin(), capturedNodes_.end());
  }

  /// Return graph unique ID
  int GetID() const { return id_; }
  uint64_t GetTopologyVersion() const { return topologyVersion_; }
  uint64_t GetOriginalTopologyVersion() const { return originalTopologyVersion_; }
  int GetOriginalGraphID() const { return originalGraphId_; }
  void MarkTopologyChanged() { ++topologyVersion_; }

  // check graphs validity
  static bool isGraphValid(Graph* pGraph);

  /// add node to the graph
  void AddNode(const Node& node);
  void RemoveNode(const Node& node);
  /// Returns root nodes, all vertices with 0 in-degrees
  std::vector<Node> GetRootNodes() const;
  /// Returns leaf nodes, all vertices with 0 out-degrees
  std::vector<Node> GetLeafNodes() const;
  /// Returns number of leaf nodes
  size_t GetLeafNodeCount() const;
  /// Returns total numbers of nodes in the graph
  size_t GetNodeCount() const { return vertices_.size(); }
  /// returns all the nodes in the graph
  const std::vector<Node>& GetNodes() const { return vertices_; }
  const std::vector<Node>& GetTopoOrder() const { return topoOrder_; }
  bool HasSegments() const { return !segments_.empty(); }
  //! Returns an owned copy of the update topological order.
  std::vector<Node> GetUpdateTopoOrder();
  /// returns all the edges in the graph
  std::vector<std::pair<Node, Node>> GetEdges() const;
  // returns the original graph ptr if cloned
  const Graph* getOriginalGraph() const { return pOriginalGraph_; }
  // Add user obj resource to graph
  void addUserObjGraph(UserObject* pUserObj) {
    amd::ScopedLock lock(graphSetLock_);
    graphUserObj_.insert({pUserObj, 0});
  }
  // Increments graphUserObj_.second.
  void IncrementGraphUserObjRefCount(UserObject* pUserObj, unsigned int count) {
    amd::ScopedLock lock(graphSetLock_);
    auto it = graphUserObj_.find(pUserObj);
    if (it != graphUserObj_.end()) {
      it->second += count;
    }
  }
  // Decrements graphUserObj_.second.
  void DecrementGraphUserObjRefCount(UserObject* pUserObj, unsigned int count) {
    amd::ScopedLock lock(graphSetLock_);
    auto it = graphUserObj_.find(pUserObj);
    if (it != graphUserObj_.end()) {
      it->second -= count;
    }
  }
  // Check user obj resource from graph is valid
  bool isUserObjGraphValid(UserObject* pUserObj) {
    if (graphUserObj_.find(pUserObj) == graphUserObj_.end()) {
      return false;
    }
    return true;
  }
  // Delete user obj resource from graph
  void RemoveUserObjGraph(UserObject* pUserObj) { graphUserObj_.erase(pUserObj); }

  // Hierarchical path structure for child graph support
  struct HierarchicalPath {
    std::vector<Node> nodes;               //!< Nodes in this path (at this level only)
    Node child_graph_node = nullptr;       //!< Reference to child graph node if present in path
    int child_graph_paths_index = -1;      //!< Index into child_graph_paths (-1 if no child)
    int device_id = -1;                    //!< Device ID for this path
  };

  // Structure to store execution paths for a graph and its children hierarchically
  struct GraphExecutionPaths {
    Graph* graph_ptr = nullptr;           //!< Pointer to the graph this belongs to
    std::vector<HierarchicalPath> paths;  //!< All execution paths at this level only
    std::vector<GraphExecutionPaths> child_graph_paths;  //!< Child graph execution paths
  };

  //! Schedules one node on a virtual stream.
  //! It will also process the nodes in edges, using DFS
  hipError_t ScheduleOneNode(
      Node node,     //!< Node for scheduling on a virtual stream
      int stream_id  //!< Current active virtual stream to use for scheduling
  );

  //! Schedules all nodes in the graph into different streams
  hipError_t ScheduleNodes();

  //! Runs one node on the assigned stream
  hipError_t RunOneNode(Node node);  //!< Node for the execution on GPU

  //! Runs all nodes from the execution graph on the assigned streams
  hipError_t RunNodes(
      int32_t base_stream = 0,                             //!< The base stream to run the graph on
      const std::vector<hip::Stream*>* streams = nullptr,  //!< Streams to run the graph
      const amd::Command::EventWaitList* parent_waitlist = nullptr  //!< Parent Graph waitlist
  );

  //! Schedules nodes into batches for optimized execution
  hipError_t ScheduleNodesIntoBatches();

  //! Find execution paths hierarchically, keeping child graphs separate.
  //! skip_topo_check: the caller has already checked this graph for cycles.
  hipError_t FindExecutionPathsHierarchical(GraphExecutionPaths& graph_paths,
                                            bool skip_topo_check = false);

  //! Find all paths from a node using an explicit DFS over a node stack, with
  //! hierarchical handling of child graphs (only child graphs recurse)
  hipError_t FindPathsDFS(Node node, std::vector<Node>& current_path,
                          std::unordered_set<unsigned int>& visited,
                          GraphExecutionPaths& graph_paths);

  //! Create segments from hierarchical execution paths
  hipError_t CreateSegmentsFromPaths(const GraphExecutionPaths& exec_paths);

  //! Resolve dependencies between segments
  void ResolveSegmentDependencies();

  //! Calculate dependency levels for segments using topological sort
  void CalculateSegmentTopoDependencyLevels();

  bool TopologicalOrder(std::vector<Node>& TopoOrder);

  void clone(Graph* newGraph, bool cloneNodes = false) const;
  Graph* clone() const;
  void GenerateDOT(std::ostream& fout, hipGraphDebugDotFlags flag) {
    fout << "subgraph cluster_" << GetID() << " {" << std::endl;
    fout << "label=\"graph_" << GetID() << "\"graph[style=\"dashed\"];\n";

    // Check if we should group nodes by segments
    bool useSegmentClustering = !segments_.empty();

    if (useSegmentClustering) {
      GenerateDOTWithSegments(fout, flag);
    } else {
      // Original node-by-node generation
      for (auto node : vertices_) {
        node->GenerateDOTNode(GetID(), fout, flag);
      }
      fout << "\n";
      for (auto& node : vertices_) {
        node->GenerateDOTNodeEdges(GetID(), fout, flag);
      }
    }

    fout << "}" << std::endl;
    for (auto node : vertices_) {
      node->GenerateDOT(fout, flag);
    }
  }

  // generate DOT with segment clustering
  void GenerateDOTWithSegments(std::ostream& fout, hipGraphDebugDotFlags flag) {
    // Generate segment clusters
    for (const auto& segment : segments_) {
      // if (segment_nodes.find(segment.id) != segment_nodes.end()) {
      fout << "subgraph cluster_segment_" << segment.id << " {" << std::endl;
      fout << "label=\"Segment " << segment.id;
      if (segment.stream_id != -1) {
        fout << "\\nStream: " << segment.stream_id;
      }
      if (segment.dependency_level != -1) {
        fout << "\\nLevel: " << segment.dependency_level;
      }
      fout << "\";" << std::endl;
      fout << "style=\"rounded,filled\";" << std::endl;
      fout << "fillcolor=\"lightblue\";" << std::endl;
      fout << "color=\"blue\";" << std::endl;
      for (auto node : segment.nodes) {
        node->GenerateDOTNode(GetID(), fout, flag);
      }
      fout << "}" << std::endl;
    }

    fout << "\n";
    // Generate all edges after all nodes are defined
    for (auto& node : vertices_) {
      node->GenerateDOTNodeEdges(GetID(), fout, flag);
    }
  }

  void* AllocateMemory(size_t size, hip::Stream* stream, void* dptr) const {
    auto ptr = mem_pool_->AllocateMemory(size, stream, dptr);
    return ptr;
  }

  void* ReserveAddress(size_t size) const {
    void* startAddress = nullptr;
    void* ptr;
    const auto& dev_info = g_devices[0]->devices()[0]->info();

    size = amd::alignUp(size, dev_info.virtualMemAllocGranularityRecommended_);
    // Single virtual alloc would reserve for all devices.
    ptr = g_devices[0]->devices()[0]->virtualAlloc(startAddress, size,
                                                   dev_info.virtualMemAllocGranularityRecommended_);
    if (ptr == nullptr) {
      LogError("Failed to reserve Virtual Address");
      return nullptr;
    }

    // Set Access to read write for all devices.
    for (size_t dev_idx = 0; dev_idx < g_devices.size(); ++dev_idx) {
      amd::Device* device = g_devices[dev_idx]->devices()[0];
      device->SetMemAccess(ptr, size, amd::Device::VmmAccess::kReadWrite);
    }

    return ptr;
  }

  void FreeAddress(void* ptr) const {
    // Single Free would free for all devices.
    g_devices[0]->devices()[0]->virtualFree(ptr);
  }

  void FreeMemory(void* dev_ptr, hip::Stream* stream) const {
    size_t offset = 0;
    auto memory = getMemoryObjectForCurrentDevice(dev_ptr, offset);
    if (memory != nullptr) {
      auto device_id = memory->getUserData().deviceId;
      // Skip event marker for non-DD path when pool frees memory
      bool kSkipEvent = !AMD_DIRECT_DISPATCH;
      if (!g_devices[device_id]->FreeMemory(memory, stream, nullptr, kSkipEvent)) {
        LogError("Memory didn't belong to any pool!");
      }
    }
  }

  bool ProbeMemory(void* dev_ptr) const {
    size_t offset = 0;
    auto memory = getMemoryObjectForCurrentDevice(dev_ptr, offset);
    if (memory != nullptr) {
      return mem_pool_->IsBusyMemory(memory);
    }
    return false;
  }

  bool IsGraphInstantiated() const { return graphInstantiated_; }

  void SetGraphInstantiated(bool graphInstantiate) { graphInstantiated_ = graphInstantiate; }

  //! returns count of unreleased memalloc nodes
  uint32_t GetMemAllocNodeCount() const { return memalloc_nodes_; }
  //! Increments the graph memory alloc node count
  void IncrementMemAllocNodeCount() { memalloc_nodes_++; }
  //! Decrements the graph memory alloc node count
  void DecrementMemAllocNodeCount() { memalloc_nodes_ -= (memalloc_nodes_ > 0); }
  //! returns device object
  hip::Device* Device() { return device_; }
  bool IsLeafNodeSyncRequired() const {
    // A single-segment graph runs entirely on the launch stream; no explicit sync needed.
    // For all multi-segment graphs we always require leaf sync: a single leaf segment
    // can still be on a different HW queue (e.g. child-graph segments dispatch on
    // streams from the parent's pool).  EnqueueSegmentedGraph skips same-stream leaves cheaply.
    return segments_.size() > 1;
  }

 protected:
  int max_streams_ = 0;  //!< Maximum number of streams used in the graph launch
  //!< Maps stream ID to the set of device IDs that use that stream.
  //!< Used to track which devices are accessed by each parallel stream
  //!< during multi-device graph execution scheduling.
  std::unordered_map<int, std::set<int>> streams_dev_ids_;
  int captureDeviceId_ = -1;
    //! Topological order of the graph doesn't include nodes embedded as part of the child graph
  std::vector<Node> topoOrder_;

  // Segment dependency structures
  struct Segment {
    int id = -1;
    int dev_id = -1;                            // Device this segment runs on (derived from first node)
    int stream_id = -1;                         // Assigned stream index within this device's stream pool
    int dependency_level = -1;                  // Topological level (0 = root, 1 = depends on root, etc.)
    std::vector<Node> nodes;
    std::vector<int> segment_ids_dependencies;  // Segments this segment depends on (within same graph)
    std::vector<int> segment_ids_edges;         // Segments that depend on this segment (within same graph)
    Node first_node = nullptr;
    Node last_node = nullptr;

    // Hierarchical child graph information
    Graph* child_graph_ptr = nullptr;           // Direct pointer to child graph for quick access

    //! First node is an uncaptured SDMA memcpy behind a leading barrier.
    bool leads_with_uncaptured_sdma = false;
    bool needs_completion_signal = false;        // True if any downstream segment is on a different stream/device, or this is a leaf

    // Most urgent declared priority across this segment's nodes.
    int declared_priority = hip::Stream::Priority::Normal;
  };

  //! Segment information for batch scheduling
  std::vector<Segment> segments_;
  //! Map of node to segment ID
  std::unordered_map<Node, int> node_to_segment_id_;
  //! Maximum dependency level in the segment graph
  int max_dependency_level_ = -1;
  //!< Map of dependency level to list of segment IDs at that level
  std::unordered_map<int, std::vector<int>> segments_per_level_;

  std::unordered_map<Node, Node> clonedNodes_;

 public:
  //! The child graph node holding this graph, or null for a standalone graph. Lets a node
  //! inside a child graph be mapped back to its ChildGraphNode without RTTI.
  ChildGraphNode* GetOwningNode() const { return owningNode_; }
  void SetOwningNode(ChildGraphNode* node) { owningNode_ = node; }
  //! True when this graph is held by a child graph node, cloned or moved.
  bool IsOwnedByNode() const { return owningNode_ != nullptr; }

  //! Set when the caller's graph was handed to a child graph node by ownership move. A graph
  //! a node cloned is owned by the node too, but the caller still owns their own object, so
  //! the destroy / instantiate / re-parent restrictions apply only to moved graphs.
  void MarkMovedIntoNode() { movedIntoNode_ = true; }
  bool IsMovedIntoNode() const { return movedIntoNode_; }

  //! True for an executable graph (GraphExecBase and derived), false for a graph being built.
  virtual bool IsExec() const { return false; }

 private:
  ChildGraphNode* owningNode_ = nullptr;
  bool movedIntoNode_ = false;
  friend class GraphExecBase;
  friend class GraphExecSegmented;
  friend class GraphExecClassic;
  std::vector<Node> vertices_;
  const Graph* pOriginalGraph_ = nullptr;
  //!< graphUserObj_.second stores refcount owned by this graph for user object,
  std::unordered_map<UserObject*, int> graphUserObj_;
  unsigned int id_;
  static std::atomic<int> nextID;
  unsigned int nextNodeID_ = 0;
  uint32_t memalloc_nodes_ = 0;  //!< Count of unreleased Memalloc nodes
  std::vector<Node> roots_;      //!< Root nodes, used in parallel launches
  std::vector<Node> leafs_;      //!< The list of leaf nodes on every parallel stream
  //!< Used as a temporary storage for the waiting nodes
  //!< to reduce the stack pressure in recursion
  std::vector<Node> wait_order_;
  std::vector<hip::Stream*> streams_;  //!< The list of streams, used in the execution
  int32_t current_id_ = 0;             //!< The current node ID in the graph execution sequence
  hip::Device* device_;                //!< HIP device object
  hip::MemoryPool* mem_pool_;          //!< Memory pool, associated with this graph
  std::unordered_set<GraphNode*> capturedNodes_;
  bool graphInstantiated_;
  uint64_t topologyVersion_ = 0;
  uint64_t originalTopologyVersion_ = 0;
  int originalGraphId_ = -1;
  uint64_t updateTopoOrderVersion_ = ~uint64_t{0};
  std::vector<Node> updateTopoOrder_;
  amd::Monitor updateTopoOrderLock_;  //!< Guards the updateTopoOrder_ cache rebuild
  amd::Monitor nodeLock_;
  //! Map of device ID to vector of streams allocated for that device during graph execution.
  //! Each device may require multiple streams to handle parallel execution of graph nodes.
  std::unordered_map<int, std::vector<hip::Stream*>> streams_dev_;

  //! Map tracking the maximum number of concurrent streams required per device for graph execution.
  //! Key: device ID, Value: maximum number of streams needed for that device
  std::unordered_map<int, int> max_streams_dev_;

  // Batch-based scheduling structures
  struct Batch {
    int id = -1;
    int stream_id = 0;
    std::vector<Node> nodes;
    std::vector<int> incoming_stream_ids;
    Node last_node = nullptr;
  };

  std::vector<Batch> batches_;
};

// Bumps Graph::topologyVersion_, which the exec-update fast path and cached topo order key off.
inline void GraphNode::AddEdgeDep(const Node& childNode) {
  AddEdge(childNode);
  childNode->AddDependency(this);
  if (parentGraph_ != nullptr) {
    parentGraph_->MarkTopologyChanged();
  }
}

inline bool GraphNode::RemoveEdgeDep(const Node& childNode) {
  // std::remove changes the end() hence saving it before hand for validation
  auto currEdgeEnd = edges_.end();
  auto it = std::remove(edges_.begin(), edges_.end(), childNode);
  if (it == currEdgeEnd) {
    // Should come here if childNode is not present in the edge list
    return false;
  }
  edges_.erase(it, edges_.end());
  childNode->RemoveDependency(this);
  if (parentGraph_ != nullptr) {
    parentGraph_->MarkTopologyChanged();
  }
  return true;
}

// ================================================================================================
// GraphExecBase — shared statics and interface for all graph-exec variants.
// GraphExecClassic (PAL/Windows) and GraphExecSegmented (Linux/ROCm) inherit from this.
class GraphExecBase : public amd::ReferenceCountedObject, public Graph {
 public:
  static std::unordered_set<GraphExecBase*> graphExecSet_;
  static std::recursive_mutex graphExecSetLock_;
  static std::recursive_mutex graphExecStreamCreateLock_;
  static std::shared_mutex graphExecTrimLock_;
  //! Held exclusively by exec updates and shared by Run(), so a refcount observed as 1 stays 1.
  std::shared_mutex execUpdateLock_;

  GraphExecBase(uint64_t flags = 0)
      : ReferenceCountedObject(), Graph(hip::getCurrentDevice()), flags_(flags) {
    std::scoped_lock lock(graphExecSetLock_);
    graphExecSet_.insert(this);
  }

  ~GraphExecBase() {
    for (auto& streams : parallel_streams_) {
      for (auto stream : streams.second) {
        if (stream != nullptr) {
          stream->finish();
          stream->vdev()->UnpinQueue();
          constexpr bool kForceDestroy = true;
          hip::Stream::Destroy(stream, kForceDestroy);
        }
      }
    }
    parallel_streams_.clear();
    std::scoped_lock lock(graphExecSetLock_);
    // Normally already erased by hipGraphExecDestroy() or ~ChildGraphNode(); kept as a backstop.
    graphExecSet_.erase(this);
  }

  //! Check executable graphs validity
  static bool isGraphExecValid(GraphExecBase* pGraphExec);

  bool IsExec() const override { return true; }

  // Completion callback for a graph launch: re-arms and returns the launch's
  // pooled signals, then drops the launch's reference on the GraphExecBase.
  static void OnLaunchComplete(cl_event event, cl_int command_exec_status, void* user_data);

  Node GetClonedNode(Node node) {
    auto it = clonedNodes_.find(node);
    return (it != clonedNodes_.end()) ? it->second : nullptr;
  }

  //! A node of this instantiated graph, paired with the exec object that owns its
  //! segment/packet state. For a top-level node that is this graphExec; for a node
  //! inside a child graph it is the child exec held by the ChildGraphNode.
  struct ResolvedExecNode {
    GraphNode* node = nullptr;
    GraphExecBase* owner = nullptr;
    explicit operator bool() const { return node != nullptr; }
  };

  //! Translate a caller-visible node handle into this exec's corresponding node,
  //! descending through child graphs. Returns an empty result if the node is not
  //! part of the graph this exec was instantiated from.
  ResolvedExecNode ResolveClonedNode(Node node);

  const std::vector<Node>& GetNodes() const { return topoOrder_; }
  uint64_t GetFlags() const { return flags_; }
  bool TopologicalOrder();

  virtual hipError_t Init() = 0;
  virtual hipError_t Run(hip::Stream* stream) = 0;
  // AQL packet update — no-op on the classic path (PAL has no AQL capture).
  virtual hipError_t UpdateAQLPacket(hip::GraphNode* node) { return hipSuccess; }
  virtual void BeginAQLPacketUpdates(bool allowKernargReuse = true) {}
  virtual void EndAQLPacketUpdates() {}
  virtual hipError_t UpdatePacketBatchesForNodeEnableDisable(hip::GraphNode* node, bool isEnabled) {
    return hipSuccess;
  }

 protected:
  uint64_t flags_ = 0;
  bool repeatLaunch_ = false;
  //! MemAlloc nodes of topoOrder_, in order. Filled by TopologicalOrder() at Init time.
  std::vector<GraphMemAllocNode*> memAllocNodes_;
  //! True when this exec contains any MemAlloc or MemFree node. Set in TopologicalOrder().
  //! Used to gate the AutoFreeOnLaunch block: skip entirely when false (no alloc/free nodes),
  //! ensuring finish() is called before memalloc_nodes_ reset when true.
  bool hasMemAllocOrFreeNodes_ = false;
  //! parallel streams per device
  std::unordered_map<int, std::vector<hip::Stream*>> parallel_streams_;
  //! Extra capture-device stream created on first cross-device launch, covering
  //! the stream slot the user's launch stream fills on same-device launches.
  //! Null until then; owned by parallel_streams_.
  hip::Stream* cross_device_stream_ = nullptr;

  //! Create parallel streams for a device
  hipError_t CreateStreams(uint32_t num_streams, int devId);
  //! Create the extra capture-device stream needed on first cross-device launch
  hipError_t EnsureCrossDeviceStream();
  //! Compute per-device stream requirements from streams_dev_ids_ mappings
  void FindStreamsReqPerDev();
  //! Update streams_ for a launch and resolve HW queue collisions.
  //! If launch_stream is null, streams_ is built from captureDeviceId_ internal streams only.
  void UpdateStreams(hip::Stream* launch_stream);
};

// ================================================================================================
// GraphExecClassic — PAL/Windows path. No segment scheduling, no AQL packet capture.
// Uses classic DFS scheduling + RunNodes for multi-stream execution.
class GraphExecClassic : public GraphExecBase {
 public:
  bool graph_dumped_ = false;
  GraphExecClassic(uint64_t flags = 0) : GraphExecBase(flags) {}
  ~GraphExecClassic() {}

  hipError_t Init() override;
  hipError_t Run(hip::Stream* launch_stream) override;
};

// ================================================================================================
// GraphExecSegmented — Linux/ROCm path. Segment scheduling, AQL packet capture, multi-stream.
class GraphExecSegmented : public GraphExecBase {
 public:
  bool graph_dumped_ = false;
  GraphExecSegmented(uint64_t flags = 0) : GraphExecBase(flags) {}

  ~GraphExecSegmented() {
    if (kernArgManager_ != nullptr) {
      kernArgManager_->release();
    }
    if (signalManager_ != nullptr) {
      signalManager_->release();
      signalManager_ = nullptr;
    }

    segmentBatches_.clear();
  }

  //! Check if this graph, or any of its child graphs, has a kernel node with a hidden heap
  bool HasHiddenHeap() const { return hasHiddenHeap_; }
  //! Graph has nodes that require hidden heap.
  void SetHiddenHeap() { hasHiddenHeap_ = true; }

  hipError_t Init() override;
  hipError_t Run(hip::Stream* stream) override;
  // Capture GPU Packets from graph commands
  hipError_t CaptureAQLPackets();
  hipError_t UpdateAQLPacket(hip::GraphNode* node) override;
  // No default: on virtuals a default binds to the static type, so callers pass the flag explicitly.
  void BeginAQLPacketUpdates(bool allowKernargReuse) override;
  void EndAQLPacketUpdates() override;
  // Handle packetBatches_ updates when nodes are enabled/disabled
  hipError_t UpdatePacketBatchesForNodeEnableDisable(hip::GraphNode* node, bool isEnabled) override;
  // Kernel arg manager is for the entire graph.
  // Child graph also shares the same kernel arg manager object. some apps have 100's of
  // child graph nodes and each child graph has only one node.
  void SetKernelArgManager(GraphKernelArgManager* kernArgManager) {
    kernArgManager_ = kernArgManager;
  }
  GraphKernelArgManager* GetKernelArgManager() { return kernArgManager_; }
  hipError_t CaptureAndFormPacketsForGraph(bool reuseKernargSlots = true);
  void GetKernelArgSizeForGraph(std::unordered_map<int, size_t>& kernArgSizeForGraph);

  //! All signal sets borrowed by the root and child graphs are collected for
  //! recycling by the root launch-completion callback.
  //! A nested child passes the root accumulate and does not enqueue one of its own:
  //! its off-stream leaves are joined by the parent segment's trailing batch.
  //! out_hw_events receives the set this call acquired, so that trailing batch can
  //! name the child's signals.
  amd::Command* EnqueueSegmentedGraph(hip::Stream* launch_stream,
                                      const std::vector<hip::Stream*>& streams,
                                      hipError_t* out_status = nullptr,
                                      std::vector<GraphLaunchSignalSet>* signal_sets = nullptr,
                                      const std::vector<void*>* parent_hw_events = nullptr,
                                      int parent_entry_hw_event_index = -1,
                                      bool sync_launch_stream_deps = true,
                                      amd::AccumulateCommand* dispatch_accumulate = nullptr,
                                      std::vector<void*>* out_hw_events = nullptr);
  hipError_t EnqueueSegment(const Segment& segment, hip::Stream* stream,
                            const std::vector<hip::Stream*>& streams,
                            std::vector<GraphLaunchSignalSet>* signal_sets,
                            amd::AccumulateCommand* accumulate,
                            const std::vector<void*>* parent_segment_hw_events = nullptr);

  //! Find the number of streams required per device for packet engine mode
  //! This method analyzes segments to determine per-device stream requirements
  hipError_t FindStreamsReqPerDevForSegments();
  //! Round-robin stream assignment: spreads parallel segments evenly per dependency level,
  //! starting child roots from inherited_exec_stream_id_ in the parent's absolute pool.
  void RoundRobinStreamAssignment();
  //! DFS stream assignment: preserves chain continuity across segment DAG branches
  void DFSStreamAssignment();
  //! Select stream assignment algorithm based on graph complexity
  void SelectStreamAssignment();
  //! Recompute each segment's needs_completion_signal flag from its current
  //! stream assignment. Called after the initial assignment and again if
  //! BuildSyncPlan's collapse pass reassigns segments to a single stream.
  void ComputeCompletionSignalFlags();
  //! Barrier-ROI heuristic: decide whether the segment graph should be collapsed
  //! onto a single stream because the cross-stream barriers multi-stream would
  //! cost outweigh the work that could actually overlap. Returns true to collapse.
  bool ShouldCollapseToSingleStream() const;
  //! Apply mode-0 collapse before packet materialization. Child graphs collapse
  //! onto their inherited absolute parent stream rather than local stream zero.
  void ApplyCollapseSelection();
  //! Get the parallel streams map for synchronization before destruction
  const std::unordered_map<int, std::vector<hip::Stream*>>& GetParallelStreams() const {
    return parallel_streams_;
  }

 protected:
  GraphKernelArgManager* kernArgManager_ = nullptr;  //!< Kernel Arg manager for graph.
  GraphSignalManager* signalManager_ = nullptr;      //!< HW event signal pool for graph launches.
  bool hasHiddenHeap_ = false;  //!< Hidden heap indicator for Kernel node
  std::unordered_set<int> hiddenHeapInitializedDevices_;

  // PacketBatch structure
  struct PacketBatch {
    // Size of one AQL packet
    static constexpr size_t kAqlPktSize = 64;
    // Size of one metadata prefetch packet (256 bytes per AQL slot)
    static constexpr size_t kMetadataPktSize = 256;

    // Main dispatch vectors - always ready for batch dispatch
    std::vector<uint8_t*> dispatchPackets;
    std::vector<const std::string*> dispatchKernelNames;
    // Parallel metadata packets (one per dispatchPacket entry, nullptr for barriers)
    std::vector<uint8_t*> dispatchMetadataPackets;

    // Cached filtered lists - built on-demand when nodes are disabled
    std::vector<uint8_t*> enabledPackets;
    std::vector<const std::string*> enabledKernelNames;

    // Pre-built flat packet buffer for fast bulk dispatch (all nodes enabled).
    // 64-byte aligned so NT copies from this buffer can use aligned SIMD loads.
    amd::AlignedVector64<uint8_t> flatPacketData;
    std::vector<uint32_t> validPacketFullHeaders;
    // Whether the flat buffer may hold format-4 packets, whose launch descriptor pointers the
    // dispatch fills in per ring slot.
    bool flatHasLaunchDescriptors = false;

    // Pre-built flat metadata buffer (kMetadataPktSize per AQL packet).
    std::vector<uint8_t> flatMetadataData;

    // Filtered flat buffer - built alongside enabledPackets when some nodes are disabled.
    // Allows the fast flat-dispatch path even in the partially-disabled case.
    amd::AlignedVector64<uint8_t> filteredFlatPacketData;
    std::vector<uint32_t> filteredValidPacketFullHeaders;
    bool filteredHasLaunchDescriptors = false;
    std::vector<uint8_t> filteredFlatMetadataData;
    bool filteredCacheValid = false;
    // Slot of each dispatchPackets entry in the filtered buffers, or kNotFiltered when its
    // node is disabled. Built by rebuildFilteredLists.
    static constexpr size_t kNotFiltered = ~size_t{0};
    std::vector<size_t> filteredIndex;

    // Node tracking
    struct NodeRange {
      size_t startIndex;    // Start index in dispatchPackets
      size_t packetCount;   // Number of packets for this node
      bool enabled;         // Node enabled state (checked during dispatch)
      bool captured;        // Whether this node was AQL-captured (false = individual execution)
    };
    std::vector<NodeRange> nodeRanges;
    std::unordered_map<GraphNode*, size_t> nodeToRangeIndex;  // O(1) lookup
    int disabledNodeCount = 0;  // Count of currently disabled nodes
    bool updatePending = false;
    // Standalone barrier reserved (at BuildSyncPlan) for the last batch of a
    // segment whose completion signal is embedded on its last kernel packet.
    // Only spliced into the *filtered* dispatch buffer by rebuildFilteredLists
    // when every node packet in this batch is disabled, so the segment can still
    // emit its completion signal instead of losing it. nullptr when unused.
    uint8_t* fallbackBarrier = nullptr;
    // Standalone single-dependency barrier reserved (at BuildSyncPlan) for a batch whose first
    // packet carries the segment's one dependency in its ext-dispatch dep_signal. Spliced in
    // front of the *filtered* dispatch buffer by rebuildFilteredLists when that first packet's
    // node is disabled, so the segment still waits on its dependency. nullptr when unused.
    uint8_t* fallbackDepBarrier = nullptr;
    // Dispatch the first packet without the AQL barrier bit. Set by BuildSyncPlan for a segment
    // queued behind an independent same-level segment on its stream that needs no wait packet:
    // it has no remaining dependency, or its first kernel carries the one dependency in its
    // ext-dispatch dep_signal. Later packets keep the barrier bit.
    bool firstPacketUnordered = false;
    // A patch_list entry whose packet is in dispatchPackets or is fallbackDepBarrier, and the
    // last known index of that packet in dispatchPackets (kNoSlot when it has none). The patch
    // functions below only touch these entries.
    struct OwnedPatch {
      size_t patch;
      size_t slot;
    };
    static constexpr size_t kNoSlot = ~size_t{0};
    std::vector<OwnedPatch> ownedPatches;
    PacketBatch() {}
    // Index in dispatchPackets of |owned|'s packet. Uses the cached slot when it still holds
    // the packet; otherwise searches the batch and re-caches. Callers handle fallbackDepBarrier,
    // which has no slot. A packet that is not in the batch is a broken patch, and the search
    // asserts.
    size_t findAndCachePacketSlot(OwnedPatch& owned, const uint8_t* packet);
    // O(1) enable/disable operations - just update state
    void setEnabled(GraphNode* node, bool enabled);
    // Rebuild cached filtered lists if cache is stale.
    // Updates flat_packet pointers in patch_list to point into filteredFlatPacketData.
    void rebuildFilteredLists(std::vector<amd::Device::HwEventPatch>& patch_list);
    // Rebuild the flat buffer from the current dispatchPackets contents.
    void rebuildFlatBuffer();
    // Restore flat_packet pointers in patch_list back to flatPacketData when
    // all nodes are re-enabled (disabledNodeCount == 0).
    void restorePatchListPointers(std::vector<amd::Device::HwEventPatch>& patch_list);
    // Point |patch| at slot |idx| of a flat packet buffer and of its index-aligned metadata
    // buffer, which ApplyHwEventPatches patches at launch.
    static void pointPatchAtSlot(amd::Device::HwEventPatch& patch,
                                 amd::AlignedVector64<uint8_t>& flatData,
                                 std::vector<uint8_t>& flatMetadata, size_t idx);
    // Append one 64-byte AQL packet to a flat buffer: copies the body, saves the
    // full_header dword, and invalidates the header. Zeroes completion_signal
    // (ApplyHwEventPatches re-patches it directly via flat_packet pointers at launch, and the
    // metadata event_id via flat_metadata).
    // Also appends the matching kMetadataPktSize metadata packet to flatMetadata,
    // keeping it index-aligned with flatData. |metadata_raw| may be nullptr, in
    // which case an invalid metadata slot is appended.
    static void appendPacketToFlatBuffer(const uint8_t* pkt_raw,
                                         const uint8_t* metadata_raw,
                                         amd::AlignedVector64<uint8_t>& flatData,
                                         std::vector<uint32_t>& fullHeaders,
                                         std::vector<uint8_t>& flatMetadata);
    // Write one packet and its metadata into existing flat-buffer slots, in the same layout
    // appendPacketToFlatBuffer produces.
    static void writePacketToFlatSlot(const uint8_t* pkt_raw, const uint8_t* metadata_raw,
                                      uint8_t* dst, uint32_t* fullHeader, uint8_t* metadataDst);
    // Rewrite flat-buffer slot |idx| in place from dispatchPackets[idx]. Requires the flat
    // buffers to already hold one slot per dispatchPackets entry.
    void rewriteFlatSlot(size_t idx);
    // Rewrite the filtered-buffer slot holding dispatchPackets[idx] in place. Requires a valid
    // filtered cache; does nothing when the packet's node is disabled.
    void rewriteFilteredSlot(size_t idx);
    // Stamp the four packet headers of a 256-byte metadata slot with
    // HSA_PACKET_TYPE_INVALID (type=1) so the CP metadata-prefetch engine skips it.
    static void invalidateMetadataSlot(uint8_t* slot);
    // Clear the barrier bit on the first saved header when firstPacketUnordered is set.
    void clearFirstBarrierBit(std::vector<uint32_t>& fullHeaders) const;
  };

  //! Structure linking packet batches to segments
  struct SegmentBatch {
    int segment_id;           // Segment this batch belongs to
    std::vector<bool> node_capture_status; // Capture status for each node in this segment
    std::vector<PacketBatch> packet_batches; // All packet batches for this segment
    bool has_uncaptured_nodes = false;  // At least one node was not AQL-captured

    SegmentBatch(int seg_id) : segment_id(seg_id) {}
  };

  //! Batches of accumulated packets and kernel names for batch dispatch optimization
  //! Map from segment ID to SegmentBatch for O(1) lookup
  std::unordered_map<int, SegmentBatch> segmentBatches_;
  //! Packet batch holding each captured node. Rebuilt by CaptureAndFormPacketsForGraph.
  std::unordered_map<GraphNode*, PacketBatch*> nodeToPacketBatch_;
  bool batchAQLPacketUpdates_ = false;
  bool reuseKernargSlots_ = false;
  std::vector<PacketBatch*> updatedPacketBatches_;

  struct SyncPlan {
    int num_segments = 0;   // total segment count (used for bounds checks)
    int num_hw_events = 0;  // HW event slots to allocate per launch (BuildSyncPlan PASS 1)
    int num_unordered_segments = 0;  // segments whose first packet drops the barrier bit

    // Dense index into segment_hw_events for each segment.
    // seg_to_hw_event[seg_id] == -1  ->  no completion signal emitted.
    // seg_to_hw_event[seg_id] >= 0  ->  index into the compact hw_events vector.
    // For a child-graph segment this is the whole-child completion signal,
    // completed by its trailing batch after the recursive child enqueue.
    std::vector<int> seg_to_hw_event;
    //! Slot for a child-graph segment's child entry signal. Allocated only when the
    //! child's needs_entry_wait_ is set (an off-stream child root must wait). This
    //! segment's leading batch completes it; the child's waits name it at launch.
    std::vector<int> seg_to_child_entry_hw_event;
    //! Trailing-batch dependency patches for a child-graph segment, indexed like
    //! segments_. Each patch's hw_event_index is a slot in the child graph's own
    //! signal set (an off-stream leaf). Applied after that set is acquired, before
    //! the trailing batch is dispatched. Empty for every other segment.
    std::vector<std::vector<amd::Device::HwEventPatch>> child_leaf_wait_patches;

    std::vector<amd::Device::HwEventPatch> patch_list;
    std::vector<uint8_t*> barrier_packets;
    std::vector<int> leaf_segment_ids;

    ~SyncPlan() {
      for (auto* p : barrier_packets) { delete[] p; }
    }
  };

  SyncPlan sync_plan_;

  void BuildSyncPlan();
  void RebuildAQLPacketBatch(PacketBatch& packetBatch);

  //! Absolute stream in the parent pool for this child graph node (-1 = root exec).
  int inherited_exec_stream_id_ = -1;
  //! Device of the parent child-node segment. Stream ids are per device, so a segment
  //! is on the inherited stream only if both match.
  int inherited_exec_dev_id_ = -1;
  //! A level-0 segment runs off inherited_exec_stream_id_ and waits on the immediate
  //! parent's child entry signal (HwEventPatch::kExternalHwEvent). False when every
  //! level-0 segment already runs on that stream and in-order queue order is enough.
  bool needs_entry_wait_ = false;
};


//! A graph node that runs a nested graph.
//!
//! The node holds its child graph instead of being one, and owns it. hipGraphAddNode can create
//! it with ownership clone (the node holds a private copy of the caller's graph) or move (the
//! node takes the caller's graph object itself and destroys it with the parent).
//!  - A node in a graph that is being built (at any nesting depth, including nodes copied by
//!    hipGraphClone) holds a plain Graph; childExec_ is null.
//!  - A node in an executable graph (at any nesting depth) holds a GraphExecSegmented, also
//!    pointed to by childExec_. That object is both the child's topology and its execution
//!    state (segments, streams, packet batches), so the parent exec uses GetChildGraph()
//!    directly as the child's exec (e.g. segment.child_graph_ptr).
//! Graph::clone picks the form from the destination graph, so childExec_ != nullptr exactly
//! when the node belongs to an exec.
class ChildGraphNode : public GraphNode {
 protected:
  //! Copies rhs. The child is cloned into a new GraphExecSegmented when forExec is set,
  //! otherwise into a plain Graph.
  ChildGraphNode(const ChildGraphNode& rhs, bool forExec) : GraphNode(rhs) {
    if (forExec) {
      childExec_ = new GraphExecSegmented();
      rhs.childGraph_->clone(childExec_, /*cloneNodes=*/true);
      childGraph_ = childExec_;
    } else {
      childGraph_ = rhs.childGraph_->clone();
    }
    childGraph_->SetOwningNode(this);
    graphCaptureStatus_ = rhs.graphCaptureStatus_;
  }

 public:
  enum class Ownership { kClone, kMove };

  //! kMove takes g itself and cannot be undone: the caller must check that the node can be
  //! added (see hipGraphAddNode) before constructing it.
  ChildGraphNode(Graph* g, Ownership ownership = Ownership::kClone)
      : GraphNode(hipGraphNodeTypeGraph, "solid", "rectangle") {
    if (ownership == Ownership::kMove) {
      childGraph_ = g;
      childGraph_->MarkMovedIntoNode();
    } else {
      childGraph_ = g->clone();
    }
    childGraph_->SetOwningNode(this);
    graphCaptureStatus_ = false;
  }

  ~ChildGraphNode() {
    // A child graph node stores an owning reference to its completion command. Each launch releases
    // the previous launch's stored command, but the final launch's command is only released here.
    for (auto command : commands_) {
      command->release();
    }
    commands_.clear();
    if (childExec_ != nullptr) {
      // hipDeviceGraphMemTrim may hold a reference on the child exec, so drop the ownership
      // reference like hipGraphExecDestroy() does instead of deleting it.
      childExec_->SetOwningNode(nullptr);
      {
        std::scoped_lock lock(GraphExecBase::graphExecSetLock_);
        GraphExecBase::graphExecSet_.erase(childExec_);
      }
      childExec_->release();
    } else {
      delete childGraph_;  // Includes a graph the caller moved into this node.
    }
  }

  // Copies must go through clone() / CloneForExec() so the child is cloned, not shared.
  ChildGraphNode(const ChildGraphNode&) = delete;
  ChildGraphNode& operator=(const ChildGraphNode&) = delete;

  //! Copy for a graph being built: the child stays a plain Graph.
  GraphNode* clone() const override { return new ChildGraphNode(*this, /*forExec=*/false); }

  //! Copy for an executable graph: the child becomes a GraphExecSegmented.
  GraphNode* CloneForExec() const { return new ChildGraphNode(*this, /*forExec=*/true); }

  //! The child graph. For a node of an executable graph this is also the child's exec.
  Graph* GetChildGraph() override { return childGraph_; }

  //! The child's exec state. Null unless this node belongs to an executable graph.
  GraphExecSegmented* GetChildExec() const { return childExec_; }

  void SetGraphCaptureStatus(bool status) { graphCaptureStatus_ = status; }

  bool GetGraphCaptureStatus() { return graphCaptureStatus_; }

  bool GraphCaptureEnabled() override { return graphCaptureStatus_; }

  void SetStream(hip::Stream* stream) override { stream_ = stream; }

  bool TopologicalOrder(std::vector<Node>& TopoOrder) override {
    return childGraph_->TopologicalOrder(TopoOrder);
  }

  hipError_t EnqueueCommands(hip::Stream* stream) override;

  hipError_t SetParams(const Graph* childGraph) {
    if (!HasSameTopology(childGraph)) {
      return hipErrorInvalidValue;
    }
    return SetParamsInternal(childGraph, false);
  }

  hipError_t SetParams(GraphNode* node) override {
    const ChildGraphNode* childGraphNode = static_cast<ChildGraphNode const*>(node);
    return SetParamsInternal(childGraphNode->childGraph_, parentAllowsKernargReuse_);
  }

  //! Set by the parent exec's BeginAQLPacketUpdates with its kernarg-reuse decision.
  void SetParentKernargReuse(bool allow) { parentAllowsKernargReuse_ = allow; }

  bool HasSameTopology(const Graph* childGraph) const {
    const std::vector<Node>& newNodes = childGraph->GetNodes();
    const std::vector<Node>& oldNodes = childGraph_->GetNodes();
    if (newNodes.size() != oldNodes.size()) {
      return false;
    }

    std::unordered_map<Node, Node> nodeMap;
    nodeMap.reserve(newNodes.size());
    for (size_t i = 0; i < newNodes.size(); ++i) {
      if (oldNodes[i]->GetType() != newNodes[i]->GetType()) {
        return false;
      }
      if (oldNodes[i]->GetType() == hipGraphNodeTypeMemcpy &&
          oldNodes[i]->GetMemcpyNodeKind() != newNodes[i]->GetMemcpyNodeKind()) {
        return false;
      }
      if (!oldNodes[i]->HasSameTopology(newNodes[i])) {
        return false;
      }
      nodeMap.emplace(newNodes[i], oldNodes[i]);
    }

    for (size_t i = 0; i < newNodes.size(); ++i) {
      if (!HasMatchingDependencies(oldNodes[i]->GetDependencies(), newNodes[i]->GetDependencies(),
                                   nodeMap)) {
        return false;
      }
    }
    return true;
  }

  bool HasSameTopology(const GraphNode* node) const override {
    const ChildGraphNode* childGraphNode = static_cast<const ChildGraphNode*>(node);
    return HasSameTopology(childGraphNode->childGraph_);
  }

  virtual std::string GetLabel(hipGraphDebugDotFlags flag) override {
    return std::to_string(GraphNode::GetID()) + "\n" + "graph_" +
        std::to_string(childGraph_->GetID());
  }

  virtual void GenerateDOT(std::ostream& fout, hipGraphDebugDotFlags flag) override {
    childGraph_->GenerateDOT(fout, flag);
  }

 private:
  hipError_t SetParamsInternal(const Graph* childGraph, bool allowKernargReuse);

  bool graphCaptureStatus_;
  Graph* childGraph_ = nullptr;              //!< Owned; see the class comment.
  GraphExecSegmented* childExec_ = nullptr;  //!< == childGraph_ in an exec, else null.
  bool parentAllowsKernargReuse_ = false;
};

class GraphKernelNode : public GraphNode {
  hipKernelNodeParams kernelParams_{};  //!< Kernel node parameters
  unsigned int numParams_ = 0;          //!< No. of kernel params as part of signature
  //! Each attribute has its own slot; independent of each other.
  hipAccessPolicyWindow accessPolicyWindow_;  //!< hipKernelNodeAttributeAccessPolicyWindow
  int cooperative_;                           //!< hipKernelNodeAttributeCooperative
  int priority_;                              //!< hipLaunchAttributePriority
  ihipExtKernelEvents kernelEvents_;   //!< Events for Ext launch kernel
  bool hasHiddenHeap_ = false;         //!< Kernel has hidden heap(device side allocation)
  int coopKernel_;                     //!< Launch cooperative kernel
  int globalWorkSizeX_remainder_;
  int globalWorkSizeY_remainder_;
  int globalWorkSizeZ_remainder_;
  dim3 clusterDim_;                    //!< Cluster dimensions for cluster launch
  bool clusterDimsSpecified_ = false;  //!< Cluster dimensions were explicitly supplied
  uint32_t launchFlags_;               //!< Ext launch flags (e.g. hipExtAnyOrderLaunch)
  amd::DynDataPrefetchConfig dynDataPrefetchConfig_;  //!< Dynamic data prefetch (stream capture)
  hipFunction_t resolvedFunc_ = nullptr;  //!< Cached resolved function to avoid redundant lookups
  hipError_t paramCopyStatus_ = hipSuccess;
  bool paramsValidated_ = false;
  std::vector<uint8_t> paramsStorage_;

 protected:
  // Copy Constructor. This is protected to prevent accidental copies causing unexpected behaviors.
  GraphKernelNode(const GraphKernelNode& rhs) : GraphNode(rhs) {
    kernelParams_ = rhs.kernelParams_;
    kernelEvents_ = rhs.kernelEvents_;
    coopKernel_ = rhs.coopKernel_;
    globalWorkSizeX_remainder_ = rhs.globalWorkSizeX_remainder_;
    globalWorkSizeY_remainder_ = rhs.globalWorkSizeY_remainder_;
    globalWorkSizeZ_remainder_ = rhs.globalWorkSizeZ_remainder_;
    clusterDim_ = rhs.clusterDim_;
    clusterDimsSpecified_ = rhs.clusterDimsSpecified_;
    launchFlags_ = rhs.launchFlags_;
    dynDataPrefetchConfig_ = rhs.dynDataPrefetchConfig_;
    hipError_t status = copyParams(&rhs.kernelParams_);
    paramCopyStatus_ = status;
    if (status != hipSuccess) {
      freeParams();
      kernelParams_ = {};
      ClPrint(amd::LOG_ERROR, amd::LOG_CODE, "[hipGraph] Failed to allocate memory to copy params");
    }
    ResetAttrs();
    status = CopyAttr(&rhs);
    if (status != hipSuccess) {
      ClPrint(amd::LOG_ERROR, amd::LOG_CODE, "[hipGraph] Failed to during copy attrs");
    }
  }

  //! Put every attribute slot back in its "never written" state.
  void ResetAttrs() {
    memset(&accessPolicyWindow_, 0, sizeof(accessPolicyWindow_));
    cooperative_ = 0;
    priority_ = hip::Stream::Priority::Normal;
  }

 public:
  bool HasHiddenHeap() const { return hasHiddenHeap_; }

  void PrintAttributes(std::ostream& out, hipGraphDebugDotFlags flag) override {
    out << "[";
    out << "style";
    out << "=\"";
    out << style_;
    (flag == hipGraphDebugDotFlagsKernelNodeParams ||
     flag == hipGraphDebugDotFlagsKernelNodeAttributes)
        ? out << "\n"
        : out << "\"";
    out << "shape";
    out << "=\"";
    out << GetShape(flag);
    out << "\"";
    out << "label";
    out << "=\"";
    out << GetLabel(flag);
    if (DEBUG_HIP_GRAPH_DOT_PRINT) {
      if (DEBUG_HIP_GRAPH_DOT_PRINT >= 2) {
        out << "\nStreamId:" << stream_id_;
        out << "\nHW Queue:" << hw_queue_id_;
      }
      if (segment_id_ == -1) {
        out << "\nStreamId:" << stream_id_;
      }
      out << "\nSignalIsRequired: " << ((signal_is_required_) ? "true" : "false");
      out << "\nDeviceId:" << dev_id_;
    }
    out << "\"";
    out << "];";
  }

  virtual std::string GetLabel(hipGraphDebugDotFlags flag) override {
    hipFunction_t func = resolvedFunc_ ? resolvedFunc_ : getFunc(kernelParams_, dev_id_);
    amd::Kernel* kernel = hip::asKernel(func);
    std::string demangledName;
    if (capturedKernelName_ != nullptr) {
      demangledName = *capturedKernelName_;
    } else {
      amd::Os::CxaDemangle(kernel->name(), &demangledName);
    }
    static constexpr size_t kMaxKernelNameLen = 256;
    if (demangledName.size() > kMaxKernelNameLen) {
      demangledName.resize(kMaxKernelNameLen);
      demangledName += "...";
    }
    std::string label;
    char buffer[4096];
    if (flag == hipGraphDebugDotFlagsVerbose) {
      sprintf(buffer,
              "{\n%s\n| {ID | %d | %s\\<\\<\\<(%u,%u,%u),(%u,%u,%u),(%u,%u,%u),%u\\>\\>\\>}\n| {{node "
              "handle | func handle} | {%p | %p}}\n| {accessPolicyWindow | {base_ptr | num_bytes | "
              "hitRatio | hitProp | missProp} | {%p | %zu | %f | %d | %d}}\n| {cooperative | "
              "%u}\n| {priority | %d}\n}",
              label_, GetID(), demangledName.c_str(), kernelParams_.gridDim.x,
              kernelParams_.gridDim.y, kernelParams_.gridDim.z, kernelParams_.blockDim.x,
              kernelParams_.blockDim.y, kernelParams_.blockDim.z,
              globalWorkSizeX_remainder_, globalWorkSizeY_remainder_, globalWorkSizeZ_remainder_,
              kernelParams_.sharedMemBytes, this, kernelParams_.func,
              accessPolicyWindow_.base_ptr, accessPolicyWindow_.num_bytes,
              accessPolicyWindow_.hitRatio, accessPolicyWindow_.hitProp,
              accessPolicyWindow_.missProp, cooperative_, priority_);
      label = buffer;
    } else if (flag == hipGraphDebugDotFlagsKernelNodeAttributes) {
      sprintf(buffer,
              "{\n%s\n| {ID | %d | %s}\n"
              "| {accessPolicyWindow | {base_ptr | num_bytes | "
              "hitRatio | hitProp | missProp} |\n| {%p | %zu | %f | %d | %d}}\n| {cooperative | "
              "%u}\n| {priority | %d}\n}",
              label_, GetID(), demangledName.c_str(), accessPolicyWindow_.base_ptr,
              accessPolicyWindow_.num_bytes, accessPolicyWindow_.hitRatio,
              accessPolicyWindow_.hitProp, accessPolicyWindow_.missProp, cooperative_, priority_);
      label = buffer;
    }
    else if (flag == hipGraphDebugDotFlagsKernelNodeParams) {
      sprintf(buffer, "%d\n%s\n\\<\\<\\<(%u,%u,%u),(%u,%u,%u),(%u,%u,%u),%u\\>\\>\\>",
              GetID(), demangledName.c_str(), kernelParams_.gridDim.x,
              kernelParams_.gridDim.y, kernelParams_.gridDim.z,
              kernelParams_.blockDim.x, kernelParams_.blockDim.y, kernelParams_.blockDim.z,
              globalWorkSizeX_remainder_, globalWorkSizeY_remainder_, globalWorkSizeZ_remainder_,
              kernelParams_.sharedMemBytes);
      label = buffer;
    } else {
      label = std::to_string(GetID()) + "\n" + demangledName + "\n";
    }
    return label;
  }

  const char* GetShape(hipGraphDebugDotFlags flag) override {
    if (flag == hipGraphDebugDotFlagsKernelNodeParams || flag == hipGraphDebugDotFlagsVerbose) {
      return "record";
    } else {
      return shape_;
    }
  }

  static hipFunction_t getFunc(const hipKernelNodeParams& params, unsigned int device) {
    hipFunction_t func = nullptr;
    hipError_t status = PlatformState::Instance().StatCO().GetFunc(&func, params.func, device);
    if (status == hipErrorInvalidSymbol) {
      // capturehipExtModuleLaunchKernel() mixes host function with hipFunction_t, so we convert
      // here. If it's wrong, later functions will fail
      func = static_cast<hipFunction_t>(params.func);
    } else if (status != hipSuccess) {
      ClPrint(amd::LOG_ERROR, amd::LOG_CODE, "[hipGraph] getStatFunc() failed with err %d", status);
    }
    return func;
  }

  hipError_t copyParams(const hipKernelNodeParams* pNodeParams) {
    hipFunction_t func = getFunc(*pNodeParams, dev_id_);
    if (!func) {
      return hipErrorInvalidDeviceFunction;
    }

    amd::Kernel* kernel = hip::asKernel(func);
    size_t newKernargSegmentByteSize = kernargSegmentByteSize_;
    size_t newKernargSegmentAlignment = kernargSegmentAlignment_;
    size_t newAlignedKernArgSize = alignedKernArgSize_;
    if (parentGraph_ != nullptr) {
      auto device = g_devices[dev_id_]->devices()[0];
      device::Kernel* devKernel = const_cast<device::Kernel*>(kernel->getDeviceKernel(*device));
      newKernargSegmentByteSize = devKernel->KernargSegmentByteSize();
      newKernargSegmentAlignment = devKernel->KernargSegmentAlignment();
      newAlignedKernArgSize =
          amd::alignUp(devKernel->KernargSegmentByteSize(), devKernel->KernargSegmentAlignment());
    }

    const amd::KernelSignature& signature = kernel->signature();
    const uint32_t newNumParams = signature.numParameters();
    bool newHasHiddenHeap = false;
    for (uint32_t i = signature.numParameters(); i < signature.numParametersAll(); ++i) {
      if (signature.at(i).info_.oclObject_ == amd::KernelParameterDescriptor::HiddenHeap) {
        newHasHiddenHeap = true;
      }
    }

    hipKernelNodeParams newKernelParams = *pNodeParams;
    const size_t maxStorageSize = paramsStorage_.max_size();

    // Allocate/assign memory if params are passed part of 'kernelParams'
    if (pNodeParams->kernelParams != nullptr) {
      // Payloads keep max_align_t alignment because consumers do typed loads from them.
      constexpr size_t kParamAlignment = alignof(std::max_align_t);
      size_t paramsSize = newNumParams * sizeof(void*);
      for (uint32_t i = 0; i < newNumParams; ++i) {
        const size_t padding = amd::alignUp(paramsSize, kParamAlignment) - paramsSize;
        const size_t paramSize = signature.at(i).size_;
        if (padding > maxStorageSize - paramsSize ||
            paramSize > maxStorageSize - paramsSize - padding) {
          return hipErrorOutOfMemory;
        }
        paramsSize += padding + paramSize;
      }
      try {
        paramsStorage_.resize(std::max(paramsSize, sizeof(void*)));
      } catch (const std::exception&) {
        return hipErrorOutOfMemory;
      }
      newKernelParams.kernelParams = reinterpret_cast<void**>(paramsStorage_.data());

      size_t offset = newNumParams * sizeof(void*);
      for (uint32_t i = 0; i < newNumParams; ++i) {
        const amd::KernelParameterDescriptor& desc = signature.at(i);
        offset = amd::alignUp(offset, kParamAlignment);
        newKernelParams.kernelParams[i] = paramsStorage_.data() + offset;
        ::memcpy(newKernelParams.kernelParams[i], pNodeParams->kernelParams[i], desc.size_);
        offset += desc.size_;
      }
    }

    // Allocate/assign memory if params are passed as part of 'extra'
    else if (pNodeParams->extra != nullptr) {
      // 'extra' is a struct that contains the following info: {
      // HIP_LAUNCH_PARAM_BUFFER_POINTER, kernargs,
      // HIP_LAUNCH_PARAM_BUFFER_SIZE, &kernargs_size,
      // HIP_LAUNCH_PARAM_END }
      constexpr unsigned int numExtra = 5;
      constexpr size_t storageOffset = numExtra * sizeof(void*) + sizeof(size_t);
      if (pNodeParams->extra[0] != HIP_LAUNCH_PARAM_BUFFER_POINTER ||
          pNodeParams->extra[2] != HIP_LAUNCH_PARAM_BUFFER_SIZE ||
          pNodeParams->extra[3] == nullptr || pNodeParams->extra[4] != HIP_LAUNCH_PARAM_END) {
        return hipErrorInvalidValue;
      }
      const size_t kernargs_size = *static_cast<size_t*>(pNodeParams->extra[3]);
      if ((kernargs_size > 0 && pNodeParams->extra[1] == nullptr) ||
          kernargs_size > maxStorageSize - storageOffset) {
        return hipErrorInvalidValue;
      }
      try {
        paramsStorage_.resize(storageOffset + kernargs_size);
      } catch (const std::exception&) {
        return hipErrorOutOfMemory;
      }
      newKernelParams.extra = reinterpret_cast<void**>(paramsStorage_.data());
      newKernelParams.extra[0] = pNodeParams->extra[0];
      newKernelParams.extra[1] = paramsStorage_.data() + storageOffset;
      newKernelParams.extra[2] = pNodeParams->extra[2];
      newKernelParams.extra[3] = paramsStorage_.data() + numExtra * sizeof(void*);
      *static_cast<size_t*>(newKernelParams.extra[3]) = kernargs_size;
      if (kernargs_size > 0) {
        ::memcpy(newKernelParams.extra[1], pNodeParams->extra[1], kernargs_size);
      }
      newKernelParams.extra[4] = pNodeParams->extra[4];
    } else {
      paramsStorage_.clear();
    }

    kernelParams_ = newKernelParams;
    numParams_ = newNumParams;
    hasHiddenHeap_ = newHasHiddenHeap;
    resolvedFunc_ = func;
    kernargSegmentByteSize_ = newKernargSegmentByteSize;
    kernargSegmentAlignment_ = newKernargSegmentAlignment;
    alignedKernArgSize_ = newAlignedKernArgSize;
    return hipSuccess;
  }

  GraphKernelNode(const hipKernelNodeParams* pNodeParams, const ihipExtKernelEvents* pEvents,
                  int coopKernel = 0,
                  int globalWorkSizeX_remainder = 0,
                  int globalWorkSizeY_remainder = 0,
                  int globalWorkSizeZ_remainder = 0,
                  dim3 clusterDim = {1, 1, 1},
                  bool clusterDimsSpecified = false,
                  uint32_t launchFlags = 0)
      : GraphNode(hipGraphNodeTypeKernel, "bold", "octagon", "KERNEL") {
    kernelEvents_ = {0};
    if (pEvents != nullptr) {
      kernelEvents_ = *pEvents;
    }
    paramCopyStatus_ = copyParams(pNodeParams);
    if (paramCopyStatus_ != hipSuccess) {
      ClPrint(amd::LOG_ERROR, amd::LOG_CODE, "[hipGraph] Failed to copy params");
    }
    ResetAttrs();
    hasHiddenHeap_ = false;
    coopKernel_ = coopKernel;
    globalWorkSizeX_remainder_ = globalWorkSizeX_remainder;
    globalWorkSizeY_remainder_ = globalWorkSizeY_remainder;
    globalWorkSizeZ_remainder_ = globalWorkSizeZ_remainder;
    clusterDim_ = clusterDim;
    clusterDimsSpecified_ = clusterDimsSpecified;
    launchFlags_ = launchFlags;
  }

  ~GraphKernelNode() { freeParams(); }

  hipError_t GetParamCopyStatus() const { return paramCopyStatus_; }

  void freeParams() {
    kernelParams_.kernelParams = nullptr;
    kernelParams_.extra = nullptr;
    paramsStorage_.clear();
  }

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphKernelNode& operator=(const GraphKernelNode&) = delete;

  GraphNode* clone() const override { return new GraphKernelNode(*this); }

  // Total threads this launch would dispatch (grid blocks * threads per block).
  // Used as a static, instantiate-time work proxy by the single-stream gate.
  size_t GetLaunchThreadCount() const {
    const dim3& g = kernelParams_.gridDim;
    const dim3& b = kernelParams_.blockDim;
    return static_cast<size_t>(g.x) * g.y * g.z * static_cast<size_t>(b.x) * b.y * b.z;
  }

  bool HasSameParams(const GraphNode* node) const override {
    const GraphKernelNode* other = static_cast<const GraphKernelNode*>(node);
    const hipKernelNodeParams& lhs = kernelParams_;
    const hipKernelNodeParams& rhs = other->kernelParams_;
    if (lhs.func != rhs.func || lhs.gridDim.x != rhs.gridDim.x || lhs.gridDim.y != rhs.gridDim.y ||
        lhs.gridDim.z != rhs.gridDim.z || lhs.blockDim.x != rhs.blockDim.x ||
        lhs.blockDim.y != rhs.blockDim.y || lhs.blockDim.z != rhs.blockDim.z ||
        lhs.sharedMemBytes != rhs.sharedMemBytes || numParams_ != other->numParams_ ||
        coopKernel_ != other->coopKernel_ ||
        globalWorkSizeX_remainder_ != other->globalWorkSizeX_remainder_ ||
        globalWorkSizeY_remainder_ != other->globalWorkSizeY_remainder_ ||
        globalWorkSizeZ_remainder_ != other->globalWorkSizeZ_remainder_ ||
        clusterDim_.x != other->clusterDim_.x || clusterDim_.y != other->clusterDim_.y ||
        clusterDim_.z != other->clusterDim_.z ||
        clusterDimsSpecified_ != other->clusterDimsSpecified_ ||
        launchFlags_ != other->launchFlags_ ||
        !SameDynDataPrefetchConfig(dynDataPrefetchConfig_, other->dynDataPrefetchConfig_) ||
        std::memcmp(&accessPolicyWindow_, &other->accessPolicyWindow_, sizeof(accessPolicyWindow_)) != 0 ||
        cooperative_ != other->cooperative_ ||
        priority_ != other->priority_ ||
        std::memcmp(&kernelEvents_, &other->kernelEvents_, sizeof(kernelEvents_)) != 0) {
      return false;
    }

    if ((lhs.kernelParams == nullptr) != (rhs.kernelParams == nullptr) ||
        (lhs.extra == nullptr) != (rhs.extra == nullptr)) {
      return false;
    }
    if (lhs.kernelParams != nullptr) {
      hipFunction_t func = resolvedFunc_ ? resolvedFunc_ : getFunc(lhs, dev_id_);
      if (func == nullptr) {
        return false;
      }
      const amd::KernelSignature& signature = hip::asKernel(func)->signature();
      for (uint32_t i = 0; i < numParams_; ++i) {
        if (lhs.kernelParams[i] == nullptr || rhs.kernelParams[i] == nullptr ||
            std::memcmp(lhs.kernelParams[i], rhs.kernelParams[i], signature.at(i).size_) != 0) {
          return false;
        }
      }
    } else if (lhs.extra != nullptr) {
      if (lhs.extra[0] != rhs.extra[0] || lhs.extra[2] != rhs.extra[2] ||
          lhs.extra[4] != rhs.extra[4] || lhs.extra[1] == nullptr || rhs.extra[1] == nullptr ||
          lhs.extra[3] == nullptr || rhs.extra[3] == nullptr) {
        return false;
      }
      const size_t lhsSize = *static_cast<const size_t*>(lhs.extra[3]);
      const size_t rhsSize = *static_cast<const size_t*>(rhs.extra[3]);
      if (lhsSize != rhsSize || std::memcmp(lhs.extra[1], rhs.extra[1], lhsSize) != 0) {
        return false;
      }
    }
    return true;
  }

  int GetDeclaredPriority() const { return priority_; }

  void SetCapturedPriority(int priority) override {
    priority_ = std::clamp(priority, static_cast<int>(hip::Stream::Priority::High),
                           static_cast<int>(hip::Stream::Priority::Low));
  }

  hipError_t CreateCommand(hip::Stream* stream) override {
    // Clear commands_ first, even if node is disabled
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    if (!isEnabled_) {
      return hipSuccess;
    }
    hipFunction_t func = resolvedFunc_;
    if (!func) {
      func = getFunc(kernelParams_, dev_id_);
      if (!func) {
        return hipErrorInvalidDeviceFunction;
      }
      resolvedFunc_ = func;
    }
    if (!paramsValidated_) {
      status = validateKernelParams(&kernelParams_, func, dev_id_, clusterDim_);
      if (hipSuccess != status) {
        return status;
      }
      paramsValidated_ = true;
    }
    commands_.reserve(1);
    amd::Command* command;
    // Honor ext launch flags captured at graph-build time (e.g. hipExtAnyOrderLaunch).
    uint32_t flags = launchFlags_;

    const amd::Device* device = g_devices[dev_id_]->devices()[0];
    amd::HIPLaunchParams launch_params(kernelParams_.gridDim.x, kernelParams_.gridDim.y,
                                       kernelParams_.gridDim.z, kernelParams_.blockDim.x,
                                       kernelParams_.blockDim.y, kernelParams_.blockDim.z,
                                       kernelParams_.sharedMemBytes, *device, globalWorkSizeX_remainder_,
                                       globalWorkSizeY_remainder_, globalWorkSizeZ_remainder_,
                                       clusterDim_.x, clusterDim_.y, clusterDim_.z);

    status = ihipLaunchKernelCommand(
        command, func, launch_params, stream, kernelParams_.kernelParams, kernelParams_.extra,
        kernelEvents_.startEvent_, kernelEvents_.stopEvent_, flags, coopKernel_, 0, 0, 0, 0, 0);
    if (status != hipSuccess) {
      return status;
    }
    if (dynDataPrefetchConfig_.isEnabled()) {
      static_cast<amd::NDRangeKernelCommand*>(command)->setDynDataPrefetchConfig(
          dynDataPrefetchConfig_);
    }
    if (signal_is_required_) {
      // Optimize the barriers by adding a signal into the dispatch packet directly
      command->RequireSignal();
    }
    commands_.emplace_back(command);
    return status;
  }

  void GetParams(hipKernelNodeParams* params) { *params = kernelParams_; }

  //! Dynamic data prefetch regions of a captured hipLaunchKernelExC launch.
  void SetDynDataPrefetchConfig(const amd::DynDataPrefetchConfig& cfg) {
    dynDataPrefetchConfig_ = cfg;
  }

  static bool SameDynDataPrefetchConfig(const amd::DynDataPrefetchConfig& a,
                                        const amd::DynDataPrefetchConfig& b) {
    if (a.numRegions != b.numRegions || a.hints != b.hints) {
      return false;
    }
    for (uint32_t i = 0; i < a.numRegions && i < amd::kDynDataPrefetchMaxRegions; ++i) {
      if (a.regions[i].baseAddress != b.regions[i].baseAddress ||
          a.regions[i].burstSize != b.regions[i].burstSize ||
          a.regions[i].numBursts != b.regions[i].numBursts ||
          a.regions[i].stride != b.regions[i].stride) {
        return false;
      }
    }
    return true;
  }

  hipError_t SetParams(const hipKernelNodeParams* params) {
    return SetParams(params, clusterDim_, clusterDimsSpecified_);
  }

  hipError_t SetParams(const hipKernelNodeParams* params, dim3 clusterDim,
                       bool clusterDimsSpecified) {
    // Update device ID since new params may require validation for the current device.
    dev_id_ = ihipGetDevice();
    hipFunction_t func = getFunc(*params, dev_id_);
    if (!func) {
      return hipErrorInvalidDeviceFunction;
    }

    dim3 resolvedClusterDim = clusterDimsSpecified ? clusterDim : dim3{0, 0, 0};
    hipError_t status =
        ihipResolveGraphClusterDimensions(func, dev_id_, params->gridDim, &resolvedClusterDim);
    if (status != hipSuccess) {
      return status;
    }

    // updates kernel params
    status = validateKernelParams(params, func, dev_id_, resolvedClusterDim);
    if (hipSuccess != status) {
      ClPrint(amd::LOG_ERROR, amd::LOG_CODE, "[hipGraph] Failed to validateKernelParams");
      return status;
    }
    if ((kernelParams_.kernelParams && kernelParams_.kernelParams == params->kernelParams) ||
        (kernelParams_.extra && kernelParams_.extra == params->extra)) {
      // params is copied from kernelParams_ and then updated, so just copy it back
      kernelParams_ = *params;
      resolvedFunc_ = func;
      paramsValidated_ = true;
      clusterDim_ = resolvedClusterDim;
      clusterDimsSpecified_ = clusterDimsSpecified;
      return status;
    }
    status = copyParams(params);
    paramCopyStatus_ = status;
    if (status != hipSuccess) {
      ClPrint(amd::LOG_ERROR, amd::LOG_CODE, "[hipGraph] Failed to set params");
    } else {
      paramsValidated_ = true;
      clusterDim_ = resolvedClusterDim;
      clusterDimsSpecified_ = clusterDimsSpecified;
    }
    return status;
  }

  hipError_t SetAttrParams(hipKernelNodeAttrID attr, const hipKernelNodeAttrValue* params) {
    hipDeviceProp_t prop = {};
    // Update device ID since new params may require validation for the current device.
    dev_id_ = ihipGetDevice();
    hipError_t status = ihipGetDeviceProperties(&prop, dev_id_);
    if (hipSuccess != status) {
      return status;
    }
    int accessPolicyMaxWindowSize = prop.accessPolicyMaxWindowSize;
    // updates kernel attr params
    if (attr == hipKernelNodeAttributeAccessPolicyWindow) {
      if (params->accessPolicyWindow.hitRatio > 1 || params->accessPolicyWindow.hitRatio < 0) {
        return hipErrorInvalidValue;
      }

      if (params->accessPolicyWindow.missProp == hipAccessPropertyPersisting) {
        return hipErrorInvalidValue;
      }
      if (params->accessPolicyWindow.num_bytes > 0 && params->accessPolicyWindow.hitRatio == 0) {
        return hipErrorInvalidValue;
      }

      // need to check against accessPolicyMaxWindowSize from device
      // accessPolicyMaxWindowSize not implemented on the device side yet
      if (params->accessPolicyWindow.num_bytes > static_cast<size_t>(accessPolicyMaxWindowSize)) {
        return hipErrorInvalidValue;
      }

      accessPolicyWindow_.base_ptr = params->accessPolicyWindow.base_ptr;
      accessPolicyWindow_.hitProp = params->accessPolicyWindow.hitProp;
      accessPolicyWindow_.hitRatio = params->accessPolicyWindow.hitRatio;
      accessPolicyWindow_.missProp = params->accessPolicyWindow.missProp;
      accessPolicyWindow_.num_bytes = params->accessPolicyWindow.num_bytes;
    } else if (attr == hipKernelNodeAttributeCooperative) {
      cooperative_ = params->cooperative;
    } else if (attr == hipLaunchAttributePriority) {
      // Priority::High is the numerically smallest value and Priority::Low the
      // largest, so the valid range is [High, Low] and not [Low, High].
      if (params->priority < hip::Stream::Priority::High ||
          params->priority > hip::Stream::Priority::Low) {
        return hipErrorInvalidValue;
      }
      priority_ = params->priority;
    } else if (attr == hipLaunchAttributeClusterDimension) {
      dim3 clusterDim = {params->clusterDim.x, params->clusterDim.y, params->clusterDim.z};
      if (clusterDim.x == 0 || clusterDim.y == 0 || clusterDim.z == 0) {
        return hipErrorInvalidConfiguration;
      }
      hipFunction_t func = resolvedFunc_ ? resolvedFunc_ : getFunc(kernelParams_, dev_id_);
      if (hipError_t status =
              ihipResolveGraphClusterDimensions(func, dev_id_, kernelParams_.gridDim, &clusterDim);
          status != hipSuccess) {
        return status;
      }
      const amd::Device* device = g_devices[dev_id_]->devices()[0];
      amd::HIPLaunchParams launch_params(kernelParams_.gridDim.x, kernelParams_.gridDim.y,
                                         kernelParams_.gridDim.z, kernelParams_.blockDim.x,
                                         kernelParams_.blockDim.y, kernelParams_.blockDim.z,
                                         kernelParams_.sharedMemBytes, *device,
                                         globalWorkSizeX_remainder_, globalWorkSizeY_remainder_,
                                         globalWorkSizeZ_remainder_, clusterDim.x, clusterDim.y,
                                         clusterDim.z);
      if (!launch_params.IsValidConfig()) {
        return hipErrorInvalidConfiguration;
      }
      clusterDim_ = clusterDim;
      clusterDimsSpecified_ = true;
      return hipSuccess;
    } else {
      return hipErrorInvalidValue;
    }

    return hipSuccess;
  }
  hipError_t GetAttrParams(hipKernelNodeAttrID attr, hipKernelNodeAttrValue* params) {
    // An unset attribute reads back as its default.
    if (attr == hipKernelNodeAttributeAccessPolicyWindow) {
      params->accessPolicyWindow.base_ptr = accessPolicyWindow_.base_ptr;
      params->accessPolicyWindow.hitProp = accessPolicyWindow_.hitProp;
      params->accessPolicyWindow.hitRatio = accessPolicyWindow_.hitRatio;
      params->accessPolicyWindow.missProp = accessPolicyWindow_.missProp;
      params->accessPolicyWindow.num_bytes = accessPolicyWindow_.num_bytes;
    } else if (attr == hipKernelNodeAttributeCooperative) {
      params->cooperative = cooperative_;
    } else if (attr == hipLaunchAttributePriority) {
      params->priority = priority_;
    } else if (attr == hipLaunchAttributeClusterDimension) {
      params->clusterDim.x = clusterDim_.x;
      params->clusterDim.y = clusterDim_.y;
      params->clusterDim.z = clusterDim_.z;
    } else {
      return hipErrorInvalidValue;
    }
    return hipSuccess;
  }
  //! Copy all attribute slots from srcNode, mirroring its exact state.
  hipError_t CopyAttr(const GraphKernelNode* srcNode) {
    clusterDim_ = srcNode->clusterDim_;
    clusterDimsSpecified_ = srcNode->clusterDimsSpecified_;
    accessPolicyWindow_ = srcNode->accessPolicyWindow_;
    cooperative_ = srcNode->cooperative_;
    priority_ = srcNode->priority_;
    return hipSuccess;
  }

  hipError_t SetParams(GraphNode* node) override {
    const GraphKernelNode* kernelNode = static_cast<GraphKernelNode const*>(node);
    if (coopKernel_ != kernelNode->coopKernel_) {
      return hipErrorInvalidValue;
    }
    int oldGlobalWorkSizeX_remainder = globalWorkSizeX_remainder_;
    int oldGlobalWorkSizeY_remainder = globalWorkSizeY_remainder_;
    int oldGlobalWorkSizeZ_remainder = globalWorkSizeZ_remainder_;
    globalWorkSizeX_remainder_ = kernelNode->globalWorkSizeX_remainder_;
    globalWorkSizeY_remainder_ = kernelNode->globalWorkSizeY_remainder_;
    globalWorkSizeZ_remainder_ = kernelNode->globalWorkSizeZ_remainder_;
    hipError_t status = SetParams(&kernelNode->kernelParams_, kernelNode->clusterDim_,
                                  kernelNode->clusterDimsSpecified_);
    if (status != hipSuccess) {
      globalWorkSizeX_remainder_ = oldGlobalWorkSizeX_remainder;
      globalWorkSizeY_remainder_ = oldGlobalWorkSizeY_remainder;
      globalWorkSizeZ_remainder_ = oldGlobalWorkSizeZ_remainder;
      return status;
    }
    launchFlags_ = kernelNode->launchFlags_;
    kernelEvents_ = kernelNode->kernelEvents_;
    dynDataPrefetchConfig_ = kernelNode->dynDataPrefetchConfig_;
    const dim3 resolvedClusterDim = clusterDim_;
    status = CopyAttr(kernelNode);
    clusterDim_ = resolvedClusterDim;
    return status;
  }

  hipError_t validateKernelParams(const hipKernelNodeParams* pNodeParams, hipFunction_t func,
                                  int devId, dim3 clusterDim) {

    const amd::Device* device = g_devices[devId]->devices()[0];
    amd::HIPLaunchParams launch_params(pNodeParams->gridDim.x, pNodeParams->gridDim.y,
                                       pNodeParams->gridDim.z, pNodeParams->blockDim.x,
                                       pNodeParams->blockDim.y, pNodeParams->blockDim.z,
                                       pNodeParams->sharedMemBytes, *device, globalWorkSizeX_remainder_,
                                       globalWorkSizeY_remainder_, globalWorkSizeZ_remainder_,
                                       clusterDim.x, clusterDim.y, clusterDim.z);

    if (!launch_params.IsValidConfig()) {
      HIP_RETURN(hipErrorInvalidConfiguration);
    }

    hipError_t status = ihipLaunchKernel_validate(func, launch_params, pNodeParams->kernelParams,
                                                  pNodeParams->extra, devId, coopKernel_);
    if (status != hipSuccess) {
      return status;
    }
    return hipSuccess;
  }

  virtual bool GraphCaptureEnabled() override {
    // Disable capture for cooperative kernels
    return !coopKernel_;
  }
};

class GraphMemcpyNode : public GraphNode {
 protected:
  hipMemcpy3DParms copyParams_{0};

  // Copy Constructor. This is protected to prevent accidental copies causing unexpected behaviors.
  GraphMemcpyNode(const GraphMemcpyNode& rhs) : GraphNode(rhs) { copyParams_ = rhs.copyParams_; }

 public:
  GraphMemcpyNode(const hipMemcpy3DParms* pCopyParams)
      : GraphNode(hipGraphNodeTypeMemcpy, "solid", "trapezium", "MEMCPY") {
    if (pCopyParams) {
      copyParams_ = *pCopyParams;
    }
  }
  ~GraphMemcpyNode() {}

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphMemcpyNode& operator=(const GraphMemcpyNode&) = delete;

  GraphNode* clone() const override { return new GraphMemcpyNode(*this); }

  GraphMemcpyNodeKind GetMemcpyNodeKind() const override { return GraphMemcpyNodeKind::ThreeD; }

  virtual hipError_t CreateCommand(hip::Stream* stream) override {
    // Clear commands_ first, even if node is disabled
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    if (!isEnabled_ ||
        ((copyParams_.kind == hipMemcpyHostToHost || copyParams_.kind == hipMemcpyDefault) &&
         IsHtoHMemcpy(copyParams_.dstPtr.ptr, copyParams_.srcPtr.ptr))) {
      return hipSuccess;
    }
    commands_.reserve(1);
    amd::Command* command;
    status = ihipMemcpy3DCommand(command, &copyParams_, stream);
    commands_.emplace_back(command);

    return status;
  }

  virtual hipError_t EnqueueCommands(hip::Stream* stream) override {
    if ((copyParams_.kind == hipMemcpyHostToHost || copyParams_.kind == hipMemcpyDefault) &&
        isEnabled_ && IsHtoHMemcpy(copyParams_.dstPtr.ptr, copyParams_.srcPtr.ptr)) {
      ihipHtoHMemcpy(
          copyParams_.dstPtr.ptr, copyParams_.srcPtr.ptr,
          copyParams_.extent.width * copyParams_.extent.height * copyParams_.extent.depth, *stream);
      return hipSuccess;
    }
    return GraphNode::EnqueueCommands(stream);
  }

  void GetParams(hipMemcpy3DParms* params) {
    std::memcpy(params, &copyParams_, sizeof(hipMemcpy3DParms));
  }

  bool HasSameParams(const GraphNode* node) const override {
    if (node->GetMemcpyNodeKind() != GetMemcpyNodeKind()) {
      return false;
    }
    const GraphMemcpyNode* other = static_cast<const GraphMemcpyNode*>(node);
    const hipMemcpy3DParms& l = copyParams_;
    const hipMemcpy3DParms& r = other->copyParams_;
    return l.srcArray == r.srcArray && l.srcPos.x == r.srcPos.x && l.srcPos.y == r.srcPos.y &&
           l.srcPos.z == r.srcPos.z && l.srcPtr.ptr == r.srcPtr.ptr &&
           l.srcPtr.pitch == r.srcPtr.pitch && l.srcPtr.xsize == r.srcPtr.xsize &&
           l.srcPtr.ysize == r.srcPtr.ysize && l.dstArray == r.dstArray &&
           l.dstPos.x == r.dstPos.x && l.dstPos.y == r.dstPos.y && l.dstPos.z == r.dstPos.z &&
           l.dstPtr.ptr == r.dstPtr.ptr && l.dstPtr.pitch == r.dstPtr.pitch &&
           l.dstPtr.xsize == r.dstPtr.xsize && l.dstPtr.ysize == r.dstPtr.ysize &&
           l.extent.width == r.extent.width && l.extent.height == r.extent.height &&
           l.extent.depth == r.extent.depth && l.kind == r.kind;
  }

  virtual hipMemcpyKind GetMemcpyKind() const { return copyParams_.kind; };

  hipError_t SetParams(const hipMemcpy3DParms* params) {
    hipError_t status = ValidateParams(params);
    if (status != hipSuccess) {
      return status;
    }
    std::memcpy(&copyParams_, params, sizeof(hipMemcpy3DParms));
    return hipSuccess;
  }

  virtual hipError_t SetParams(GraphNode* node) override {
    if (node->GetMemcpyNodeKind() != GetMemcpyNodeKind()) {
      return hipErrorInvalidValue;
    }
    const GraphMemcpyNode* memcpyNode = static_cast<GraphMemcpyNode const*>(node);
    return SetParams(&memcpyNode->copyParams_);
  }
  // ToDo: use this when commands are cloned and command params are to be updated
  hipError_t ValidateParams(const hipMemcpy3DParms* pNodeParams);

  virtual std::string GetLabel(hipGraphDebugDotFlags flag) override {
    size_t offset = 0;
    const HIP_MEMCPY3D pCopy = hip::getDrvMemcpy3DDesc(copyParams_);
    hipMemoryType srcMemoryType = pCopy.srcMemoryType;
    if (srcMemoryType == hipMemoryTypeUnified) {
      srcMemoryType =
          getMemoryObjectForCurrentDevice(pCopy.srcDevice, offset) ? hipMemoryTypeDevice : hipMemoryTypeHost;
    }
    offset = 0;
    hipMemoryType dstMemoryType = pCopy.dstMemoryType;
    if (dstMemoryType == hipMemoryTypeUnified) {
      dstMemoryType =
          getMemoryObjectForCurrentDevice(pCopy.dstDevice, offset) ? hipMemoryTypeDevice : hipMemoryTypeHost;
    }

    // If {src/dst}MemoryType is hipMemoryTypeHost, check if the memory was prepinned.
    // In that case upgrade the copy type to hipMemoryTypeDevice to avoid extra pinning.
    offset = 0;
    if (srcMemoryType == hipMemoryTypeHost) {
      amd::Memory* mem = getMemoryObjectForCurrentDevice(pCopy.srcHost, offset);
      srcMemoryType = mem ? hipMemoryTypeDevice : hipMemoryTypeHost;
    }
    if (dstMemoryType == hipMemoryTypeHost) {
      amd::Memory* mem = getMemoryObjectForCurrentDevice(pCopy.dstHost, offset);
      dstMemoryType = mem ? hipMemoryTypeDevice : hipMemoryTypeHost;
    }
    std::string memcpyDirection;
    if ((srcMemoryType == hipMemoryTypeHost) && (dstMemoryType == hipMemoryTypeDevice)) {
      // Host to Device.
      memcpyDirection = "HtoD";
    } else if ((srcMemoryType == hipMemoryTypeDevice) && (dstMemoryType == hipMemoryTypeHost)) {
      // Device to Host.
      memcpyDirection = "DtoH";
    } else if ((srcMemoryType == hipMemoryTypeDevice) && (dstMemoryType == hipMemoryTypeDevice)) {
      // Device to Device.
      memcpyDirection = "DtoD";
    } else if ((srcMemoryType == hipMemoryTypeHost) && (dstMemoryType == hipMemoryTypeArray)) {
      memcpyDirection = "HtoA";
    } else if ((srcMemoryType == hipMemoryTypeArray) && (dstMemoryType == hipMemoryTypeHost)) {
      // Image to Host.
      memcpyDirection = "AtoH";
    } else if ((srcMemoryType == hipMemoryTypeDevice) && (dstMemoryType == hipMemoryTypeArray)) {
      // Device to Image.
      memcpyDirection = "DtoA";
    } else if ((srcMemoryType == hipMemoryTypeArray) && (dstMemoryType == hipMemoryTypeDevice)) {
      // Image to Device.
      memcpyDirection = "AtoD";
    } else if ((srcMemoryType == hipMemoryTypeArray) && (dstMemoryType == hipMemoryTypeArray)) {
      memcpyDirection = "AtoA";
    }
    std::string label;
    if (flag == hipGraphDebugDotFlagsMemcpyNodeParams || flag == hipGraphDebugDotFlagsVerbose) {
      char buffer[4096];
      sprintf(
          buffer,
          "{\n%s\n| {{ID | node handle} | {%u | %p}}\n| {kind | %s}\n| {{srcPtr | dstPtr} | "
          "{pitch "
          "| ptr | xsize | ysize | pitch | ptr | xsize | size} | {%zu | %p | %zu | %zu | %zu | %p "
          "| %zu "
          "| %zu}}\n| {{srcPos | {{x | %zu} | {y | %zu} | {z | %zu}}} | {dstPos | {{x | %zu} | {y "
          "| "
          "%zu} | {z | %zu}}} | {Extent | {{Width | %zu} | {Height | %zu} | {Depth | %zu}}}}\n}",
          label_, GetID(), this, memcpyDirection.c_str(), copyParams_.srcPtr.pitch,
          copyParams_.srcPtr.ptr, copyParams_.srcPtr.xsize, copyParams_.srcPtr.ysize,
          copyParams_.dstPtr.pitch, copyParams_.dstPtr.ptr, copyParams_.dstPtr.xsize,
          copyParams_.dstPtr.ysize, copyParams_.srcPos.x, copyParams_.srcPos.y,
          copyParams_.srcPos.z, copyParams_.dstPos.x, copyParams_.dstPos.y, copyParams_.dstPos.z,
          copyParams_.extent.width, copyParams_.extent.height, copyParams_.extent.depth);
      label = buffer;
    } else {
      label = std::to_string(GetID()) + "\nMEMCPY\n(" + memcpyDirection + ")";
    }
    return label;
  }
  const char* GetShape(hipGraphDebugDotFlags flag) override {
    if (flag == hipGraphDebugDotFlagsMemcpyNodeParams || flag == hipGraphDebugDotFlagsVerbose) {
      return "record";
    } else {
      return shape_;
    }
  }
  virtual bool GraphCaptureEnabled() override {
    return copyParams_.kind == hipMemcpyDeviceToDevice;
  }

  // Returns true when this memcpy will NOT use the SDMA engine, so no
  // cross-engine sync (system-scope flush + attached completion signal)
  // is needed when this node follows a captured flat batch.
  //
  // Default false (conservatively assumes SDMA) preserves existing behavior
  // for generic 3D memcpys; GraphMemcpyNode1D overrides with a precise check
  // based on MemcpyType and copy size.
  virtual bool WillBypassSdmaEngine() const { return false; }
};

class GraphMemcpyNode1D : public GraphMemcpyNode {
 protected:
  void* dst_;
  const void* src_;
  size_t count_;
  hipMemcpyKind kind_;

  // Copy Constructor. This is protected to prevent accidental copies causing unexpected behaviors.
  GraphMemcpyNode1D(const GraphMemcpyNode1D& rhs) : GraphMemcpyNode(rhs) {
    dst_ = rhs.dst_;
    src_ = rhs.src_;
    count_ = rhs.count_;
    kind_ = rhs.kind_;
    UpdateDevId();
  }

 public:
  // When device memory is on dev1 and graph node is added from different device update the device
  // id accordingly so that node can be executed on dev1.
  void UpdateDevId() {
    size_t sOffset = 0;
    amd::Memory* srcMemory = getMemoryObjectForCurrentDevice(src_, sOffset);
    size_t dOffset = 0;
    amd::Memory* dstMemory = getMemoryObjectForCurrentDevice(dst_, dOffset);

    hip::MemcpyType memType = hipHostToHost;
    if (srcMemory != nullptr && dstMemory == nullptr) {
        memType = ihipGetMemcpyType(srcMemory, dst_);
    } else if (srcMemory == nullptr && dstMemory != nullptr) {
        memType = ihipGetMemcpyType(src_, dstMemory);
    } else if (srcMemory != nullptr && dstMemory != nullptr) {
        memType = ihipGetMemcpyType(srcMemory, dstMemory, kind_);
    }

    switch (memType) {
      case hipCopyBuffer:
        // D2H/H2D source/dst is pinned memory
        // Override the device id when node is created
        if (!((srcMemory->GetDeviceById() != dstMemory->GetDeviceById()) &&
              srcMemory->getContext().devices().size() == 1 &&
              dstMemory->getContext().devices().size() == 1)) {
          if (srcMemory->getContext().devices().size() == 1) {
            dev_id_ = srcMemory->GetDeviceById()->index();
          } else {
            dev_id_ = dstMemory->GetDeviceById()->index();
          }
        }
        break;
      case hipWriteBuffer:
        // H2D: src is plain host memory (srcMemory == nullptr), dst is the only
        // device-side memory. dev_id_ otherwise defaults to the device that was
        // current when the node was recorded, which can differ from the device
        // that actually owns dst (e.g. hipSetDevice() called between the
        // hipMalloc and the node's creation) -- override it to dst's real device.
        dev_id_ = dstMemory->GetDeviceById()->index();
        break;
      case hipReadBuffer:
        // D2H: dst is plain host memory (dstMemory == nullptr), src is the only
        // device-side memory. Same rationale as hipWriteBuffer above, mirrored.
        dev_id_ = srcMemory->GetDeviceById()->index();
        break;
      default:
        break;
    }
  }
  GraphMemcpyNode1D(void* dst, const void* src, size_t count, hipMemcpyKind kind,
                    hipGraphNodeType type = hipGraphNodeTypeMemcpy)
      : GraphMemcpyNode(nullptr), dst_(dst), src_(src), count_(count), kind_(kind) {
    copyParams_.srcPtr.ptr = const_cast<void*>(src);
    copyParams_.dstPtr.ptr = dst;
    copyParams_.extent.width = count;
    copyParams_.extent.height = 1;
    copyParams_.extent.depth = 1;
    copyParams_.kind = kind;
    UpdateDevId();
  }

  ~GraphMemcpyNode1D() {}

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphMemcpyNode1D& operator=(const GraphMemcpyNode1D&) = delete;

  GraphNode* clone() const override { return new GraphMemcpyNode1D(*this); }

  virtual hipError_t CreateCommand(hip::Stream* stream) override {
    // Clear commands_ first, even if node is disabled
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    if (!isEnabled_ ||
        ((kind_ == hipMemcpyHostToHost || kind_ == hipMemcpyDefault) && IsHtoHMemcpy(dst_, src_))) {
      return hipSuccess;
    }
    commands_.reserve(1);
    amd::Command* command = nullptr;
    amd::ScopedLock lock(AMD_DIRECT_DISPATCH ? nullptr : &WorkerThreadLock_);

    hip::MemcpyType type = hipHostToHost;
    size_t dOffset, sOffset;
    amd::Memory* dstMemory = getMemoryObjectForCurrentDevice(dst_, dOffset);
    amd::Memory* srcMemory = getMemoryObjectForCurrentDevice(src_, sOffset);

    if (dstMemory != nullptr && srcMemory != nullptr) {
      status = ihipMemcpyCommand(command, dstMemory, srcMemory, count_, kind_, *stream, dOffset,
                                 sOffset);
      type = ihipGetMemcpyType(srcMemory, dstMemory, kind_);
    } else if (dstMemory == nullptr && srcMemory != nullptr) {
      status = ihipMemcpyCommand(command, dst_, srcMemory, count_, kind_, *stream, sOffset);
      type = ihipGetMemcpyType(srcMemory, dst_);
    } else if (dstMemory != nullptr && srcMemory == nullptr) {
      status = ihipMemcpyCommand(command, dstMemory, src_, count_, kind_, *stream, dOffset);
      type = ihipGetMemcpyType(src_, dstMemory);
    } else {
      return hipErrorInvalidValue;
    }
    if (status != hipSuccess || command == nullptr) {
      return (status != hipSuccess) ? status : hipErrorOutOfMemory;
    }
    assert(type != hipHostToHost && "This type should be handled by returning an error code");

    if (type == hipCopyBuffer) {
      amd::CopyMemoryCommand* cpycmd = reinterpret_cast<amd::CopyMemoryCommand*>(command);
      amd::CopyMetadata copyMetadata = cpycmd->copyMetadata();
      copyMetadata.copyEnginePreference_ = amd::CopyMetadata::CopyEnginePreference::BLIT;
      cpycmd->SetCopyMetadata(copyMetadata);
    }
    commands_.emplace_back(command);
    return status;
  }

  virtual hipError_t EnqueueCommands(hip::Stream* stream) override {
    if (!isEnabled_) {
      return GraphNode::EnqueueCommands(stream);
    }

    bool isH2H = false;
    if ((kind_ == hipMemcpyHostToHost || kind_ == hipMemcpyDefault) && IsHtoHMemcpy(dst_, src_)) {
      isH2H = true;
    }
    if (!isH2H) {
      if (commands_.empty()) return hipSuccess;
      // commands_ should have just 1 item
      assert(commands_.size() == 1 && "Invalid command size in GraphMemcpyNode1D");
    }
    if (isEnabled_) {
      // HtoH
      if (isH2H) {
        ihipHtoHMemcpy(dst_, src_, count_, *stream);
        return hipSuccess;
      }
      amd::Command* command = commands_[0];
      amd::HostQueue* cmdQueue = command->queue();

      if (cmdQueue == stream) {
        command->enqueue();
        command->release();
        return hipSuccess;
      }

      amd::Command::EventWaitList waitList;
      amd::Command* cmd = stream->getLastQueuedCommand(true);
      if (cmd != nullptr) {
        waitList.push_back(cmd);
        amd::Command* depdentMarker = new amd::Marker(*cmdQueue, true, waitList);
        depdentMarker->enqueue();  // Make sure command synced with last command of queue
        depdentMarker->release();
        cmd->release();
      }
      command->enqueue();
      command->release();

      cmd = cmdQueue->getLastQueuedCommand(true);  // should be command
      if (cmd != nullptr) {
        waitList.clear();
        waitList.push_back(cmd);
        amd::Command* depdentMarker = new amd::Marker(*stream, true, waitList);
        depdentMarker->enqueue();  // Make sure future commands of queue synced with command
        depdentMarker->release();
        cmd->release();
      }
    } else {
      amd::Command::EventWaitList waitList;
      amd::Command* command = new amd::Marker(*stream, !kMarkerDisableFlush, waitList);
      command->enqueue();
      command->release();
    }
    return hipSuccess;
  }

  hipMemcpyKind GetMemcpyKind() const override { return kind_; }

  void GetLinearParams(void** dst, const void** src, size_t* count) const {
    *dst = dst_;
    *src = src_;
    *count = count_;
  }

  GraphMemcpyNodeKind GetMemcpyNodeKind() const override { return GraphMemcpyNodeKind::OneD; }

  bool HasSameParams(const GraphNode* node) const override {
    if (node->GetMemcpyNodeKind() != GetMemcpyNodeKind()) {
      return false;
    }
    const GraphMemcpyNode1D* other = static_cast<const GraphMemcpyNode1D*>(node);
    return dst_ == other->dst_ && src_ == other->src_ && count_ == other->count_ &&
           kind_ == other->kind_;
  }

  virtual hipError_t SetParams(void* dst, const void* src, size_t count, hipMemcpyKind kind) {
    hipError_t status = ValidateParams(dst, src, count, kind);
    if (status != hipSuccess) {
      return status;
    }
    dst_ = dst;
    src_ = src;
    count_ = count;
    kind_ = kind;
    copyParams_.srcPtr.ptr = const_cast<void*>(src);
    copyParams_.dstPtr.ptr = dst;
    copyParams_.extent.width = count;
    copyParams_.extent.height = 1;
    copyParams_.extent.depth = 1;
    copyParams_.kind = kind;
    UpdateDevId();
    return hipSuccess;
  }

  virtual hipError_t SetParams(GraphNode* node) override {
    if (node->GetMemcpyNodeKind() != GetMemcpyNodeKind()) {
      return hipErrorInvalidValue;
    }
    const GraphMemcpyNode1D* memcpy1DNode = static_cast<GraphMemcpyNode1D const*>(node);
    return SetParams(memcpy1DNode->dst_, memcpy1DNode->src_, memcpy1DNode->count_,
                     memcpy1DNode->kind_);
  }
  static hipError_t ValidateParams(void* dst, const void* src, size_t count, hipMemcpyKind kind);
  virtual std::string GetLabel(hipGraphDebugDotFlags flag) override {
    size_t sOffset = 0;
    amd::Memory* srcMemory = getMemoryObjectForCurrentDevice(src_, sOffset);
    size_t dOffset = 0;
    amd::Memory* dstMemory = getMemoryObjectForCurrentDevice(dst_, dOffset);
    std::string memcpyDirection;
    if ((srcMemory == nullptr) && (dstMemory != nullptr)) {  // host to device
      memcpyDirection = "HtoD";
    } else if ((srcMemory != nullptr) && (dstMemory == nullptr)) {  // device to host
      memcpyDirection = "DtoH";
    } else if ((srcMemory != nullptr) && (dstMemory != nullptr)) {
      memcpyDirection = "DtoD";
    } else {
      if (kind_ == hipMemcpyHostToDevice) {
        memcpyDirection = "HtoD";
      } else if (kind_ == hipMemcpyDeviceToHost) {
        memcpyDirection = "DtoH";
      }
    }
    std::string label;
    if (flag == hipGraphDebugDotFlagsMemcpyNodeParams || flag == hipGraphDebugDotFlagsVerbose) {
      char buffer[4096];
      sprintf(
          buffer,
          "{\n%s\n| {{ID | node handle} | {%u | %p}}\n| {kind | %s}\n| {{srcPtr | dstPtr} | "
          "{pitch "
          "| ptr | xsize | ysize | pitch | ptr | xsize | size} | {%zu | %p | %zu | %zu | %zu | %p "
          "| %zu "
          "| %zu}}\n| {{srcPos | {{x | %zu} | {y | %zu} | {z | %zu}}} | {dstPos | {{x | %zu} | {y "
          "| "
          "%zu} | {z | %zu}}} | {Extent | {{Width | %zu} | {Height | %zu} | {Depth | %zu}}}}\n}",
          label_, GetID(), this, memcpyDirection.c_str(), (size_t)0, src_, (size_t)0, (size_t)0,
          (size_t)0, dst_, (size_t)0, (size_t)0, (size_t)0, (size_t)0, (size_t)0, (size_t)0,
          (size_t)0, (size_t)0, count_, (size_t)1, (size_t)1);
      label = buffer;
    } else {
      label = std::to_string(GetID()) + "\n" + label_ + "\n(" + memcpyDirection + "," +
              std::to_string(count_) + ")";
    }
    return label;
  }
  const char* GetShape(hipGraphDebugDotFlags flag) override {
    if (flag == hipGraphDebugDotFlagsMemcpyNodeParams || flag == hipGraphDebugDotFlagsVerbose) {
      return "record";
    } else {
      return shape_;
    }
  }
  virtual bool GraphCaptureEnabled() override {
    size_t dOffset, sOffset;
    amd::Memory* dstMemory = getMemoryObjectForCurrentDevice(dst_, dOffset);
    amd::Memory* srcMemory = getMemoryObjectForCurrentDevice(src_, sOffset);

    // hipCopyBuffer is only valid for device to device copies.
    if (dstMemory != nullptr && srcMemory != nullptr) {
      return (hipCopyBuffer == ihipGetMemcpyType(srcMemory, dstMemory, kind_));
    }
    return false;
  }

  // Predicts whether this 1D memcpy will bypass the SDMA engine so the
  // caller can skip SDMA-specific cross-engine sync setup.
  virtual bool WillBypassSdmaEngine() const override {
    size_t sOffset = 0, dOffset = 0;
    amd::Memory* srcMemory = getMemoryObjectForCurrentDevice(src_, sOffset);
    amd::Memory* dstMemory = getMemoryObjectForCurrentDevice(dst_, dOffset);

    hip::MemcpyType type = hipHostToHost;
    if (srcMemory != nullptr && dstMemory != nullptr) {
      type = ihipGetMemcpyType(srcMemory, dstMemory, kind_);
    } else if (dstMemory != nullptr) {
      type = ihipGetMemcpyType(src_, dstMemory);  // H2D
    } else if (srcMemory != nullptr) {
      type = ihipGetMemcpyType(srcMemory, dst_);  // D2H
    } else {
      // Pure H2H runs on the CPU — no GPU engine involved, so no SDMA sync needed.
      return true;
    }

    switch (type) {
      case hipCopyBuffer:
        // GraphMemcpyNode1D::CreateCommand pins the engine preference to
        // BLIT for hipCopyBuffer, so D2D in a graph always takes the
        // shader staging-blit path.
        return true;
      case hipWriteBuffer:
      case hipReadBuffer: {
        // H2D/D2H take the shader path at or below the device's SDMA copy cutoff, the rule
        // KernelBlitManager::{read,write}Buffer applies.
        hip::Device* dev = hip::getCurrentDevice();
        return dev != nullptr && dev->devices()[0]->settings().useShaderHostCopy(count_);
      }
      case hipCopyBufferSDMA:
      case hipCopyBufferP2P:
      case hipHostToHost:
      default:
        return false;
    }
  }
};

class GraphMemcpyNodeFromSymbol : public GraphMemcpyNode1D {
  const void* symbol_;
  size_t offset_;
  bool usesSymbol_ = true;

 protected:
  // Copy Constructor. This is protected to prevent accidental copies causing unexpected behaviors.
  GraphMemcpyNodeFromSymbol(const GraphMemcpyNodeFromSymbol& rhs) : GraphMemcpyNode1D(rhs) {
    symbol_ = rhs.symbol_;
    offset_ = rhs.offset_;
    usesSymbol_ = rhs.usesSymbol_;
  }

 public:
  GraphMemcpyNodeFromSymbol(void* dst, const void* symbol, size_t count, size_t offset,
                            hipMemcpyKind kind)
      : GraphMemcpyNode1D(dst, nullptr, count, kind, hipGraphNodeTypeMemcpy),
        symbol_(symbol),
        offset_(offset) {}

  ~GraphMemcpyNodeFromSymbol() {}

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphMemcpyNodeFromSymbol& operator=(const GraphMemcpyNodeFromSymbol&) = delete;

  GraphNode* clone() const override { return new GraphMemcpyNodeFromSymbol(*this); }

  GraphMemcpyNodeKind GetMemcpyNodeKind() const override {
    return GraphMemcpyNodeKind::FromSymbol;
  }

  bool HasSameParams(const GraphNode* node) const override {
    const GraphMemcpyNodeFromSymbol* other = static_cast<const GraphMemcpyNodeFromSymbol*>(node);
    return usesSymbol_ == other->usesSymbol_ && GraphMemcpyNode1D::HasSameParams(node) &&
           (!usesSymbol_ || (symbol_ == other->symbol_ && offset_ == other->offset_));
  }

  virtual hipError_t CreateCommand(hip::Stream* stream) override {
    if (!usesSymbol_) {
      return GraphMemcpyNode1D::CreateCommand(stream);
    }
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    commands_.reserve(1);
    amd::Command* command = nullptr;
    size_t sym_size = 0;
    hipDeviceptr_t device_ptr = nullptr;

    status = ihipMemcpySymbol_validate(symbol_, count_, offset_, sym_size, device_ptr);
    if (status != hipSuccess) {
      return status;
    }

    size_t devOffset, dOffset;
    amd::Memory* devMemory = getMemoryObjectForCurrentDevice(device_ptr, devOffset);
    amd::Memory* dstMemory = getMemoryObjectForCurrentDevice(dst_, dOffset);

    if (devMemory == nullptr) {
        return hipErrorInvalidValue;
    }

    if (dstMemory != nullptr) {
      status = ihipMemcpyCommand(command, dstMemory, devMemory, count_, kind_, *stream, dOffset, devOffset);
    } else {
      status = ihipMemcpyCommand(command, dst_, devMemory, count_, kind_, *stream, devOffset);
    }

    if (status != hipSuccess) {
      return status;
    }
    commands_.emplace_back(command);
    return status;
  }

  hipError_t SetParams(void* dst, const void* src, size_t count, hipMemcpyKind kind) override {
    hipError_t status = GraphMemcpyNode1D::SetParams(dst, src, count, kind);
    if (status == hipSuccess) {
      usesSymbol_ = false;
    }
    return status;
  }

  hipError_t SetParams(void* dst, const void* symbol, size_t count, size_t offset,
                       hipMemcpyKind kind, bool isExec = false) {
    if (isExec) {
      size_t discardOffset = 0;
      amd::Memory* memObj = getMemoryObjectForCurrentDevice(dst, discardOffset);
      if (memObj != nullptr) {
        amd::Memory* memObjOri = getMemoryObjectForCurrentDevice(dst_, discardOffset);
        if (memObjOri != nullptr) {
          if (memObjOri->getUserData().deviceId != memObj->getUserData().deviceId) {
            return hipErrorInvalidValue;
          }
        }
      }
    }
    size_t sym_size = 0;
    hipDeviceptr_t device_ptr = nullptr;
    // check to see if dst is also a symbol (hip negative test case)
    hipError_t status = ihipMemcpySymbol_validate(dst, count, offset, sym_size, device_ptr);
    if (status == hipSuccess) {
      return hipErrorInvalidValue;
    }
    status = ihipMemcpySymbol_validate(symbol, count, offset, sym_size, device_ptr);
    if (status != hipSuccess) {
      return status;
    }

    size_t dOffset = 0;
    amd::Memory* dstMemory = getMemoryObjectForCurrentDevice(dst, dOffset);
    if (dstMemory == nullptr && kind != hipMemcpyDeviceToHost && kind != hipMemcpyDefault) {
      return hipErrorInvalidMemcpyDirection;
    } else if (dstMemory != nullptr && dstMemory->getMemFlags() == 0 &&
               kind != hipMemcpyDeviceToDevice && kind != hipMemcpyDeviceToDeviceNoCU &&
               kind != hipMemcpyDefault) {
      return hipErrorInvalidMemcpyDirection;
    } else if (kind == hipMemcpyHostToHost || kind == hipMemcpyHostToDevice) {
      return hipErrorInvalidMemcpyDirection;
    }

    dst_ = dst;
    src_ = nullptr;
    symbol_ = symbol;
    count_ = count;
    offset_ = offset;
    kind_ = kind;
    usesSymbol_ = true;
    return hipSuccess;
  }

  virtual hipError_t SetParams(GraphNode* node) override {
    if (node->GetMemcpyNodeKind() != GetMemcpyNodeKind()) {
      return hipErrorInvalidValue;
    }
    const GraphMemcpyNodeFromSymbol* memcpyNode =
        static_cast<GraphMemcpyNodeFromSymbol const*>(node);
    if (!memcpyNode->usesSymbol_) {
      return SetParams(memcpyNode->dst_, memcpyNode->src_, memcpyNode->count_, memcpyNode->kind_);
    }
    return SetParams(memcpyNode->dst_, memcpyNode->symbol_, memcpyNode->count_, memcpyNode->offset_,
                     memcpyNode->kind_);
  }

  bool GraphCaptureEnabled() override {
    return !usesSymbol_ && GraphMemcpyNode1D::GraphCaptureEnabled();
  }

  bool WillBypassSdmaEngine() const override {
    return !usesSymbol_ && GraphMemcpyNode1D::WillBypassSdmaEngine();
  }
};
class GraphMemcpyNodeToSymbol : public GraphMemcpyNode1D {
  const void* symbol_;
  size_t offset_;
  bool usesSymbol_ = true;

 protected:
  // Copy Constructor. This is protected to prevent accidental copies causing unexpected behaviors.
  GraphMemcpyNodeToSymbol(const GraphMemcpyNodeToSymbol& rhs) : GraphMemcpyNode1D(rhs) {
    symbol_ = rhs.symbol_;
    offset_ = rhs.offset_;
    usesSymbol_ = rhs.usesSymbol_;
  }

 public:
  GraphMemcpyNodeToSymbol(const void* symbol, const void* src, size_t count, size_t offset,
                          hipMemcpyKind kind)
      : GraphMemcpyNode1D(nullptr, src, count, kind, hipGraphNodeTypeMemcpy),
        symbol_(symbol),
        offset_(offset) {}

  ~GraphMemcpyNodeToSymbol() {}

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphMemcpyNodeToSymbol& operator=(const GraphMemcpyNodeToSymbol&) = delete;

  GraphNode* clone() const override { return new GraphMemcpyNodeToSymbol(*this); }

  GraphMemcpyNodeKind GetMemcpyNodeKind() const override {
    return GraphMemcpyNodeKind::ToSymbol;
  }

  bool HasSameParams(const GraphNode* node) const override {
    const GraphMemcpyNodeToSymbol* other = static_cast<const GraphMemcpyNodeToSymbol*>(node);
    return usesSymbol_ == other->usesSymbol_ && GraphMemcpyNode1D::HasSameParams(node) &&
           (!usesSymbol_ || (symbol_ == other->symbol_ && offset_ == other->offset_));
  }

  virtual hipError_t CreateCommand(hip::Stream* stream) override {
    if (!usesSymbol_) {
      return GraphMemcpyNode1D::CreateCommand(stream);
    }
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    commands_.reserve(1);
    amd::Command* command = nullptr;
    size_t sym_size = 0;
    hipDeviceptr_t device_ptr = nullptr;

    status = ihipMemcpySymbol_validate(symbol_, count_, offset_, sym_size, device_ptr);
    if (status != hipSuccess) {
      return status;
    }

    size_t devOffset, sOffset;
    amd::Memory* devMemory = getMemoryObjectForCurrentDevice(device_ptr, devOffset);
    amd::Memory* srcMemory = getMemoryObjectForCurrentDevice(src_, sOffset);

    if (devMemory == nullptr) {
        return hipErrorInvalidValue;
    }

    if (srcMemory != nullptr) {
      status = ihipMemcpyCommand(command, devMemory, srcMemory, count_, kind_, *stream, devOffset, sOffset);
    } else {
      status = ihipMemcpyCommand(command, devMemory, src_, count_, kind_, *stream, devOffset);
    }

    if (status != hipSuccess) {
      return status;
    }
    commands_.emplace_back(command);
    return status;
  }

  hipError_t SetParams(void* dst, const void* src, size_t count, hipMemcpyKind kind) override {
    hipError_t status = GraphMemcpyNode1D::SetParams(dst, src, count, kind);
    if (status == hipSuccess) {
      usesSymbol_ = false;
    }
    return status;
  }

  hipError_t SetParams(const void* symbol, const void* src, size_t count, size_t offset,
                       hipMemcpyKind kind, bool isExec = false) {
    if (isExec) {
      size_t discardOffset = 0;
      amd::Memory* memObj = getMemoryObjectForCurrentDevice(src, discardOffset);
      if (memObj != nullptr) {
        amd::Memory* memObjOri = getMemoryObjectForCurrentDevice(src_, discardOffset);
        if (memObjOri != nullptr) {
          if (memObjOri->getUserData().deviceId != memObj->getUserData().deviceId) {
            return hipErrorInvalidValue;
          }
        }
      }
    }
    size_t sym_size = 0;
    hipDeviceptr_t device_ptr = nullptr;
    // check to see if src is also a symbol (hip negative test case)
    hipError_t status = ihipMemcpySymbol_validate(src, count, offset, sym_size, device_ptr);
    if (status == hipSuccess) {
      return hipErrorInvalidValue;
    }
    status = ihipMemcpySymbol_validate(symbol, count, offset, sym_size, device_ptr);
    if (status != hipSuccess) {
      return status;
    }
    size_t dOffset = 0;
    amd::Memory* srcMemory = getMemoryObjectForCurrentDevice(src, dOffset);
    cl_mem_flags srcFlag = 0;
    if (srcMemory != nullptr) {
      srcFlag = srcMemory->getMemFlags();
      if (!IS_LINUX) {
        srcFlag &= ~ROCCLR_MEM_INTERPROCESS;
      }
    }
    if (srcMemory == nullptr && kind != hipMemcpyHostToDevice && kind != hipMemcpyDefault) {
      return hipErrorInvalidValue;
    } else if (srcMemory != nullptr && srcFlag == 0 && kind != hipMemcpyDeviceToDevice &&
               kind != hipMemcpyDeviceToDeviceNoCU && kind != hipMemcpyDefault) {
      return hipErrorInvalidValue;
    } else if (kind == hipMemcpyHostToHost || kind == hipMemcpyDeviceToHost) {
      return hipErrorInvalidValue;
    }
    symbol_ = symbol;
    dst_ = nullptr;
    src_ = src;
    count_ = count;
    offset_ = offset;
    kind_ = kind;
    usesSymbol_ = true;
    return hipSuccess;
  }

  virtual hipError_t SetParams(GraphNode* node) override {
    if (node->GetMemcpyNodeKind() != GetMemcpyNodeKind()) {
      return hipErrorInvalidValue;
    }
    const GraphMemcpyNodeToSymbol* memcpyNode = static_cast<GraphMemcpyNodeToSymbol const*>(node);
    if (!memcpyNode->usesSymbol_) {
      return SetParams(memcpyNode->dst_, memcpyNode->src_, memcpyNode->count_, memcpyNode->kind_);
    }
    return SetParams(memcpyNode->symbol_, memcpyNode->src_, memcpyNode->count_, memcpyNode->offset_,
                     memcpyNode->kind_);
  }

  bool GraphCaptureEnabled() override {
    return !usesSymbol_ && GraphMemcpyNode1D::GraphCaptureEnabled();
  }

  bool WillBypassSdmaEngine() const override {
    return !usesSymbol_ && GraphMemcpyNode1D::WillBypassSdmaEngine();
  }
};
class GraphMemsetNode : public GraphNode {
  hipMemsetParams memsetParams_;
  size_t depth_ = 1;
  size_t arrWidth_ = 1;
  size_t arrHeight_ = 1;

 protected:
  // Copy constructor. This is protected to prevent accidental copies causing unexpected behaviors.
  GraphMemsetNode(const GraphMemsetNode& memsetNode) : GraphNode(memsetNode) {
    memsetParams_ = memsetNode.memsetParams_;
    depth_ = memsetNode.depth_;
    arrWidth_ = memsetNode.arrWidth_;
    arrHeight_ = memsetNode.arrHeight_;
  }

 public:
  GraphMemsetNode(const hipMemsetParams* pMemsetParams, size_t depth = 1, size_t arrWidth = 1,
                  size_t arrHeight = 1)
      : GraphNode(hipGraphNodeTypeMemset, "solid", "invtrapezium", "MEMSET") {
    memsetParams_ = *pMemsetParams;
    depth_ = depth;
    arrWidth_ = arrWidth;
    arrHeight_ = arrHeight;
  }

  ~GraphMemsetNode() {}

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphMemsetNode& operator=(const GraphMemsetNode&) = delete;

  GraphNode* clone() const override { return new GraphMemsetNode(*this); }

  virtual std::string GetLabel(hipGraphDebugDotFlags flag) override {
    std::string label;
    if (flag == hipGraphDebugDotFlagsMemsetNodeParams || flag == hipGraphDebugDotFlagsVerbose) {
      char buffer[4096];
      sprintf(buffer,
              "{\n%s\n| {{ID | node handle | dptr | pitch | value | elementSize | width | "
              "height | depth} | {%u | %p | %p | %zu | %u | %u | %zu | %zu | %zu}}}",
              label_, GetID(), this, memsetParams_.dst, memsetParams_.pitch, memsetParams_.value,
              memsetParams_.elementSize, memsetParams_.width, memsetParams_.height, depth_);
      label = buffer;
    } else {
      size_t sizeBytes;
      if (memsetParams_.height == 1) {
        sizeBytes = memsetParams_.width * memsetParams_.elementSize;
      } else {
        sizeBytes = memsetParams_.width * memsetParams_.height * depth_ * memsetParams_.elementSize;
      }
      label = std::to_string(GetID()) + "\n" + label_ + "\n(" +
              std::to_string(memsetParams_.value) + "," + std::to_string(sizeBytes) + ")";
    }
    return label;
  }

  const char* GetShape(hipGraphDebugDotFlags flag) override {
    if (flag == hipGraphDebugDotFlagsMemsetNodeParams || flag == hipGraphDebugDotFlagsVerbose) {
      return "record";
    } else {
      return shape_;
    }
  }

  virtual bool GraphCaptureEnabled() override { return true; }

  hipError_t CreateCommand(hip::Stream* stream) override {
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    amd::ScopedLock lock(AMD_DIRECT_DISPATCH ? nullptr : &WorkerThreadLock_);
    if (memsetParams_.height == 1 && depth_ == 1) {
      size_t sizeBytes = memsetParams_.width * memsetParams_.elementSize;
      size_t offset = 0;
      amd::Memory* memObj = getMemoryObjectForCurrentDevice(memsetParams_.dst, offset);
      if (memObj == nullptr) {
        return hipErrorInvalidValue;
      }
      status = ihipMemsetCommand(commands_, memObj, memsetParams_.value, memsetParams_.elementSize,
                                 sizeBytes, stream, offset);
    } else {
      size_t offset = 0;
      amd::Memory* memObj = getMemoryObjectForCurrentDevice(memsetParams_.dst, offset);
      if (memObj == nullptr) {
        return hipErrorInvalidValue;
      }
      status = ihipMemset3DCommand(
          commands_,
          {memsetParams_.dst, memsetParams_.pitch, arrWidth_ * memsetParams_.elementSize,
           arrHeight_},
          memObj, offset, memsetParams_.value,
          {memsetParams_.width * memsetParams_.elementSize, memsetParams_.height, depth_}, stream,
          memsetParams_.elementSize);
    }
    return status;
  }

  void GetParams(hipMemsetParams* params) {
    std::memcpy(params, &memsetParams_, sizeof(hipMemsetParams));
  }

  hipError_t SetParamsInternal(const hipMemsetParams* params, bool isExec, size_t depth = 1) {
    hipError_t hip_error = hipSuccess;
    hip_error = ihipGraphMemsetParams_validate(params);
    if (hip_error != hipSuccess) {
      return hip_error;
    }
    if (depth == 0) {
      return hipErrorInvalidValue;
    }
    if (isExec) {
      size_t discardOffset = 0;
      amd::Memory* memObj = getMemoryObjectForCurrentDevice(params->dst, discardOffset);
      if (memObj != nullptr) {
        amd::Memory* memObjOri = getMemoryObjectForCurrentDevice(memsetParams_.dst, discardOffset);
        if (memObjOri != nullptr) {
          if (memObjOri->getUserData().deviceId != memObj->getUserData().deviceId) {
            return hipErrorInvalidValue;
          }
        }
      }
    }
    size_t sizeBytes;
    if (params->height == 1) {
      // 1D - for hipGraphMemsetNodeSetParams & hipGraphExecMemsetNodeSetParams, They return
      // invalid value if new width is more than actual allocation.
      size_t offset = 0;
      amd::Memory* memObj = getMemoryObjectForCurrentDevice(params->dst, offset);
      if (memObj == nullptr) {
        return hipErrorInvalidValue;
      }

      if (params->width * params->elementSize > memObj->getSize()) {
        return hipErrorInvalidValue;
      }
      sizeBytes = params->width * params->elementSize;
      hip_error =
          ihipMemset_validate(memObj, params->value, params->elementSize, sizeBytes, offset);
    } else {
      if (isExec) {
        // 2D - hipGraphExecMemsetNodeSetParams returns invalid value if new width or new height is
        // not same as what memset node is added with.
        if (memsetParams_.width * memsetParams_.elementSize !=
                params->width * params->elementSize ||
            memsetParams_.height != params->height || depth != depth_) {
          return hipErrorInvalidValue;
        }
      } else {
        // 2D - hipGraphMemsetNodeSetParams returns invalid value if new width or new height is
        // greater than actual allocation. userData extents are only populated for hipMallocPitch /
        // hipMalloc3D; for plain hipMalloc (and similar flat allocators) they are 0, in which case
        // the size-based check in ihipMemset3D_validate below is authoritative.
        size_t discardOffset = 0;
        amd::Memory* memObj = getMemoryObjectForCurrentDevice(params->dst, discardOffset);
        if (memObj != nullptr && memObj->getUserData().width_ != 0) {
          if (params->width * params->elementSize > memObj->getUserData().width_ ||
              params->height > memObj->getUserData().height_ ||
              depth > memObj->getUserData().depth_) {
            return hipErrorInvalidValue;
          }
        }
      }
      sizeBytes = params->width * params->elementSize * params->height * depth;
      size_t offset = 0;
      amd::Memory* memObj = getMemoryObjectForCurrentDevice(params->dst, offset, sizeBytes);
      if (memObj == nullptr) {
        return hipErrorInvalidValue;
      }
      hip_error = ihipMemset3D_validate(
          {params->dst, params->pitch, params->width * params->elementSize, params->height}, memObj,
          offset, params->value, {params->width * params->elementSize, params->height, depth},
          sizeBytes);
    }
    if (hip_error != hipSuccess) {
      return hip_error;
    }
    std::memcpy(&memsetParams_, params, sizeof(hipMemsetParams));
    depth_ = depth;
    return hipSuccess;
  }

  hipError_t SetParams(const hipMemsetParams* params, bool isExec = false, size_t depth = 1) {
    return SetParamsInternal(params, isExec, depth);
  }

  bool HasSameParams(const GraphNode* node) const override {
    const GraphMemsetNode* other = static_cast<const GraphMemsetNode*>(node);
    const hipMemsetParams& l = memsetParams_;
    const hipMemsetParams& r = other->memsetParams_;
    return l.dst == r.dst && l.elementSize == r.elementSize && l.width == r.width &&
           l.height == r.height && l.pitch == r.pitch && l.value == r.value &&
           depth_ == other->depth_ && arrWidth_ == other->arrWidth_ &&
           arrHeight_ == other->arrHeight_;
  }

  hipError_t SetParams(GraphNode* node) override {
    const GraphMemsetNode* memsetNode = static_cast<GraphMemsetNode const*>(node);
    hipError_t status = SetParams(&memsetNode->memsetParams_, true, memsetNode->depth_);
    if (status == hipSuccess) {
      arrWidth_ = memsetNode->arrWidth_;
      arrHeight_ = memsetNode->arrHeight_;
    }
    return status;
  }
};

class GraphEventRecordNode : public GraphNode {
  hipEvent_t event_;

 protected:
  // Copy constructor. This is protected to prevent accidental copies causing unexpected behaviors.
  GraphEventRecordNode(const GraphEventRecordNode& rhs) : GraphNode(rhs) { event_ = rhs.event_; }

 public:
  GraphEventRecordNode(hipEvent_t event)
      : GraphNode(hipGraphNodeTypeEventRecord, "solid", "rectangle", "EVENT_RECORD"),
        event_(event) {}
  ~GraphEventRecordNode() {}

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphEventRecordNode& operator=(const GraphEventRecordNode&) = delete;

  GraphNode* clone() const override { return new GraphEventRecordNode(*this); }

  hipError_t CreateCommand(hip::Stream* stream) override {
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    hip::Event* e = reinterpret_cast<hip::Event*>(event_);
    commands_.reserve(1);
    amd::Command* command = nullptr;
    status = e->recordCommand(command, stream, 0, !hip::Event::kBatchFlush);
    commands_.emplace_back(command);
    return status;
  }

  hipError_t EnqueueCommands(hip::Stream* stream) override {
    if (!commands_.empty()) {
      hip::Event* e = reinterpret_cast<hip::Event*>(event_);
      // command release during enqueueRecordCommand
      hipError_t status = e->enqueueRecordCommand(stream, commands_[0]);
      if (status != hipSuccess) {
        ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
                "[hipGraph] Enqueue event record command failed for node %p - status %d", this,
                status);
      }
    }
    return hipSuccess;
  }

  void GetParams(hipEvent_t* event) const { *event = event_; }

  hipError_t SetParams(hipEvent_t event) {
    event_ = event;
    return hipSuccess;
  }

  hipError_t SetParams(GraphNode* node) override {
    const GraphEventRecordNode* eventRecordNode = static_cast<GraphEventRecordNode const*>(node);
    return SetParams(eventRecordNode->event_);
  }
};

class GraphHostNode : public GraphNode {
  hipHostNodeParams NodeParams_;

 protected:
  // Copy constructor. This is protected to prevent accidental copies causing unexpected behaviors.
  GraphHostNode(const GraphHostNode& hostNode) : GraphNode(hostNode) {
    NodeParams_ = hostNode.NodeParams_;
  }

 public:
  GraphHostNode(const hipHostNodeParams* NodeParams)
      : GraphNode(hipGraphNodeTypeHost, "solid", "rectangle", "HOST") {
    NodeParams_ = *NodeParams;
  }
  ~GraphHostNode() {}

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphHostNode& operator=(const GraphHostNode&) = delete;

  GraphNode* clone() const override { return new GraphHostNode(*this); }

  hipError_t CreateCommand(hip::Stream* stream) override {
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    amd::Command::EventWaitList waitList;
    commands_.reserve(1);
    amd::Command* command = new amd::Marker(*stream, !kMarkerDisableFlush, waitList);
    // Use system-scope acquire so preceding GPU writes to CPU-accessible memory
    // (e.g. blit D2H, kernel writing managed/pinned mem) are flushed before
    // the host callback reads them.
    command->setCommandEntryScope(amd::Device::kCacheStateSystem);
    commands_.emplace_back(command);
    return hipSuccess;
  }

  static void Callback(cl_event event, cl_int command_exec_status, void* user_data) {
    hipHostNodeParams* NodeParams = reinterpret_cast<hipHostNodeParams*>(user_data);
    NodeParams->fn(NodeParams->userData);
  }

  hipError_t EnqueueCommands(hip::Stream* stream) override {
    if (!commands_.empty()) {
      if (!commands_[0]->setCallback(CL_COMPLETE, GraphHostNode::Callback, &NodeParams_)) {
        ClPrint(amd::LOG_ERROR, amd::LOG_CODE, "[hipGraph] Failed during setCallback");
      }
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_CODE,
              "EnqueueCommands: NodeParams_.fn=%p, NodeParams_.userData=%p", NodeParams_.fn,
              NodeParams_.userData);
      commands_[0]->enqueue();
      // Add the new barrier to stall the stream, until the callback is done
      amd::Command::EventWaitList eventWaitList;
      eventWaitList.push_back(commands_[0]);
      amd::Command* block_command =
          new amd::Marker(*commands_[0]->queue(), !kMarkerDisableFlush, eventWaitList);
      if (block_command == nullptr) {
        ClPrint(amd::LOG_ERROR, amd::LOG_CODE, "[hipGraph] Failed during block command creation");
      }
      // This is just to invoke a callback, so no need to flush caches.
      block_command->setCommandEntryScope(amd::Device::kCacheStateIgnore);
      block_command->enqueue();
      block_command->notifyCmdQueue();
      block_command->release();
      commands_[0]->release();
    }
    return hipSuccess;
  }

  void GetParams(hipHostNodeParams* params) {
    std::memcpy(params, &NodeParams_, sizeof(hipHostNodeParams));
  }
  hipError_t SetParams(const hipHostNodeParams* params) {
    std::memcpy(&NodeParams_, params, sizeof(hipHostNodeParams));
    return hipSuccess;
  }

  hipError_t SetParams(GraphNode* node) override {
    const GraphHostNode* hostNode = static_cast<GraphHostNode const*>(node);
    return SetParams(&hostNode->NodeParams_);
  }
};

// ================================================================================================
class GraphEmptyNode : public GraphNode {
 protected:
  // Copy constructor. This is protected to prevent accidental copies causing unexpected behaviors.
  GraphEmptyNode(const GraphEmptyNode& emptyNode) = default;

 public:
  GraphEmptyNode() : GraphNode(hipGraphNodeTypeEmpty, "solid", "rectangle", "EMPTY") {}
  ~GraphEmptyNode() {}

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphEmptyNode& operator=(const GraphEmptyNode&) = delete;

  GraphNode* clone() const override { return new GraphEmptyNode(*this); }

  bool GraphCaptureEnabled() override { return true; }

  // submitMarker -> dispatchBarrierPacket writes directly to the HSA ring buffer,
  // bypassing dispatchAqlPacket (the capture intercept), so no packet reaches
  // gpuPackets_ via the Marker path.  Allocate a NOP barrier directly instead so
  // BuildSyncPlan can embed the completion signal on it.
  hipError_t CaptureAndFormPacket(GraphKernelArgManager*,
                                  std::vector<uint8_t*>* batchPackets,
                                  std::vector<const std::string*>* batchKernelNames,
                                  std::vector<uint8_t*>* batchMetadataPackets,
                                  bool /*reuseKernargSlots*/ = true) override {
    for (auto* p : gpuPackets_) { delete[] p; }
    gpuPackets_.clear();

    uint8_t* barrier = g_devices[dev_id_]->devices()[0]->CreateBarrierPacket(0);
    gpuPackets_.push_back(barrier);

    if (batchPackets != nullptr && batchKernelNames != nullptr) {
      batchPackets->push_back(barrier);
      batchKernelNames->push_back(nullptr);
      if (batchMetadataPackets != nullptr) batchMetadataPackets->push_back(nullptr);
    }
    return hipSuccess;
  }

  hipError_t CreateCommand(hip::Stream* stream) override {
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    // If just one stream was forced for the execution, then the barrier can be skipped
    if (DEBUG_HIP_FORCE_GRAPH_QUEUES != 1) {
      amd::Command::EventWaitList waitList;
      commands_.reserve(1);
      amd::Command* command = new amd::Marker(*stream, !kMarkerDisableFlush, waitList);
      commands_.emplace_back(command);
    }
    return hipSuccess;
  }
};

// ================================================================================================
class GraphMemAllocNode final : public GraphNode {
  hipMemAllocNodeParams node_params_;  // Node parameters for memory allocation
  amd::Memory* va_ = nullptr;          // Memory object, which holds a virtual address
  bool mapped_ = false;                // True after first successful VA map with matching free
  void* phys_ptr_ = nullptr;           // Physical memory dev_ptr for targeted FindMemory reuse
  // True iff submit() called IncrementRefCount for this node (same-exec pair).
  // ReleaseCachedMapping calls DecrementRefCount only when this is set, to avoid underflowing
  // pool refcount_ for cross-exec allocs where IncrementRefCount was never called.
  bool has_matching_free_ = false;

  // Derive the new class for VirtualMapCommand,
  // so runtime can allocate memory during the execution of command
  class VirtualMemAllocNode : public amd::VirtualMapCommand {
   public:
    VirtualMemAllocNode(amd::HostQueue& queue, const amd::Event::EventWaitList& eventWaitList,
                        amd::Memory* va, size_t size, amd::Memory* memory, Graph* graph,
                        bool* mapped_ref, void** phys_ptr_ref, bool* has_matching_free_ref)
        : VirtualMapCommand(queue, eventWaitList, va->getSvmPtr(), size, memory),
          va_(va),
          graph_(graph),
          mapped_ref_(mapped_ref),
          phys_ptr_ref_(phys_ptr_ref),
          has_matching_free_ref_(has_matching_free_ref) {}

    virtual void submit(device::VirtualDevice& device) final {
      size_t aligned_size = 0;
      bool relaunch = false;
      bool remap_needed = false;
      bool busy_reuse = false;
      void* dptr = nullptr;
      {
        amd::ScopedLock lock(AMD_DIRECT_DISPATCH ? nullptr : &WorkerThreadLock_);
        const auto& dev_info = queue()->device().info();
        aligned_size = amd::alignUp(size_, dev_info.virtualMemAllocGranularityRecommended_);
        relaunch = *mapped_ref_;

        // On first launch remove stale VA reference; on re-launch sub_obj must persist
        if (!relaunch) {
          if (amd::MemObjMap::FindMemObj(va_->getSvmPtr())) {
            amd::MemObjMap::RemoveMemObj(va_->getSvmPtr());
          }
        }

        // If VA is still mapped to P1 and P1 is still in busy_heap_ AND this exec still
        // owns the alloc (the cross-exec FreeNode hasn't run yet), skip allocation and remap.
        // The va_alloc_owner_ guard prevents reusing a physical that another exec stole:
        //   Exec B (alloc+fill+free) runs → P_B freed.  Exec A takes P_B.
        //   Exec B relaunches: without the guard B would reuse P_B and corrupt A's data.
        // When ownership check fails, also clear use_phys_hint to prevent AllocateMemory
        // from returning the stolen physical through the busy-heap hint path.
        bool use_phys_hint = relaunch;
        if (relaunch) {
          size_t prev_offset = 0;
          auto* prev_phys = getMemoryObjectForCurrentDevice(*phys_ptr_ref_, prev_offset);
          if (prev_phys != nullptr &&
              graph_->Device()->GetGraphMemoryPool()->IsBusyMemory(prev_phys)) {
            amd::ScopedLock va_lock(Graph::graphSetLock_);
            auto va_it = Graph::va_alloc_owner_.find(va_->getSvmPtr());
            busy_reuse = (va_it != Graph::va_alloc_owner_.end() && va_it->second == graph_);
            if (!busy_reuse) {
              use_phys_hint = false;  // Physical was stolen; force fresh allocation
            }
          }
        }

        if (!busy_reuse) {
          // Re-launch passes phys_ptr hint so AllocateMemory can match by address;
          // first launch (or stolen-physical case) passes nullptr for fresh allocation.
          dptr = graph_->AllocateMemory(
              aligned_size, static_cast<hip::Stream*>(queue()),
              use_phys_hint ? *phys_ptr_ref_ : nullptr);
          if (dptr == nullptr) {
            LogError("Graph MemAlloc node failed to allocate device memory");
            setStatus(CL_OUT_OF_RESOURCES);
            // Report on the launching stream. Leave mapped_ref_ false so a later
            // launch retries allocation instead of treating this VA as mapped.
            static_cast<hip::Stream*>(queue())->SetAsyncError(hipErrorOutOfMemory);
            return;
          }
          size_t offset = 0;
          memory_ = getMemoryObjectForCurrentDevice(dptr, offset);
          if (!AMD_DIRECT_DISPATCH) {
            memory_->retain();
          }
          size_ = aligned_size;

          // Remap is needed on relaunch when the original physical memory was
          // reused by another consumer (another graph on different stream). In that
          // case AllocateMemory returns new physical memory and the VA must be
          // remapped from the old physical address to the new one.
          remap_needed = relaunch && (dptr != *phys_ptr_ref_);

          // Cross-exec free: if VA is no longer owned by this exec, the external
          // FreeNode (eB) already called hsa_amd_vmem_unmap on this VA when its
          // refcount dropped to 0 through FreeMemory. The MemObjMap entry may still
          // be stale. Remove it and treat this as a fresh map (not a remap) to avoid
          // submitting a second unmap on an already-unmapped VA (HSA returns 4099).
          // This also covers dptr==*phys_ptr_ref_: even if the same physical came
          // back from the pool, the VA is unmapped so we still need to map it again.
          if (relaunch) {
            bool va_owned_by_this = false;
            {
              amd::ScopedLock va_lock(Graph::graphSetLock_);
              auto va_it = Graph::va_alloc_owner_.find(va_->getSvmPtr());
              va_owned_by_this = (va_it != Graph::va_alloc_owner_.end() &&
                                   va_it->second == graph_);
            }
            if (!va_owned_by_this) {
              if (amd::MemObjMap::FindMemObj(va_->getSvmPtr())) {
                amd::MemObjMap::RemoveMemObj(va_->getSvmPtr());
              }
              remap_needed = false;
              relaunch = false;
            }
          }

          if (!relaunch || remap_needed) {
            if (remap_needed) {
              // Unmap old VA→old_phys before mapping to new physical memory.
              // Submit directly to the device (not enqueue) since we're already
              // on the queue thread inside submit(). Enqueuing would push to the
              // back of the FIFO and deadlock the non-DD queue thread.
              auto* sub_obj = amd::MemObjMap::FindMemObj(va_->getSvmPtr());
              if (sub_obj != nullptr) {
                amd::VirtualMapCommand unmap_cmd(
                    *static_cast<amd::HostQueue*>(queue()), amd::Command::EventWaitList{},
                    va_->getSvmPtr(), sub_obj->getSize(), nullptr);
                device.submitVirtualMap(unmap_cmd);
              }
            }
            VirtualMapCommand::submit(device);
          }
        }  // !busy_reuse
      }
      if (!relaunch || remap_needed) {
        amd::Memory* vaddr_sub_obj = amd::MemObjMap::FindMemObj(va_->getSvmPtr());
        assert(vaddr_sub_obj != nullptr);
        queue()->device().SetMemAccess(vaddr_sub_obj->getSvmPtr(), aligned_size,
                                       amd::Device::VmmAccess::kReadWrite);

        // Exec-local scan: has_matching_free is true only when this exec's own topoOrder_
        // contains a FreeNode for this VA. The old global IsUnmatchedAlloc() check returned
        // true when any other exec's FreeNode untracked the pointer, incorrectly marking
        // cross-exec allocs as "matched" and excluding them from memAllocNodes_/AutoFreeOnLaunch.
        bool has_matching_free = graph_->HasMatchingFreeNode(va_->getSvmPtr());
        auto* pool = graph_->Device()->GetGraphMemoryPool();
        if (has_matching_free) {
          // Same-exec pair: IncrementRefCount so the FreeNode's DecrementRefCount is balanced.
          if (remap_needed) {
            // Release the old graph's refcount claim on the stolen physical memory.
            // The old memory is in busy_heap_ (owned by whoever took it from free_heap_).
            // DecrementRefCount is lock-protected and checks both heaps.
            size_t old_offset = 0;
            auto* old_memory = getMemoryObjectForCurrentDevice(*phys_ptr_ref_, old_offset);
            if (old_memory != nullptr) {
              pool->DecrementRefCount(old_memory);
            }
          }
          pool->IncrementRefCount(memory_);
          *has_matching_free_ref_ = true;
        }
        // Always track the physical regardless of has_matching_free: AutoFreeOnLaunch needs
        // phys_ptr_ to free cross-exec allocs that have no same-exec FreeNode.
        *phys_ptr_ref_ = dptr;
        *mapped_ref_ = true;
      }

      graph_->IncrementMemAllocNodeCount();
      {
        amd::ScopedLock lock(Graph::graphSetLock_);
        Graph::va_alloc_owner_[va_->getSvmPtr()] = graph_;
      }
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM_POOL, "Graph MemAlloc execute [%p-%p], %p",
              va_->getSvmPtr(),
              reinterpret_cast<char*>(va_->getSvmPtr()) + aligned_size, memory());
    }

   private:
    amd::Memory* va_;              // Memory object with the new virtual address for mapping
    Graph* graph_;                 // Graph which allocates/maps memory
    bool* mapped_ref_;             // Pointer to owning GraphMemAllocNode::mapped_
    void** phys_ptr_ref_;          // Pointer to owning GraphMemAllocNode::phys_ptr_
    bool* has_matching_free_ref_;  // Pointer to owning GraphMemAllocNode::has_matching_free_
  };

 protected:
  // Copy constructor. This is protected to prevent accidental copies causing unexpected behaviors.
  GraphMemAllocNode(const GraphMemAllocNode& rhs) : GraphNode(rhs) {
    node_params_ = rhs.node_params_;
    if (HIP_MEM_POOL_USE_VM) {
      assert(rhs.va_ != nullptr && "Graph MemAlloc runtime can't clone an invalid node!");
      va_ = rhs.va_;
      va_->retain();
      mapped_ = rhs.mapped_;
      phys_ptr_ = rhs.phys_ptr_;
    }
  }

 public:
  GraphMemAllocNode(const hipMemAllocNodeParams* node_params)
      : GraphNode(hipGraphNodeTypeMemAlloc, "solid", "rectangle", "MEM_ALLOC") {
    node_params_ = *node_params;
  }

  virtual ~GraphMemAllocNode() final {
    if (va_ != nullptr) {
      auto graph = GetParentGraph();
      ReleaseCachedMapping(graph ? graph->Device()->GetGraphMemoryPool() : nullptr);
      if (va_->referenceCount() == 1 && graph != nullptr) {
        graph->FreeAddress(va_->getSvmPtr());
      }
      va_->release();
    }
  }

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphMemAllocNode& operator=(const GraphMemAllocNode&) = delete;

  virtual GraphNode* clone() const final { return new GraphMemAllocNode(*this); }

  // Physical allocation currently mapped at this node's address, or nullptr if the VA is unmapped.
  amd::Memory* MappedPhysMemory() const {
    // Stale VA guard: if the physical was freed externally (cross-exec FreeNode or
    // hipFreeAsync), va_alloc_owner_ won't have an entry for this VA. Return nullptr
    // so FreeNodeAllocations doesn't free a physical owned by another exec.
    {
      amd::ScopedLock lock(Graph::graphSetLock_);
      auto it = Graph::va_alloc_owner_.find(node_params_.dptr);
      if (it == Graph::va_alloc_owner_.end() || it->second != GetParentGraph()) {
        return nullptr;
      }
    }
    auto* sub_obj = amd::MemObjMap::FindMemObj(node_params_.dptr);
    return (sub_obj != nullptr) ? sub_obj->getUserData().phys_mem_obj : nullptr;
  }

  void ReleaseCachedMapping(MemoryPool* pool, hip::Stream* launch_stream = nullptr) {
    if (!mapped_) return;
    // Stale VA guard: if the physical was externally freed (cross-exec FreeNode ran before
    // AutoFreeOnLaunch), skip the unmap command and DecrementRefCount to avoid double-free.
    {
      amd::ScopedLock lock(Graph::graphSetLock_);
      auto it = Graph::va_alloc_owner_.find(node_params_.dptr);
      if (it == Graph::va_alloc_owner_.end() || it->second != GetParentGraph()) {
        mapped_ = false;
        phys_ptr_ = nullptr;
        return;
      }
    }
    auto sub_obj = amd::MemObjMap::FindMemObj(node_params_.dptr);
    if (sub_obj != nullptr) {
      auto* phys = sub_obj->getUserData().phys_mem_obj;
      hip::Stream* stream = launch_stream;
      if (stream == nullptr) {
        auto device_id = phys ? phys->getUserData().deviceId : 0;
        // wait=false: skip WaitActiveStreams — not needed since GPU is already done
        // when called from the async events loop callback (DecrementRefCount), and
        // waiting deadlocks if called from the async events loop thread.
        stream = g_devices[device_id]->NullStream(false);
      }
      auto cmd = new amd::VirtualMapCommand(
          *stream, amd::Command::EventWaitList{},
          node_params_.dptr, sub_obj->getSize(), nullptr);
      cmd->enqueue();
      if (!AMD_DIRECT_DISPATCH) {
        cmd->awaitCompletion();
      }
      cmd->release();
      if (phys != nullptr) {
        if (has_matching_free_) {
          // Same-exec pair: balance IncrementRefCount called in submit().
          if (pool != nullptr) pool->DecrementRefCount(phys);
        } else {
          // Cross-exec alloc: IncrementRefCount was never called in submit(), so
          // DecrementRefCount would underflow refcount_ from 0 → 0xFFFFFFFF,
          // corrupting the pool and leaking the physical forever.
          // The VA is already unmapped above; clear vaddr_mem_obj so FreeMemory's
          // "refcount==0 → HSA unmap" branch does not issue a second unmap on the
          // same VA (which would return HSA error 4099 / heap corruption).
          phys->getUserData().vaddr_mem_obj = nullptr;
        }
      }
    }
    mapped_ = false;
    phys_ptr_ = nullptr;
  }

  virtual hipError_t CreateCommand(hip::Stream* stream) final {
    auto error = GraphNode::CreateCommand(stream);
    if (!HIP_MEM_POOL_USE_VM) {
      (void)Execute(stream_);
    } else {
      auto graph = GetParentGraph();
      if (graph != nullptr) {
        assert(va_ != nullptr && "Runtime can't create a command for an invalid node!");
        stream->GetDevice()->GetGraphMemoryPool()->SetGraphInUse();
        // Create command for memory mapping
        auto cmd = new VirtualMemAllocNode(*stream, amd::Event::EventWaitList{}, va_,
                                           node_params_.bytesize, nullptr, graph,
                                           &mapped_, &phys_ptr_, &has_matching_free_);
        commands_.push_back(cmd);
        {
          amd::ScopedLock lock(AMD_DIRECT_DISPATCH ? nullptr : &WorkerThreadLock_);
          size_t offset = 0;
          // Check if memory was already added after first reserve
          if (getMemoryObjectForCurrentDevice(node_params_.dptr, offset) == nullptr) {
            // Map VA in the accessible space because the graph execution still has
            // pointers validation and must find a valid object
            // @note: Memory can be released outside of the graph and
            // runtime can't keep a valid mapping since it doesn't know if the graph will
            // be executed again
            amd::MemObjMap::AddMemObj(node_params_.dptr, va_);
          }
        }
        ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM_POOL, "Graph MemAlloc create: %p", node_params_.dptr);
      }
    }
    return error;
  }

  hipError_t EnqueueCommands(hip::Stream* stream) final {
    hipError_t status = hipSuccess;
    for (auto& command : commands_) {
      command->enqueue();
      if (AMD_DIRECT_DISPATCH && command->status() == CL_OUT_OF_RESOURCES) {
        status = hipErrorOutOfMemory;
      }
      command->release();
    }
    return status;
  }

  void* ReserveAddress() {
    auto graph = GetParentGraph();
    if (graph != nullptr) {
      node_params_.dptr = graph->ReserveAddress(node_params_.bytesize);
      if (node_params_.dptr != nullptr) {
        // Find VA and map in the accessible space so capture can find a valid object
        va_ = amd::MemObjMap::FindVirtualMemObj(node_params_.dptr);
        amd::MemObjMap::AddMemObj(node_params_.dptr, va_);
      }
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM_POOL, "Graph MemAlloc reserve VA: %p", node_params_.dptr);
    }
    return node_params_.dptr;
  }

  [[nodiscard]] void* Execute(hip::Stream* stream = nullptr) {
    auto graph = GetParentGraph();
    if (graph != nullptr) {
      // The node creation requires to return a valid address, however FreeNode can't
      // free memory on creation because it doesn't have any execution point yet. Thus
      // the code below makes sure memory won't be recreated on the first execution of the graph
      if ((node_params_.dptr == nullptr) || !graph->ProbeMemory(node_params_.dptr)) {
        auto dptr = graph->AllocateMemory(node_params_.bytesize, stream, node_params_.dptr);
        if ((node_params_.dptr != nullptr) && (node_params_.dptr != dptr)) {
          LogPrintfError("Ptr mismatch in graph mem alloc %p != %p", node_params_.dptr, dptr);
        }
        node_params_.dptr = dptr;
      }
    }
    return node_params_.dptr;
  }

  void GetParams(hipMemAllocNodeParams* params) const {
    std::memcpy(params, &node_params_, sizeof(hipMemAllocNodeParams));
  }

  void* GetDptr() const { return node_params_.dptr; }
};

// ================================================================================================
class GraphMemFreeNode : public GraphNode {
  void* device_ptr_;  // Device pointer of the freed memory

  // Derive the new class for VirtualMap command, since runtime has to free
  // real allocation after unmap is complete
  class VirtualMemFreeNode : public amd::VirtualMapCommand {
   public:
    VirtualMemFreeNode(Graph* graph, int device_id, amd::HostQueue& queue,
                       const amd::Event::EventWaitList& eventWaitList, void* ptr, size_t size,
                       amd::Memory* memory)
        : VirtualMapCommand(queue, eventWaitList, ptr, size, memory),
          graph_(graph),
          device_id_(device_id) {}

    virtual void submit(device::VirtualDevice& device) final {
      auto vaddr_sub_obj = amd::MemObjMap::FindMemObj(ptr());
      assert(vaddr_sub_obj != nullptr);
      amd::Memory* phys_mem_obj = vaddr_sub_obj->getUserData().phys_mem_obj;
      assert(phys_mem_obj != nullptr);
      // Skip HW unmap: sub_obj, HSA mapping, and MemObjMap entry persist for reuse
      // The refcount > 0 guard in MemoryPool::FreeMemory also skips VA unmap
      if (!AMD_DIRECT_DISPATCH) {
        hip::setCurrentDevice(device_id_);
      }
      auto device_id = phys_mem_obj->getUserData().deviceId;
      // event markers enqueued by FreeMemory is not required in graph path
      // on non DD path. Its causing deadlock in command queue thread.
      // Graph Packet Batch is already ensuring barriers packets are added
      // before/after the AQL packet batch.
      bool kSkipEvent =  !AMD_DIRECT_DISPATCH;
      if (!g_devices[device_id]->FreeMemory(phys_mem_obj,
              static_cast<hip::Stream*>(queue()), nullptr, kSkipEvent)) {
        // Expected in cross-exec AutoFreeOnLaunch races; not an error.
        ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM_POOL,
                "Graph MemFree: memory already freed (concurrent AutoFreeOnLaunch?)");
      }
      // For cross-exec alloc/free: decrement the alloc exec's counter, not this exec's.
      // va_alloc_owner_ maps the VA dptr to the graph that called IncrementMemAllocNodeCount.
      {
        Graph* alloc_graph = nullptr;
        amd::ScopedLock lock(Graph::graphSetLock_);
        auto it = Graph::va_alloc_owner_.find(const_cast<void*>(ptr()));
        if (it != Graph::va_alloc_owner_.end()) {
          alloc_graph = it->second;
          // Only erase for cross-exec case. For same-exec (alloc_graph == graph_),
          // keep the entry so the busy_reuse ownership check in the next AllocNode
          // launch can still find it and set busy_reuse = true.
          if (alloc_graph != graph_) {
            Graph::va_alloc_owner_.erase(it);
          }
          // Safety: verify alloc_graph wasn't destroyed between AllocNode and FreeNode.
          if (!Graph::graphSet_.count(alloc_graph)) alloc_graph = nullptr;
        }
        if (alloc_graph != nullptr) {
          alloc_graph->DecrementMemAllocNodeCount();
        } else {
          graph_->DecrementMemAllocNodeCount();
        }
      }
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM_POOL, "Graph MemFree execute: %p, %p", ptr(),
              vaddr_sub_obj);
    }

   private:
    Graph* graph_;   // Graph, which has the execution of this command
    int device_id_;  // Device ID where this command is executed
  };

 protected:
  // Copy constructor is needed for cloning the node, but it should not be used for any other
  // purpose. To prevent accidental misuse, the copy-assignment operator is deleted.
  GraphMemFreeNode(const GraphMemFreeNode& rhs) : GraphNode(rhs) { device_ptr_ = rhs.device_ptr_; }

 public:
  GraphMemFreeNode(void* dptr)
      : GraphNode(hipGraphNodeTypeMemFree, "solid", "rectangle", "MEM_FREE"), device_ptr_(dptr) {}

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphMemFreeNode& operator=(const GraphMemFreeNode&) = delete;

  virtual GraphNode* clone() const final { return new GraphMemFreeNode(*this); }

  virtual hipError_t CreateCommand(hip::Stream* stream) final {
    auto error = GraphNode::CreateCommand(stream);
    if (!HIP_MEM_POOL_USE_VM) {
      (void)Execute(stream_);
    } else {
      auto graph = GetParentGraph();
      if (graph != nullptr) {
        const auto& dev_info = stream->device().info();
        auto va = amd::MemObjMap::FindVirtualMemObj(device_ptr_);
        // Unmap virtual address from memory
        amd::Command* cmd = new VirtualMemFreeNode(
            graph, stream->DeviceId(), *stream, amd::Command::EventWaitList{}, device_ptr_,
            amd::alignUp(va->getSize(), dev_info.virtualMemAllocGranularityRecommended_), nullptr);
        commands_.push_back(cmd);
        ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM_POOL, "Graph FreeMem create: %p", device_ptr_);
      }
    }
    return error;
  }

  void Execute(hip::Stream* stream) {
    auto graph = GetParentGraph();
    if (graph != nullptr) {
      graph->FreeMemory(device_ptr_, stream);
    }
  }

  void GetParams(void** params) const { *params = device_ptr_; }
  void* GetDevicePtr() const { return device_ptr_; }
};

// Defined here so it can static_cast to GraphMemFreeNode.
inline bool Graph::HasMatchingFreeNode(void* dptr) const {
  for (auto* node : vertices_) {
    if (node->GetType() == hipGraphNodeTypeMemFree &&
        static_cast<GraphMemFreeNode*>(node)->GetDevicePtr() == dptr) {
      return true;
    }
  }
  return false;
}

class GraphDrvMemcpyNode : public GraphNode {
  HIP_MEMCPY3D copyParams_;

 protected:
  // Copy constructor is needed for cloning the node, but it should not be used for any other
  // purpose. To prevent accidental misuse, the copy-assignment operator is deleted.
  GraphDrvMemcpyNode(const GraphDrvMemcpyNode& rhs) : GraphNode(rhs) {
    copyParams_ = rhs.copyParams_;
  }

 public:
  GraphDrvMemcpyNode(const HIP_MEMCPY3D* pCopyParams)
      : GraphNode(hipGraphNodeTypeMemcpy, "solid", "trapezium", "MEMCPY") {
    copyParams_ = *pCopyParams;
  }
  ~GraphDrvMemcpyNode() {}

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphDrvMemcpyNode& operator=(const GraphDrvMemcpyNode&) = delete;

  GraphNode* clone() const override { return new GraphDrvMemcpyNode(*this); }

  GraphMemcpyNodeKind GetMemcpyNodeKind() const override { return GraphMemcpyNodeKind::Driver; }

  hipError_t CreateCommand(hip::Stream* stream) override {
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    if (!isEnabled_ || (copyParams_.srcMemoryType == hipMemoryTypeHost &&
                        copyParams_.dstMemoryType == hipMemoryTypeHost &&
                        IsHtoHMemcpy(copyParams_.dstHost, copyParams_.srcHost))) {
      return hipSuccess;
    }
    commands_.reserve(1);
    amd::Command* command;
    status = ihipGetMemcpyParam3DCommand(command, &copyParams_, stream);
    commands_.emplace_back(command);
    return status;
  }

  hipError_t EnqueueCommands(hip::Stream* stream) override {
    bool isHtoH = false;
    if (copyParams_.srcMemoryType == hipMemoryTypeHost &&
        copyParams_.dstMemoryType == hipMemoryTypeHost &&
        IsHtoHMemcpy(copyParams_.dstHost, copyParams_.srcHost)) {
      isHtoH = true;
    }
    if (isEnabled_ && isHtoH) {
      ihipHtoHMemcpy(copyParams_.dstHost, copyParams_.srcHost,
                     copyParams_.WidthInBytes * copyParams_.Height * copyParams_.Depth, *stream);
      return hipSuccess;
    }
    return GraphNode::EnqueueCommands(stream);
  }

  void GetParams(HIP_MEMCPY3D* params) { std::memcpy(params, &copyParams_, sizeof(HIP_MEMCPY3D)); }
  bool HasSameParams(const GraphNode* node) const override {
    if (node->GetMemcpyNodeKind() != GetMemcpyNodeKind()) {
      return false;
    }
    const GraphDrvMemcpyNode* other = static_cast<const GraphDrvMemcpyNode*>(node);
    const HIP_MEMCPY3D& l = copyParams_;
    const HIP_MEMCPY3D& r = other->copyParams_;
    return l.srcXInBytes == r.srcXInBytes && l.srcY == r.srcY && l.srcZ == r.srcZ &&
           l.srcLOD == r.srcLOD && l.srcMemoryType == r.srcMemoryType &&
           l.srcHost == r.srcHost && l.srcDevice == r.srcDevice && l.srcArray == r.srcArray &&
           l.srcPitch == r.srcPitch && l.srcHeight == r.srcHeight &&
           l.dstXInBytes == r.dstXInBytes && l.dstY == r.dstY && l.dstZ == r.dstZ &&
           l.dstLOD == r.dstLOD && l.dstMemoryType == r.dstMemoryType &&
           l.dstHost == r.dstHost && l.dstDevice == r.dstDevice && l.dstArray == r.dstArray &&
           l.dstPitch == r.dstPitch && l.dstHeight == r.dstHeight &&
           l.WidthInBytes == r.WidthInBytes && l.Height == r.Height && l.Depth == r.Depth;
  }
  hipError_t SetParams(const HIP_MEMCPY3D* params) {
    hipError_t status = ValidateParams(params);
    if (status != hipSuccess) {
      return status;
    }
    std::memcpy(&copyParams_, params, sizeof(HIP_MEMCPY3D));
    return hipSuccess;
  }
  hipError_t SetParams(GraphNode* node) override {
    if (node->GetMemcpyNodeKind() != GetMemcpyNodeKind()) {
      return hipErrorInvalidValue;
    }
    const GraphDrvMemcpyNode* memcpyNode = static_cast<GraphDrvMemcpyNode const*>(node);
    return SetParams(&memcpyNode->copyParams_);
  }
  // ToDo: use this when commands are cloned and command params are to be updated
  hipError_t ValidateParams(const HIP_MEMCPY3D* pNodeParams) {
    hipError_t status = ihipDrvMemcpy3D_validate(pNodeParams);
    if (status != hipSuccess) {
      return status;
    }
    return hipSuccess;
  }
};

class hipGraphExternalSemSignalNode : public GraphNode {
  hipExternalSemaphoreSignalNodeParams externalSemaphorNodeParam_;

 protected:
  // Copy constructor is needed for cloning the node, but it should not be used for any other
  // purpose. To prevent accidental misuse, the copy-assignment operator is deleted.
  hipGraphExternalSemSignalNode(const hipGraphExternalSemSignalNode& rhs) : GraphNode(rhs) {
    externalSemaphorNodeParam_ = rhs.externalSemaphorNodeParam_;
  }

 public:
  hipGraphExternalSemSignalNode(const hipExternalSemaphoreSignalNodeParams* pNodeParams)
      : GraphNode(hipGraphNodeTypeExtSemaphoreSignal, "solid", "rectangle",
                  "EXTERNAL_SEMAPHORE_SIGNAL") {
    externalSemaphorNodeParam_ = *pNodeParams;
  }

  ~hipGraphExternalSemSignalNode() {}

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  hipGraphExternalSemSignalNode& operator=(const hipGraphExternalSemSignalNode&) = delete;

  GraphNode* clone() const override { return new hipGraphExternalSemSignalNode(*this); }

  hipError_t CreateCommand(hip::Stream* stream) override {
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    unsigned int numExtSems = externalSemaphorNodeParam_.numExtSems;
    commands_.reserve(numExtSems);
    for (unsigned int i = 0; i < numExtSems; i++) {
      if (externalSemaphorNodeParam_.extSemArray[i] != nullptr) {
        amd::ExternalSemaphoreCmd* command = new amd::ExternalSemaphoreCmd(
            *stream, externalSemaphorNodeParam_.extSemArray[i],
            externalSemaphorNodeParam_.paramsArray[i].params.fence.value,
            amd::ExternalSemaphoreCmd::COMMAND_SIGNAL_EXTSEMAPHORE);
        commands_.emplace_back(command);
      } else {
        return hipErrorInvalidValue;
      }
    }
    return hipSuccess;
  }

  void GetParams(hipExternalSemaphoreSignalNodeParams* pNodeParams) const {
    std::memcpy(pNodeParams, &externalSemaphorNodeParam_,
                sizeof(hipExternalSemaphoreSignalNodeParams));
  }

  using GraphNode::SetParams;
  hipError_t SetParams(const hipExternalSemaphoreSignalNodeParams* pNodeParams) {
    std::memcpy(&externalSemaphorNodeParam_, pNodeParams,
                sizeof(hipExternalSemaphoreSignalNodeParams));
    return hipSuccess;
  }

  hipError_t SetParams(GraphNode* node) override {
    const hipGraphExternalSemSignalNode* other =
        static_cast<hipGraphExternalSemSignalNode const*>(node);
    return SetParams(&other->externalSemaphorNodeParam_);
  }
};

class hipGraphExternalSemWaitNode : public GraphNode {
  hipExternalSemaphoreWaitNodeParams externalSemaphorNodeParam_;

 protected:
  // Copy constructor is needed for cloning the node, but it should not be used for any other
  // purpose. To prevent accidental misuse, the copy-assignment operator is deleted.
  hipGraphExternalSemWaitNode(const hipGraphExternalSemWaitNode& rhs) : GraphNode(rhs) {
    externalSemaphorNodeParam_ = rhs.externalSemaphorNodeParam_;
  }

 public:
  hipGraphExternalSemWaitNode(const hipExternalSemaphoreWaitNodeParams* pNodeParams)
      : GraphNode(hipGraphNodeTypeExtSemaphoreWait, "solid", "rectangle",
                  "EXTERNAL_SEMAPHORE_WAIT") {
    externalSemaphorNodeParam_ = *pNodeParams;
  }

  ~hipGraphExternalSemWaitNode() {}

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  hipGraphExternalSemWaitNode& operator=(const hipGraphExternalSemWaitNode&) = delete;

  GraphNode* clone() const override { return new hipGraphExternalSemWaitNode(*this); }

  hipError_t CreateCommand(hip::Stream* stream) override {
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    unsigned int numExtSems = externalSemaphorNodeParam_.numExtSems;
    commands_.reserve(numExtSems);
    for (unsigned int i = 0; i < numExtSems; i++) {
      if (externalSemaphorNodeParam_.extSemArray[i] != nullptr) {
        amd::ExternalSemaphoreCmd* command = new amd::ExternalSemaphoreCmd(
            *stream, externalSemaphorNodeParam_.extSemArray[i],
            externalSemaphorNodeParam_.paramsArray[i].params.fence.value,
            amd::ExternalSemaphoreCmd::COMMAND_WAIT_EXTSEMAPHORE);
        commands_.emplace_back(command);
      } else {
        return hipErrorInvalidValue;
      }
    }
    return hipSuccess;
  }

  void GetParams(hipExternalSemaphoreWaitNodeParams* pNodeParams) const {
    std::memcpy(pNodeParams, &externalSemaphorNodeParam_,
                sizeof(hipExternalSemaphoreWaitNodeParams));
  }

  using GraphNode::SetParams;
  hipError_t SetParams(const hipExternalSemaphoreWaitNodeParams* pNodeParams) {
    std::memcpy(&externalSemaphorNodeParam_, pNodeParams,
                sizeof(hipExternalSemaphoreWaitNodeParams));
    return hipSuccess;
  }

  hipError_t SetParams(GraphNode* node) override {
    const hipGraphExternalSemWaitNode* other =
        static_cast<hipGraphExternalSemWaitNode const*>(node);
    return SetParams(&other->externalSemaphorNodeParam_);
  }
};

class hipGraphBatchMemOpNode : public GraphNode {
  hipBatchMemOpNodeParams batchMemOpNodeParam_;

  void copyParams(const hipBatchMemOpNodeParams* src) {
    delete[] batchMemOpNodeParam_.paramArray;
    batchMemOpNodeParam_ = *src;
    if (src->paramArray && src->count > 0) {
      // Deep-copy paramArray — caller's array may be freed before graph replay.
      batchMemOpNodeParam_.paramArray = new hipStreamBatchMemOpParams[src->count];
      std::memcpy(batchMemOpNodeParam_.paramArray, src->paramArray,
                  src->count * sizeof(hipStreamBatchMemOpParams));
    }
  }

 protected:
  // Copy constructor is needed for cloning the node, but it should not be used for any other
  // purpose. To prevent accidental misuse, the copy-assignment operator is deleted.
  hipGraphBatchMemOpNode(const hipGraphBatchMemOpNode& rhs) : GraphNode(rhs) {
    batchMemOpNodeParam_.paramArray = nullptr;
    copyParams(&rhs.batchMemOpNodeParam_);
  }

 public:
  hipGraphBatchMemOpNode(const hipBatchMemOpNodeParams* pNodeParams)
      : GraphNode(hipGraphNodeTypeBatchMemOp, "solid", "rectangle", "BATCH_MEM_OP_NODE") {
    batchMemOpNodeParam_.paramArray = nullptr;
    copyParams(pNodeParams);
  }
  ~hipGraphBatchMemOpNode() { delete[] batchMemOpNodeParam_.paramArray; }

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  hipGraphBatchMemOpNode& operator=(const hipGraphBatchMemOpNode&) = delete;

  GraphNode* clone() const override { return new hipGraphBatchMemOpNode(*this); }

  virtual bool GraphCaptureEnabled() override { return true; }

  hipError_t CreateCommand(hip::Stream* stream) override {
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    amd::Command::EventWaitList waitList;
    amd::BatchMemoryOperationCommand* command = new amd::BatchMemoryOperationCommand(
        *stream, ROCCLR_COMMAND_BATCH_STREAM, batchMemOpNodeParam_.count,
        batchMemOpNodeParam_.flags, waitList, batchMemOpNodeParam_.paramArray,
        sizeof(hipStreamBatchMemOpParams));
    commands_.emplace_back(command);
    return hipSuccess;
  }

  void GetParams(hipBatchMemOpNodeParams* pNodeParams) const {
    std::memcpy(pNodeParams, &batchMemOpNodeParam_, sizeof(hipBatchMemOpNodeParams));
  }

  using GraphNode::SetParams;
  hipError_t SetParams(const hipBatchMemOpNodeParams* pNodeParams) {
    copyParams(pNodeParams);
    return hipSuccess;
  }

  bool HasSameParams(const GraphNode* node) const override {
    const hipGraphBatchMemOpNode* other = static_cast<const hipGraphBatchMemOpNode*>(node);
    const hipBatchMemOpNodeParams& l = batchMemOpNodeParam_;
    const hipBatchMemOpNodeParams& r = other->batchMemOpNodeParam_;
    return l.ctx == r.ctx && l.count == r.count && l.flags == r.flags &&
           l.paramArray != nullptr && r.paramArray != nullptr &&
           std::memcmp(l.paramArray, r.paramArray,
                       l.count * sizeof(hipStreamBatchMemOpParams)) == 0;
  }

  hipError_t SetParams(GraphNode* node) override {
    const hipGraphBatchMemOpNode* other = static_cast<hipGraphBatchMemOpNode const*>(node);
    return SetParams(&other->batchMemOpNodeParam_);
  }
};

// A hipMemcpyBatchAsync batch as a single node. The batch is submitted as one or more
// amd::Batch*MemoryCommand, so the copies within it are unordered with respect to each other.
class GraphMemcpyBatchNode : public GraphNode {
  std::vector<void*> dsts_;
  std::vector<void*> srcs_;
  std::vector<size_t> sizes_;
  std::vector<hipMemcpyAttributes> attrs_;
  std::vector<size_t> attrsIdxs_;

  void copyParams(const hipMemcpyBatchNodeParams* params) {
    // Deep-copy every array: the caller's storage may be freed before the graph is launched.
    dsts_.assign(params->dsts, params->dsts + params->count);
    srcs_.assign(params->srcs, params->srcs + params->count);
    sizes_.assign(params->sizes, params->sizes + params->count);
    if (params->numAttrs > 0) {
      attrs_.assign(params->attrs, params->attrs + params->numAttrs);
      attrsIdxs_.assign(params->attrsIdxs, params->attrsIdxs + params->numAttrs);
    } else {
      attrs_.clear();
      attrsIdxs_.clear();
    }
  }

  // The count and the attributes are fixed once the node is instantiated; only the pointers and
  // sizes may change. hipMemcpyAttributes carries hint fields, so it is compared bytewise.
  bool HasSameBatchLayout(size_t count, const hipMemcpyAttributes* attrs, const size_t* attrsIdxs,
                          size_t numAttrs) const {
    return count == sizes_.size() && numAttrs == attrs_.size() &&
           (numAttrs == 0 ||
            (std::memcmp(attrs, attrs_.data(), numAttrs * sizeof(hipMemcpyAttributes)) == 0 &&
             std::equal(attrsIdxs, attrsIdxs + numAttrs, attrsIdxs_.begin())));
  }

 protected:
  // Copy constructor is needed for cloning the node, but it should not be used for any other
  // purpose. To prevent accidental misuse, the copy-assignment operator is deleted.
  GraphMemcpyBatchNode(const GraphMemcpyBatchNode& rhs)
      : GraphNode(rhs),
        dsts_(rhs.dsts_),
        srcs_(rhs.srcs_),
        sizes_(rhs.sizes_),
        attrs_(rhs.attrs_),
        attrsIdxs_(rhs.attrsIdxs_) {}

 public:
  GraphMemcpyBatchNode(const hipMemcpyBatchNodeParams* params)
      : GraphNode(hipGraphNodeTypeMemcpyBatch, "solid", "rectangle", "MEMCPY_BATCH_NODE") {
    copyParams(params);
  }

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphMemcpyBatchNode& operator=(const GraphMemcpyBatchNode&) = delete;

  GraphNode* clone() const override { return new GraphMemcpyBatchNode(*this); }

  hipError_t CreateCommand(hip::Stream* stream) override {
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    std::vector<hipExtMemcpyAttributes> extAttrs =
        ihipToExtMemcpyAttributes(attrs_.empty() ? nullptr : attrs_.data(), attrs_.size());
    return ihipMemcpyBatchCreateCommands(
        dsts_.data(), srcs_.data(), sizes_.data(), /*sizesDst=*/nullptr, /*waits=*/nullptr,
        /*signals=*/nullptr, sizes_.size(), extAttrs.empty() ? nullptr : extAttrs.data(),
        attrsIdxs_.empty() ? nullptr : attrsIdxs_.data(), attrs_.size(), *stream, commands_);
  }

  // The returned arrays alias the node's own storage: they stay valid until the node is destroyed
  // or its parameters are set.
  void GetParams(hipMemcpyBatchNodeParams* params) {
    params->count = sizes_.size();
    params->dsts = dsts_.data();
    params->srcs = srcs_.data();
    params->sizes = sizes_.data();
    params->attrs = attrs_.empty() ? nullptr : attrs_.data();
    params->attrsIdxs = attrsIdxs_.empty() ? nullptr : attrsIdxs_.data();
    params->numAttrs = attrs_.size();
    params->ctx = nullptr;
  }

  // With exec, the parameters update an instantiated node, which only accepts new pointers and
  // sizes.
  hipError_t SetParams(const hipMemcpyBatchNodeParams* params, bool exec) {
    if (exec &&
        !HasSameBatchLayout(params->count, params->attrs, params->attrsIdxs, params->numAttrs)) {
      return hipErrorInvalidValue;
    }
    copyParams(params);
    return hipSuccess;
  }

  // Used by hipGraphExecUpdate to copy the updated graph node's parameters onto the executable
  // node, under the same rule as hipGraphExecNodeSetParams.
  hipError_t SetParams(GraphNode* node) override {
    const GraphMemcpyBatchNode* batchNode = static_cast<const GraphMemcpyBatchNode*>(node);
    if (!HasSameBatchLayout(batchNode->sizes_.size(), batchNode->attrs_.data(),
                            batchNode->attrsIdxs_.data(), batchNode->attrs_.size())) {
      return hipErrorInvalidValue;
    }
    dsts_ = batchNode->dsts_;
    srcs_ = batchNode->srcs_;
    sizes_ = batchNode->sizes_;
    return hipSuccess;
  }

  bool HasSameParams(const GraphNode* node) const override {
    const GraphMemcpyBatchNode* batchNode = static_cast<const GraphMemcpyBatchNode*>(node);
    return dsts_ == batchNode->dsts_ && srcs_ == batchNode->srcs_ &&
           sizes_ == batchNode->sizes_ &&
           HasSameBatchLayout(batchNode->sizes_.size(), batchNode->attrs_.data(),
                              batchNode->attrsIdxs_.data(), batchNode->attrs_.size());
  }

  virtual std::string GetLabel(hipGraphDebugDotFlags flag) override {
    size_t total_bytes = 0;
    for (size_t size : sizes_) {
      total_bytes += size;
    }
    std::string label = std::to_string(GetID()) + "\n" + label_ + "\n" +
                        std::to_string(sizes_.size()) + " copies, " +
                        std::to_string(total_bytes) + " bytes";
    if (flag == hipGraphDebugDotFlagsMemcpyBatchNodeParams ||
        flag == hipGraphDebugDotFlagsVerbose) {
      char entry[128];
      for (size_t copy_idx = 0; copy_idx < sizes_.size(); ++copy_idx) {
        snprintf(entry, sizeof(entry), "\n[%zu] %p -> %p, %zu bytes", copy_idx, srcs_[copy_idx],
                 dsts_[copy_idx], sizes_[copy_idx]);
        label += entry;
      }
    }
    return label;
  }
};

// A batch of 1D copies executed as a single node. The batch is submitted as one or more
// amd::Batch*MemoryCommand, so the copies within it are unordered with respect to each other
// unless an entry waits, as for hipExtMemcpyBatchAsync.
class GraphExtMemcpyBatchNode : public GraphNode {
  std::vector<void*> dsts_;
  std::vector<void*> srcs_;
  std::vector<size_t> sizes_;
  std::vector<size_t> sizesDst_;
  std::vector<hipExtMemcpyWait> waits_;
  std::vector<hipExtMemcpySignal> signals_;
  std::vector<hipExtMemcpyAttributes> attrs_;
  std::vector<size_t> attrsIdxs_;

  // Optional per-entry arrays are empty when the caller passed NULL.
  template <typename Entry>
  static void copyOptional(std::vector<Entry>& storage, const Entry* entries, size_t count) {
    if (entries != nullptr) {
      storage.assign(entries, entries + count);
    } else {
      storage.clear();
    }
  }

  template <typename Entry>
  static Entry* dataOrNull(std::vector<Entry>& storage) {
    return storage.empty() ? nullptr : storage.data();
  }

  // The structs carry reserved fields, so compare them bytewise.
  template <typename Entry>
  static bool sameBytes(const std::vector<Entry>& lhs, const std::vector<Entry>& rhs) {
    return lhs.size() == rhs.size() &&
           (lhs.empty() || std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(Entry)) == 0);
  }

  void copyParams(const hipExtMemcpyBatchNodeParams* params) {
    // Deep-copy every array: the caller's storage may be freed before the graph is launched.
    dsts_.assign(params->dsts, params->dsts + params->count);
    srcs_.assign(params->srcs, params->srcs + params->count);
    sizes_.assign(params->sizes, params->sizes + params->count);
    copyOptional(sizesDst_, params->sizesDst, params->count);
    copyOptional(waits_, params->waits, params->count);
    copyOptional(signals_, params->signals, params->count);
    if (params->numAttrs > 0) {
      attrs_.assign(params->attrs, params->attrs + params->numAttrs);
      attrsIdxs_.assign(params->attrsIdxs, params->attrsIdxs + params->numAttrs);
    } else {
      attrs_.clear();
      attrsIdxs_.clear();
    }
  }

 protected:
  // Copy constructor is needed for cloning the node, but it should not be used for any other
  // purpose. To prevent accidental misuse, the copy-assignment operator is deleted.
  GraphExtMemcpyBatchNode(const GraphExtMemcpyBatchNode& rhs)
      : GraphNode(rhs),
        dsts_(rhs.dsts_),
        srcs_(rhs.srcs_),
        sizes_(rhs.sizes_),
        sizesDst_(rhs.sizesDst_),
        waits_(rhs.waits_),
        signals_(rhs.signals_),
        attrs_(rhs.attrs_),
        attrsIdxs_(rhs.attrsIdxs_) {}

 public:
  GraphExtMemcpyBatchNode(const hipExtMemcpyBatchNodeParams* params)
      : GraphNode(hipGraphNodeTypeExtMemcpyBatch, "solid", "rectangle", "EXT_MEMCPY_BATCH_NODE") {
    copyParams(params);
  }

  // Delete copy-assignment operator to prevent accidental copies causing unexpected behaviors.
  GraphExtMemcpyBatchNode& operator=(const GraphExtMemcpyBatchNode&) = delete;

  GraphNode* clone() const override { return new GraphExtMemcpyBatchNode(*this); }

  hipError_t CreateCommand(hip::Stream* stream) override {
    hipError_t status = GraphNode::CreateCommand(stream);
    if (status != hipSuccess) {
      return status;
    }
    return ihipMemcpyBatchCreateCommands(dsts_.data(), srcs_.data(), sizes_.data(),
                                         dataOrNull(sizesDst_), dataOrNull(waits_),
                                         dataOrNull(signals_), sizes_.size(), dataOrNull(attrs_),
                                         dataOrNull(attrsIdxs_), attrs_.size(), *stream,
                                         commands_);
  }

  // The returned arrays alias the node's own storage, matching the documented contract that they
  // are owned by the node and valid until it is destroyed or its parameters change.
  void GetParams(hipExtMemcpyBatchNodeParams* params) {
    params->dsts = dsts_.data();
    params->srcs = srcs_.data();
    params->sizes = sizes_.data();
    params->sizesDst = dataOrNull(sizesDst_);
    params->waits = dataOrNull(waits_);
    params->signals = dataOrNull(signals_);
    params->count = sizes_.size();
    params->attrs = dataOrNull(attrs_);
    params->attrsIdxs = dataOrNull(attrsIdxs_);
    params->numAttrs = attrs_.size();
  }

  // With exec, the parameters update an instantiated node. The batch size is part of the work the
  // node was instantiated with, so only the contents of the batch may change.
  hipError_t SetParams(const hipExtMemcpyBatchNodeParams* params, bool exec) {
    if (exec && params->count != sizes_.size()) {
      return hipErrorInvalidValue;
    }
    copyParams(params);
    return hipSuccess;
  }

  // Used by hipGraphExecUpdate to copy the updated graph node's parameters onto the executable
  // node. The batch size is part of the work the executable node was built for, so a batch that
  // grew or shrank is reported as a parameter change rather than silently applied.
  hipError_t SetParams(GraphNode* node) override {
    const GraphExtMemcpyBatchNode* batchNode = static_cast<GraphExtMemcpyBatchNode const*>(node);
    if (batchNode->sizes_.size() != sizes_.size()) {
      return hipErrorInvalidValue;
    }
    dsts_ = batchNode->dsts_;
    srcs_ = batchNode->srcs_;
    sizes_ = batchNode->sizes_;
    sizesDst_ = batchNode->sizesDst_;
    waits_ = batchNode->waits_;
    signals_ = batchNode->signals_;
    attrs_ = batchNode->attrs_;
    attrsIdxs_ = batchNode->attrsIdxs_;
    return hipSuccess;
  }

  bool HasSameParams(const GraphNode* node) const override {
    const GraphExtMemcpyBatchNode* batchNode = static_cast<const GraphExtMemcpyBatchNode*>(node);
    return dsts_ == batchNode->dsts_ && srcs_ == batchNode->srcs_ &&
           sizes_ == batchNode->sizes_ && sizesDst_ == batchNode->sizesDst_ &&
           attrsIdxs_ == batchNode->attrsIdxs_ && sameBytes(waits_, batchNode->waits_) &&
           sameBytes(signals_, batchNode->signals_) && sameBytes(attrs_, batchNode->attrs_);
  }

  virtual std::string GetLabel(hipGraphDebugDotFlags flag) override {
    size_t total_bytes = 0;
    for (size_t size : sizes_) {
      total_bytes += size;
    }
    std::string label = std::to_string(GetID()) + "\n" + label_ + "\n" +
                        std::to_string(sizes_.size()) + " copies, " +
                        std::to_string(total_bytes) + " bytes";
    if (flag == hipGraphDebugDotFlagsMemcpyBatchNodeParams ||
        flag == hipGraphDebugDotFlagsVerbose) {
      char entry[128];
      for (size_t copy_idx = 0; copy_idx < sizes_.size(); ++copy_idx) {
        snprintf(entry, sizeof(entry), "\n[%zu] %p -> %p, %zu bytes", copy_idx, srcs_[copy_idx],
                 dsts_[copy_idx], sizes_[copy_idx]);
        label += entry;
      }
    }
    return label;
  }
};


// Defined here so hip::GraphNode is complete.
inline void hip::Stream::SetLastCapturedNode(hip::GraphNode* graphNode) {
  if (graphNode == nullptr) {
    return;
  }
  lastCapturedNodes_ = {graphNode};
  graphNode->SetCaptureOrigin(this, ++captureSeq_);
  // Every caller passes a node freshly created on this stream during capture,
  // so this is the point where a captured kernel inherits the stream priority.
  // Fork/join propagation goes through AddCrossCapturedNode, which never
  // re-stamps an existing node.
  if (graphNode->GetType() == hipGraphNodeTypeKernel) {
    graphNode->SetCapturedPriority(priority_);
  }
}

}  // namespace hip
