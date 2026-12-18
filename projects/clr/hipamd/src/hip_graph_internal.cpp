/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hip_graph_internal.hpp"

#include <condition_variable>
#include <deque>
#include <mutex>
#include <system_error>
#include <thread>

#define CASE_STRING(X, C)                                                                          \
  case X:                                                                                          \
    case_string = #C;                                                                              \
    break;
namespace {
const char* GetGraphNodeTypeString(uint32_t op) {
  const char* case_string;
  switch (static_cast<hipGraphNodeType>(op)) {
    CASE_STRING(hipGraphNodeTypeKernel, KernelNode)
    CASE_STRING(hipGraphNodeTypeMemcpy, MemcpyNode)
    CASE_STRING(hipGraphNodeTypeMemset, MemsetNode)
    CASE_STRING(hipGraphNodeTypeHost, HostNode)
    CASE_STRING(hipGraphNodeTypeGraph, GraphNode)
    CASE_STRING(hipGraphNodeTypeEmpty, EmptyNode)
    CASE_STRING(hipGraphNodeTypeWaitEvent, WaitEventNode)
    CASE_STRING(hipGraphNodeTypeEventRecord, EventRecordNode)
    CASE_STRING(hipGraphNodeTypeExtSemaphoreSignal, ExtSemaphoreSignalNode)
    CASE_STRING(hipGraphNodeTypeExtSemaphoreWait, ExtSemaphoreWaitNode)
    CASE_STRING(hipGraphNodeTypeMemAlloc, MemAllocNode)
    CASE_STRING(hipGraphNodeTypeMemFree, MemFreeNode)
    CASE_STRING(hipGraphNodeTypeMemcpyFromSymbol, MemcpyFromSymbolNode)
    CASE_STRING(hipGraphNodeTypeMemcpyToSymbol, MemcpyToSymbolNode)
    CASE_STRING(hipGraphNodeTypeMemcpyBatch, MemcpyBatchNode)
    CASE_STRING(hipGraphNodeTypeExtMemcpyBatch, ExtMemcpyBatchNode)
    default:
      case_string = "Unknown node type";
  };
  return case_string;
};
}  // namespace

namespace hip {

hipError_t ihipGraphDebugDotPrint(hip::Graph* graph, const char* path, unsigned int flags);

std::atomic<int> Graph::nextID{1};
std::unordered_set<GraphNode*> GraphNode::nodeSet_;
// Guards global node set
amd::Monitor GraphNode::nodeSetLock_{};
std::unordered_set<Graph*> Graph::graphSet_;
// Guards global graph set
amd::Monitor Graph::graphSetLock_{};
std::unordered_set<GraphExecBase*> GraphExecBase::graphExecSet_;
// Guards global exec graph set
// we have graphExec object as part of child graph and we need recursive lock
std::recursive_mutex GraphExecBase::graphExecSetLock_;

namespace {
// Set while OnLaunchComplete drops a launch's reference. Launch completion callbacks normally run
// on the ROCr async events thread, which must not wait for queue work: on gfx90x (not gfx90a),
// ROCr submits SDMA copies with pending dependencies from that thread.
thread_local bool tls_in_launch_complete = false;
// Set on the deferred-destroy workers.
thread_local bool tls_in_deferred_destroy = false;

// Per-device state for destroying execs with MemAlloc nodes. Allocated once and never freed, so
// a worker can't outlive it at exit.
struct DeviceDestroys {
  std::mutex lock;
  std::condition_variable cv;
  //! Execs whose last reference was dropped by a launch completion callback, destroyed in order
  //! by worker.
  std::deque<GraphExecBase*> pending;
  std::thread worker;
  //! Execs using this device that hipGraphExecDestroy released and that are not deleted yet,
  //! including those whose launch is still in flight.
  size_t destroying = 0;
  //! Execs using this device that were handed to a worker and are not deleted yet.
  size_t deferred = 0;
  bool stopping = false;  //!< Runtime teardown has begun.
};

std::vector<DeviceDestroys*>& GetDeviceDestroys() {
  static auto* devices = [] {
    auto* devices = new std::vector<DeviceDestroys*>();
    for (size_t i = 0; i < g_devices.size(); ++i) {
      devices->push_back(new DeviceDestroys());
    }
    return devices;
  }();
  return *devices;
}

// Adds the devices whose graph memory pools and null streams the MemAlloc nodes of graph use
// when they are destroyed, including MemAlloc nodes in child graphs.
void AddMemAllocDevices(Graph* graph, std::vector<int>* device_ids) {
  auto add = [device_ids](int id) {
    if (id >= 0 && static_cast<size_t>(id) < g_devices.size() &&
        std::find(device_ids->begin(), device_ids->end(), id) == device_ids->end()) {
      device_ids->push_back(id);
    }
  };
  for (auto* node : graph->GetNodes()) {
    if (node->GetType() == hipGraphNodeTypeMemAlloc) {
      if (graph->Device() != nullptr) {
        add(graph->Device()->deviceId());
      }
      hipMemAllocNodeParams params;
      static_cast<GraphMemAllocNode*>(node)->GetParams(&params);
      if (params.poolProps.location.type == hipMemLocationTypeDevice) {
        add(params.poolProps.location.id);
      }
    } else if (node->GetType() == hipGraphNodeTypeGraph && node->GetChildGraph() != nullptr) {
      AddMemAllocDevices(node->GetChildGraph(), device_ids);
    }
  }
}

void DeferredDestroyWorker(DeviceDestroys* destroys) {
  tls_in_deferred_destroy = true;
  std::unique_lock lock(destroys->lock);
  while (true) {
    destroys->cv.wait(lock, [&] { return destroys->stopping || !destroys->pending.empty(); });
    if (destroys->pending.empty()) {
      return;  // Stopping, and nothing is left to destroy.
    }
    GraphExecBase* exec = destroys->pending.front();
    destroys->pending.pop_front();
    lock.unlock();
    GraphExecBase::DeleteDestroyed(exec);
    lock.lock();
  }
}
}  // namespace

// ================================================================================================
hipError_t GraphExecBase::InitDeferredDestroy() {
  std::vector<int> device_ids;
  AddMemAllocDevices(this, &device_ids);
  if (device_ids.empty()) {
    return hipSuccess;
  }
  // Start the worker that terminate() may hand this exec to here, on an application thread,
  // where a failure to create it can be returned.
  auto* destroys = GetDeviceDestroys()[device_ids.front()];
  std::scoped_lock lock(destroys->lock);
  if (!destroys->stopping && !destroys->worker.joinable()) {
    try {
      destroys->worker = std::thread(DeferredDestroyWorker, destroys);
    } catch (const std::system_error&) {
      return hipErrorOutOfMemory;
    }
  }
  mem_alloc_device_ids_ = std::move(device_ids);
  return hipSuccess;
}

// ================================================================================================
void GraphExecBase::BeginDestroy() {
  destroy_device_ids_ = mem_alloc_device_ids_;
  auto& devices = GetDeviceDestroys();
  for (int id : destroy_device_ids_) {
    std::scoped_lock lock(devices[id]->lock);
    ++devices[id]->destroying;
  }
}

// ================================================================================================
void GraphExecBase::DeleteDestroyed(GraphExecBase* exec) {
  // The MemAlloc nodes are deleted by ~Graph(), after ~GraphExecBase(), so count the exec as
  // deleted only once delete returns. release() left it at reference count 0 without deleting
  // it, and no reference is taken here: retain() asserts on a count of 0.
  const std::vector<int> device_ids = std::move(exec->destroy_device_ids_);
  const bool deferred = tls_in_deferred_destroy;
  delete exec;
  auto& devices = GetDeviceDestroys();
  for (int id : device_ids) {
    std::scoped_lock lock(devices[id]->lock);
    --devices[id]->destroying;
    if (deferred) {
      --devices[id]->deferred;
    }
    devices[id]->cv.notify_all();
  }
}

// ================================================================================================
bool GraphExecBase::terminate() {
  if (destroy_device_ids_.empty()) {
    return true;  // No MemAlloc nodes, or not released by hipGraphExecDestroy.
  }
  if (!tls_in_launch_complete) {
    DeleteDestroyed(this);
    return false;  // Deleted; release() doesn't touch the object again.
  }
  // Destroying a MemAlloc node releases its cached VA mapping, which takes the VirtualGPU
  // execution lock and waits for a barrier. The last reference was a launch's, dropped on the
  // async events thread, which can be the only thread able to submit the work that barrier waits
  // for. Hand the exec to the worker of its first device instead, which InitDeferredDestroy()
  // started.
  auto& devices = GetDeviceDestroys();
  for (int id : destroy_device_ids_) {
    std::scoped_lock lock(devices[id]->lock);
    ++devices[id]->deferred;
  }
  auto* destroys = devices[destroy_device_ids_.front()];
  std::scoped_lock lock(destroys->lock);
  if (destroys->stopping) {
    // The runtime is being torn down; leave the exec, as an exec never destroyed would be.
    return false;
  }
  destroys->pending.push_back(this);
  destroys->cv.notify_all();
  return false;
}

// ================================================================================================
void GraphExecBase::WaitDestroys(int device_id, bool in_flight) {
  if (tls_in_launch_complete || tls_in_deferred_destroy) {
    return;
  }
  auto* destroys = GetDeviceDestroys()[device_id];
  std::unique_lock lock(destroys->lock);
  destroys->cv.wait(lock, [&] {
    return destroys->stopping || (in_flight ? destroys->destroying : destroys->deferred) == 0;
  });
}

// ================================================================================================
void GraphExecBase::RegisterDeferredDestroyTeardown() {
  // On an application thread: RegisterTearDownCallback() isn't synchronized.
  static const bool registered = [] {
    amd::RuntimeTearDown::RegisterTearDownCallback("GraphExec deferred destroys",
                                                    StopDeferredDestroys);
    return true;
  }();
  (void)registered;
}

// ================================================================================================
void GraphExecBase::StopDeferredDestroys() {
  // Each worker destroys the execs already handed to it, then exits. Windows and static builds
  // skip all runtime teardown, so this doesn't run there and the workers end with the process.
  for (auto* destroys : GetDeviceDestroys()) {
    {
      std::scoped_lock lock(destroys->lock);
      destroys->stopping = true;
      destroys->cv.notify_all();
    }
    if (destroys->worker.joinable()) {
      destroys->worker.join();
    }
  }
}

// Serialize the creation of internal streams from multiple threads, ensuring that each stream is
// mapped to different HSA queues.
std::recursive_mutex GraphExecBase::graphExecStreamCreateLock_;
std::shared_mutex GraphExecBase::graphExecTrimLock_;
std::unordered_set<UserObject*> UserObject::ObjectSet_;
// Guards global user object
amd::Monitor UserObject::UserObjectLock_{};
// Guards mem map add/remove against work thread
amd::Monitor GraphNode::WorkerThreadLock_{};

hipError_t GraphMemcpyNode1D::ValidateParams(void* dst, const void* src, size_t count,
                                             hipMemcpyKind kind) {
  if (dst == nullptr || src == nullptr) {
      return hipErrorInvalidValue;
  }
  if (static_cast<uint32_t>(kind) > hipMemcpyDefault && kind != hipMemcpyDeviceToDeviceNoCU) {
    return hipErrorInvalidMemcpyDirection;
  }
  size_t sOffset = 0;
  amd::Memory* srcMemory = getMemoryObjectForCurrentDevice(src, sOffset);
  size_t dOffset = 0;
  amd::Memory* dstMemory = getMemoryObjectForCurrentDevice(dst, dOffset);

  if ((srcMemory == nullptr) && (dstMemory != nullptr)) {  // host to device
    if ((kind != hipMemcpyHostToDevice) && (kind != hipMemcpyDefault)) {
      return hipErrorInvalidValue;
    }
  } else if ((srcMemory != nullptr) && (dstMemory == nullptr)) {  // device to host
    if ((kind != hipMemcpyDeviceToHost) && (kind != hipMemcpyDefault)) {
      return hipErrorInvalidValue;
    }
  }

  if (srcMemory != nullptr || dstMemory != nullptr) {
    hip::Device* dev = hip::getCurrentDevice();
    if (dev == nullptr) {
      return hipErrorInvalidDevice;
    }
    amd::Device& amdDev = *dev->devices()[0];
    if (srcMemory != nullptr) {
      hipError_t status =
          ihipMemcpy_validate_memory(amdDev, srcMemory, count, sOffset, /*read_write*/ false);
      if (status != hipSuccess) {
        return status;
      }
    }
    if (dstMemory != nullptr) {
      hipError_t status =
          ihipMemcpy_validate_memory(amdDev, dstMemory, count, dOffset, /*read_write*/ true);
      if (status != hipSuccess) {
        return status;
      }
    }
  }

  return hipSuccess;
}

// ================================================================================================
hipError_t GraphMemcpyNode::ValidateParams(const hipMemcpy3DParms* pNodeParams) {
  hipError_t status;
  status = ihipMemcpy3D_validate(pNodeParams);
  if (status != hipSuccess) {
    return status;
  }

  const HIP_MEMCPY3D pCopy = hip::getDrvMemcpy3DDesc(*pNodeParams);
  status = ihipDrvMemcpy3D_validate(&pCopy);
  if (status != hipSuccess) {
    return status;
  }
  return hipSuccess;
}

// ================================================================================================
bool Graph::isGraphValid(Graph* pGraph) {
  amd::ScopedLock lock(graphSetLock_);
  if (graphSet_.find(pGraph) == graphSet_.end()) {
    return false;
  }
  return true;
}

// ================================================================================================
void Graph::AddNode(const Node& node) {
  node->id_ = nextNodeID_++;
  vertices_.emplace_back(node);
  MarkTopologyChanged();
  ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_CODE, "[hipGraph] Add %s(%p)",
          GetGraphNodeTypeString(node->GetType()), node);
  node->SetParentGraph(this);
}

// ================================================================================================
void Graph::RemoveNode(const Node& node) {
  vertices_.erase(std::remove(vertices_.begin(), vertices_.end(), node), vertices_.end());
  MarkTopologyChanged();
  delete node;
}

// ================================================================================================
std::vector<Node> Graph::GetRootNodes() const {
  // root nodes are all vertices with 0 in-degrees
  std::vector<Node> roots;

  for (const auto& entry : vertices_) {
    if (entry->GetInDegree() == 0) {
      roots.push_back(entry);
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_CODE, "[hipGraph] Root node: %s(%p)",
              GetGraphNodeTypeString(entry->GetType()), entry);
    }
  }
  return roots;
}

// ================================================================================================
// leaf nodes are all vertices with 0 out-degrees
std::vector<Node> Graph::GetLeafNodes() const {
  std::vector<Node> leafNodes;
  for (auto entry : vertices_) {
    if (entry->GetOutDegree() == 0) {
      leafNodes.push_back(entry);
    }
  }
  return leafNodes;
}

// ================================================================================================
size_t Graph::GetLeafNodeCount() const {
  int numLeafNodes = 0;
  for (auto entry : vertices_) {
    if (entry->GetOutDegree() == 0) {
      numLeafNodes++;
    }
  }
  return numLeafNodes;
}

std::vector<std::pair<Node, Node>> Graph::GetEdges() const {
  std::vector<std::pair<Node, Node>> edges;
  for (const auto& i : vertices_) {
    for (const auto& j : i->GetEdges()) {
      edges.push_back(std::make_pair(i, j));
    }
  }
  return edges;
}

// ================================================================================================
hipError_t Graph::ScheduleOneNode(Node start, int stream_id) {
  if (!start) return hipSuccess;

  // stack of pending nodes for DFS
  std::vector<Node> pending;
  pending.push_back(start);

  int sid = stream_id;

  while (!pending.empty()) {
    Node cur = pending.back();
    pending.pop_back();

    // Skip if already scheduled
    if (cur->stream_id_ != -1) {
      continue;
    }

    // Schedule current node on this branch's stream
    cur->stream_id_ = sid;

    max_streams_ = std::max(max_streams_, sid + 1);
    streams_dev_ids_[sid].insert(cur->dev_id_);

    // Process child graph separately, since there is no connection
    if (cur->GetType() == hipGraphNodeTypeGraph) {
      auto cgn   = reinterpret_cast<hip::ChildGraphNode*>(cur);
      auto child = cgn->GetChildGraph();
      hipError_t status = child->ScheduleNodes();
      if (status != hipSuccess) {
        return status;
      }
      max_streams_ = std::max(max_streams_, child->max_streams_);
    }

    const auto& edges = cur->GetEdges();
    bool end_of_branch = true;

    // To preserve left-to-right behavior, push siblings in reverse so the earlier
    // edges get processed first.
    for (int i = static_cast<int>(edges.size()) - 1; i >= 0; --i) {
      Node e = edges[static_cast<size_t>(i)];
      if (e->stream_id_ != -1) continue;
      pending.push_back(e);
      end_of_branch = false;
    }

    if (end_of_branch) {
      // Finished one depth traversal (one branch). Rotate for the next sibling/branch.
      sid = (sid + 1) % DEBUG_HIP_FORCE_GRAPH_QUEUES;
    }
  }
  return hipSuccess;
}

// ================================================================================================
hipError_t Graph::ScheduleNodes() {
  // Classic scheduling logic
  memset(&roots_[0], 0, sizeof(Node) * roots_.size());
  max_streams_ = 0;

  int stream_id = 0;
  for (auto node : vertices_) {
    if (node->stream_id_ == -1) {
      hipError_t status = ScheduleOneNode(node, stream_id);
      if (status != hipSuccess) {
        return status;
      }
      // Find the root nodes
      if ((node->GetDependencies().size() == 0) && (node->stream_id_ != 0)) {
        // Fill in only the first in the sequence
        if (roots_[node->stream_id_] == nullptr) {
          roots_[node->stream_id_] = node;
        }
      }
      // 1. Each extra root will get a new stream from the pool
      // 2. Streams will be recycled if the number of roots > streams
      stream_id = (stream_id + 1) % DEBUG_HIP_FORCE_GRAPH_QUEUES;
    }
  }

  // A dependency on another stream signals its completion from the dispatch packet
  for (auto node : vertices_) {
    for (auto dep : node->GetDependencies()) {
      if (dep->stream_id_ != node->stream_id_) {
        dep->signal_is_required_ = true;
      }
    }
  }

  // Topological order is needed for classic scheduling
  GraphExecBase* graphExec = dynamic_cast<GraphExecBase*>(this);
  if (graphExec && !graphExec->TopologicalOrder()) {
    ClPrint(amd::LOG_ERROR, amd::LOG_CODE, "[hipGraph] TopologicalOrder failed - invalid graph");
    return hipErrorInvalidValue;
  }

  return hipSuccess;
}

// ================================================================================================
hipError_t Graph::ScheduleNodesIntoBatches() {
  // Handle empty graph case - valid, nothing to schedule
  if (GetNodeCount() == 0) {
    return hipSuccess;
  }

  // Fills topoOrder_ and serves as the cycle check for path finding
  GraphExecBase* execBase = dynamic_cast<GraphExecBase*>(this);
  if (execBase != nullptr && !execBase->TopologicalOrder()) {
    ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
            "[hipGraph] Invalid cycle in graph or nested child graph");
    return hipErrorInvalidValue;
  }

  // Find execution paths hierarchically (new approach)
  GraphExecutionPaths hierarchical_paths;
  bool skip_topo_check = execBase != nullptr;
  hipError_t status = FindExecutionPathsHierarchical(hierarchical_paths, skip_topo_check);
  if (status != hipSuccess) {
    return status;
  }
  if (hierarchical_paths.paths.empty()) {
    // If we have nodes but no paths, this indicates an invalid graph (likely a cycle)
    ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
            "[hipGraph] No execution paths found - graph may contain cycles");
    return hipErrorInvalidValue;
  }

  // Create segments from hierarchical paths (new approach)
  status = CreateSegmentsFromPaths(hierarchical_paths);
  if (status != hipSuccess) {
    return status;
  }
  // Verify we created at least one valid segment
  if (segments_.empty()) {
    ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
            "[hipGraph] No valid segments created from execution paths");
    return hipErrorInvalidValue;
  }

  // Resolve segment dependencies and calculate dependency levels
  ResolveSegmentDependencies();

  ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_CODE,
          "[hipGraph] ScheduleNodesIntoBatches: Total nodes = %zu, total segments = %zu max "
          "dependency level = %d, max streams = %d",
          GetNodeCount(), segments_.size(), max_dependency_level_, max_streams_);

  return hipSuccess;
}

// ================================================================================================
void Graph::ResolveSegmentDependencies() {
  // Resolve dependencies within this graph
  const int num_segments = static_cast<int>(segments_.size());
  // last_dependent[d] == i once segment d is recorded as a dependency of segment i
  std::vector<int> last_dependent(num_segments, -1);
  for (int i = 0; i < num_segments; ++i) {
    auto& segment = segments_[i];

    // Only check first node for incoming dependencies
    if (segment.first_node == nullptr) {
      continue;
    }
    for (int dep_id : segment.segment_ids_dependencies) {
      last_dependent[dep_id] = i;
    }
    for (const auto& dep_node : segment.first_node->GetDependencies()) {
      // segment_id_ is the dependency's segment within this graph, -1 if it has none
      const int dep_segment_id = dep_node->segment_id_;
      if (dep_segment_id < 0) {
        continue;
      }
      if (last_dependent[dep_segment_id] == i) {
        continue;
      }
      last_dependent[dep_segment_id] = i;
      segment.segment_ids_dependencies.push_back(dep_segment_id);

      // Also add this segment as an edge of the dependency segment
      segments_[dep_segment_id].segment_ids_edges.push_back(i);
    }
  }

  // Recursively resolve dependencies in child graphs
  // When a parent segment depends on a segment containing a child graph node,
  // it implicitly depends on ALL segments in that child graph completing.
  for (auto& segment : segments_) {
    if (segment.child_graph_ptr != nullptr) {
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_CODE,
              "[hipGraph] Recursively resolving dependencies"
              "for child graph %p in segment [id=%d]",
              segment.child_graph_ptr, segment.id);

      // Child graph resolves its own internal segment dependencies
      segment.child_graph_ptr->ResolveSegmentDependencies();
    }
  }

  // Calculate dependency levels and max_streams_ using topological sort
  CalculateSegmentTopoDependencyLevels();
}

// ================================================================================================
// True if node i is an uncaptured memcpy that runs on SDMA. Unknown memcpy types assume SDMA.
static bool IsUncapturedSdmaMemcpy(const std::vector<bool>& capture_status,
                                   const std::vector<Node>& nodes, size_t i) {
  if (i >= nodes.size() || i >= capture_status.size() || capture_status[i]) return false;
  if (nodes[i]->GetType() != hipGraphNodeTypeMemcpy) return false;
  auto* memcpy_node = dynamic_cast<GraphMemcpyNode*>(nodes[i]);
  return (memcpy_node == nullptr) || !memcpy_node->WillBypassSdmaEngine();
}

// True for a format-3 ext kernel dispatch, the only packet with a dep_signal of its own.
static bool IsExtDispatchFormat3(const uint8_t* pkt) {
  uint16_t hdr;
  memcpy(&hdr, pkt, sizeof(hdr));
  constexpr uint16_t kPktTypeMask = 0xFF;
  constexpr uint16_t kVendorSpecificType = 0;
  constexpr uint8_t kExtKernelDispatchFormat = 3;
  return ((hdr & kPktTypeMask) == kVendorSpecificType) && (hdr != 0) &&
         (pkt[2] == kExtKernelDispatchFormat);
}

// ================================================================================================
void GraphExecSegmented::BuildSyncPlan() {
  // Clean up any prior barrier packets
  for (auto* p : sync_plan_.barrier_packets) { delete[] p; }

  sync_plan_.num_segments = static_cast<int>(segments_.size());
  sync_plan_.patch_list.clear();
  sync_plan_.barrier_packets.clear();
  sync_plan_.leaf_segment_ids.clear();
  sync_plan_.seg_to_hw_event.assign(segments_.size(), -1);
  sync_plan_.seg_to_child_entry_hw_event.assign(segments_.size(), -1);
  sync_plan_.child_leaf_wait_patches.assign(segments_.size(), {});
  sync_plan_.num_hw_events = 0;
  sync_plan_.num_unordered_segments = 0;

  auto* device = g_devices[captureDeviceId_]->devices()[0];

  // Child graph root off the parent child-node stream: it waits on the parent's entry
  // signal. Roots on that stream are ordered after the parent's leading batch by the
  // in-order queue. Like PASS 2, a stream is a (device, stream id) pair.
  auto waits_on_parent_entry = [this](const Segment& segment) {
    return inherited_exec_stream_id_ >= 0 && segment.dependency_level == 0 &&
           (segment.dev_id != inherited_exec_dev_id_ ||
            segment.stream_id != inherited_exec_stream_id_);
  };
  needs_entry_wait_ =
      std::any_of(segments_.begin(), segments_.end(), waits_on_parent_entry);

  // PASS 1: Assign a compact HW-event slot to each signal this graph uses at launch.
  //  - seg_to_hw_event: completion signal of a segment with a successor on another
  //    stream or device, or of a leaf when leaf sync is required
  //    (needs_completion_signal, set by ComputeCompletionSignalFlags()). Same-stream
  //    successors rely on in-order queue execution. For a child-graph segment this
  //    is the whole-child completion signal, completed by its trailing batch.
  //  - seg_to_child_entry_hw_event: for a child-graph segment whose child has a
  //    root off this segment's stream. This segment's leading batch completes it to
  //    release those roots. The child's BuildSyncPlan has already run.
  //    A child's own entry waits take no slot: they name the parent's entry signal.
  //  - A leaf on the stream of its join takes no slot either: the in-order queue orders it before
  //    the join, which skips it (the root accumulate on stream slot 0, or the parent segment's
  //    trailing batch on the child-node stream).
  auto leaf_on_join_stream = [this](const Segment& segment) {
    if (!segment.segment_ids_edges.empty()) {
      return false;
    }
    if (inherited_exec_stream_id_ < 0) {
      return segment.stream_id == 0;
    }
    return segment.dev_id == inherited_exec_dev_id_ &&
           segment.stream_id == inherited_exec_stream_id_;
  };
  for (size_t i = 0; i < segments_.size(); ++i) {
    if (segments_[i].needs_completion_signal && !leaf_on_join_stream(segments_[i])) {
      sync_plan_.seg_to_hw_event[i] = sync_plan_.num_hw_events++;
    }
    if (segments_[i].child_graph_ptr != nullptr) {
      auto* child = static_cast<GraphExecSegmented*>(segments_[i].child_graph_ptr);
      if (child->needs_entry_wait_) {
        sync_plan_.seg_to_child_entry_hw_event[i] = sync_plan_.num_hw_events++;
      }
    }
  }

  // PASS 2: Eliminate redundant cross-stream dependency barriers.
  //
  // EnqueueSegmentedGraph dispatches segments level by level, and stream
  // assignment can place several segments on the same (device, stream). Because
  // each stream is an in-order HW queue, once an earlier-dispatched segment on a
  // stream has waited (via a barrier) for a producer's completion signal, every
  // later segment on that same stream is already ordered after that producer
  // finishes and must NOT re-wait for it. e.g. two level-1 segments that share the
  // same level-0 dependencies and land on the same stream: only the first needs
  // the dep barrier; the second inherits the ordering for free.
  //
  // effective_barrier_deps[seg.id] holds the minimal set of cross-stream
  // producers each segment must still wait on. Every segment appears in
  // segments_per_level_, so the dispatch-order walk below fills every entry.
  // A segment's id equals its position in segments_ (ids are assigned in creation
  // order); the whole sync plan relies on this (e.g. segments_[dep_id]).
  std::vector<std::vector<int>> effective_barrier_deps(segments_.size());

  // An ext kernel dispatch can carry one dependency in its own dep_signal, so a segment whose
  // first packet is one needs no separate wait packet for a single dependency.
  auto starts_with_ext_dispatch = [](const PacketBatch& batch) {
    return !batch.dispatchPackets.empty() && IsExtDispatchFormat3(batch.dispatchPackets[0]);
  };

  // follows_level_peer[seg.id]: the segment is queued behind a segment of the same level on its
  // stream and dispatches its first packet without the barrier bit. Same-level segments are
  // mutually independent, so it does not have to wait for that peer. Since the barrier bit is
  // what makes a packet wait for the packets ahead of it, this is only done when the segment
  // needs no wait packet: no remaining dependency, or one carried in its first kernel's
  // dep_signal. Restricted to graphs whose nodes are all AQL-captured: SDMA and other
  // individually executed commands wait on the compute queue's latest signal, which assumes the
  // last packet on a stream completes after everything queued ahead of it. Child graphs are
  // excluded too: they dispatch on the parent's streams, where the parent can queue such
  // commands right after the child's packets.
  std::vector<bool> follows_level_peer(segments_.size(), false);
  const bool all_nodes_captured =
      std::none_of(segmentBatches_.begin(), segmentBatches_.end(),
                   [](const auto& entry) { return entry.second.has_uncaptured_nodes; });
  {
    // Per-stream set of producer segments already waited on, keyed by
    // (dev_id, stream_id) packed into one 64-bit value. Walk segments in the
    // exact dispatch order used by EnqueueSegmentedGraph.
    std::unordered_map<uint64_t, std::unordered_set<int>> stream_waited_deps;
    auto stream_key = [](int dev_id, int stream_id) -> uint64_t {
      return (static_cast<uint64_t>(static_cast<uint32_t>(dev_id)) << 32) |
             static_cast<uint32_t>(stream_id);
    };

    for (int level = 0; level <= max_dependency_level_; ++level) {
      auto level_it = segments_per_level_.find(level);
      if (level_it == segments_per_level_.end()) continue;

      // Producers waited on per stream by this level's segments so far. A stream with an entry
      // already holds a segment of this level.
      std::unordered_map<uint64_t, std::unordered_set<int>> level_waited_deps;
      for (int seg_id : level_it->second) {
        if (seg_id < 0 || seg_id >= static_cast<int>(segments_.size())) continue;
        const auto& seg = segments_[seg_id];
        const uint64_t seg_stream_key = stream_key(seg.dev_id, seg.stream_id);
        auto& waited = stream_waited_deps[seg_stream_key];
        auto [level_waited_it, first_at_level] = level_waited_deps.try_emplace(seg_stream_key);
        auto& waited_at_level = level_waited_it->second;

        std::vector<int> cross_stream_deps;
        for (int dep_id : seg.segment_ids_dependencies) {
          if (dep_id < 0 || dep_id >= static_cast<int>(segments_.size())) continue;
          const auto& dep_seg = segments_[dep_id];
          // Same-stream/device deps are ordered by the in-order queue already.
          if (dep_seg.dev_id == seg.dev_id && dep_seg.stream_id == seg.stream_id) {
            continue;
          }
          cross_stream_deps.push_back(dep_id);
        }

        std::vector<int>& reduced = effective_barrier_deps[seg_id];
        reduced.clear();

        // Without its barrier bit the segment may start before same-level peers' waits on
        // this stream complete, so only waits from earlier levels still cover it: the level's
        // first segment on the stream keeps its barrier bit and starts after those complete.
        if (all_nodes_captured && inherited_exec_stream_id_ < 0 && !first_at_level) {
          std::vector<int> uncovered_deps;
          for (int dep_id : cross_stream_deps) {
            const bool waited_at_earlier_level =
                waited.count(dep_id) != 0 && waited_at_level.count(dep_id) == 0;
            if (!waited_at_earlier_level) {
              uncovered_deps.push_back(dep_id);
            }
          }
          const auto& seg_batches = segmentBatches_.at(seg_id).packet_batches;
          const bool first_kernel_carries_dep =
              uncovered_deps.size() == 1 && !seg_batches.empty() &&
              starts_with_ext_dispatch(seg_batches.front());
          if (uncovered_deps.empty() || first_kernel_carries_dep) {
            follows_level_peer[seg_id] = true;
            for (int dep_id : uncovered_deps) {
              waited.insert(dep_id);
              waited_at_level.insert(dep_id);
            }
            reduced = std::move(uncovered_deps);
            continue;
          }
        }

        for (int dep_id : cross_stream_deps) {
          // Cross-stream dep: emit a wait only if no earlier same-stream segment
          // has waited for this producer yet. insert() returns true on first add.
          if (waited.insert(dep_id).second) {
            reduced.push_back(dep_id);
            waited_at_level.insert(dep_id);
          }
        }
      }
    }
  }

  // Barrier packets are sentinel-marked with nullptr in dispatchKernelNames so that
  // activity.cpp can distinguish them from kernel/blit dispatch packets (which use "" or a
  // real name).  This avoids the empty-string ambiguity that caused the last kernel node to
  // be dropped when a copy/blit node also contributed an empty-string entry.
  static const std::string* const kBarrierKernelNamePtr = nullptr;

  // DEBUG_CLR_GRAPH_FAST_LAUNCH: a segment that starts with a captured empty node starts
  // with its nop barrier-AND, which can wait on up to five dependencies itself instead of
  // following a barrier-AND that waits on them
  auto merge_empty_node = [](const Segment& seg, const SegmentBatch& seg_batch, int num_deps) {
    if (!DEBUG_CLR_GRAPH_FAST_LAUNCH || (num_deps > 5) || seg.nodes.empty() ||
        (seg.nodes.front()->GetType() != hipGraphNodeTypeEmpty) ||
        (!seg_batch.node_capture_status.empty() && !seg_batch.node_capture_status[0]) ||
        seg_batch.packet_batches.empty() ||
        seg_batch.packet_batches[0].dispatchPackets.empty()) {
      return false;
    }
    // hsa_barrier_and_packet_t: the type in the header's low byte, dep_signal[5] at bytes 8-47
    // and completion_signal at 56, all clear in a nop barrier-AND
    const uint8_t* pkt = seg_batch.packet_batches[0].dispatchPackets[0];
    constexpr uint8_t kBarrierAndType = 3;
    constexpr size_t kDepSignalOffset = 8;
    constexpr size_t kCompletionSignalOffset = 56;
    if (pkt[0] != kBarrierAndType) {
      return false;
    }
    auto handle_at = [pkt](size_t offset) {
      uint64_t handle;
      memcpy(&handle, pkt + offset, sizeof(handle));
      return handle;
    };
    for (size_t d = 0; d < 5; ++d) {
      if (handle_at(kDepSignalOffset + d * sizeof(uint64_t)) != 0) {
        return false;
      }
    }
    return handle_at(kCompletionSignalOffset) == 0;
  };

  // PASS 3: Materialize barrier packets and patch entries using the compact
  // hw_event slot indices computed in PASS 1.
  for (auto& segment : segments_) {
    // HW-event slots this segment waits on: the minimal cross-stream/device
    // producers from PASS 2 (redundant same-stream waits already removed).
    std::vector<int> wait_slots;
    for (int dep_id : effective_barrier_deps[segment.id]) {
      wait_slots.push_back(sync_plan_.seg_to_hw_event[dep_id]);
    }
    // Level-0 segments have no in-graph dependencies, so the parent's entry signal,
    // resolved at launch, is the root's only wait.
    if (waits_on_parent_entry(segment)) {
      wait_slots.push_back(amd::Device::HwEventPatch::kExternalHwEvent);
    }

    auto segBatchIt = segmentBatches_.find(segment.id);

    // A leading SDMA copy needs a barrier to wait on. Set before the early-out so a rebuild
    // resets it.
    segment.leads_with_uncaptured_sdma =
        segBatchIt != segmentBatches_.end() &&
        IsUncapturedSdmaMemcpy(segBatchIt->second.node_capture_status, segment.nodes, 0);

    if (segBatchIt == segmentBatches_.end()) {
      continue;
    }

    auto& segBatch = segBatchIt->second;

    // Ensure at least one PacketBatch exists for barrier placement
    if (segBatch.packet_batches.empty()) {
      segBatch.packet_batches.emplace_back();
    }

    auto& firstBatch = segBatch.packet_batches[0];

    // Prepend wait packets for segments with dependencies. A single dependency
    // is handled by the cheapest form the device offers: embedded in the first
    // captured packet's dep_signal when that packet is an ext kernel dispatch,
    // else a barrier-value packet, else a barrier-AND.
    bool leading_barrier_placed = false;
    if (!wait_slots.empty()) {
      int num_deps = static_cast<int>(wait_slots.size());
      const bool use_ext_dep = num_deps == 1 && starts_with_ext_dispatch(firstBatch);

      if (use_ext_dep) {
        uint8_t* first_dispatch = firstBatch.dispatchPackets[0];
        // hw_event_index is the producer's compact slot (PASS 1) or kExternalHwEvent.
        const int dep_hw_slot = wait_slots[0];
        sync_plan_.patch_list.push_back(
            {first_dispatch, nullptr, dep_hw_slot,
             amd::Device::HwEventPatch::kExtDispatchDepSignal});
        // The dependency lives on the first node's packet; reserve a standalone wait for when
        // that node is disabled and its packet is filtered out.
        firstBatch.fallbackDepBarrier = device->CreateBarrierPacket(1);
        sync_plan_.barrier_packets.push_back(firstBatch.fallbackDepBarrier);
        sync_plan_.patch_list.push_back({firstBatch.fallbackDepBarrier, nullptr, dep_hw_slot, 0});
      } else if (merge_empty_node(segment, segBatch, num_deps)) {
        // The empty node's own barrier-AND waits, in the dep_signal slots it doesn't use. Like
        // the ext dispatch's dependency, a standalone wait takes over if the node is disabled.
        uint8_t* empty_barrier = firstBatch.dispatchPackets[0];
        firstBatch.fallbackDepBarrier = device->CreateBarrierPacket(num_deps);
        sync_plan_.barrier_packets.push_back(firstBatch.fallbackDepBarrier);
        for (int d = 0; d < num_deps; ++d) {
          const int dep_hw_slot = wait_slots[d];
          sync_plan_.patch_list.push_back({empty_barrier, nullptr, dep_hw_slot, d});
          sync_plan_.patch_list.push_back({firstBatch.fallbackDepBarrier, nullptr, dep_hw_slot, d});
        }
      } else {
        // One barrier packet holds up to five dependencies. A packet that
        // carries exactly one is a barrier-value packet on devices that
        // support it; CreateBarrierPacket makes that choice.
        int barrier_count = (num_deps + 4) / 5;

        for (int b = 0; b < barrier_count; ++b) {
          int start_dep = b * 5;
          int end_dep = std::min(start_dep + 5, num_deps);
          uint8_t* barrier_pkt = device->CreateBarrierPacket(end_dep - start_dep);
          sync_plan_.barrier_packets.push_back(barrier_pkt);

          for (int d = start_dep; d < end_dep; ++d) {
            sync_plan_.patch_list.push_back(
                {barrier_pkt, nullptr, wait_slots[d], d - start_dep});
          }

          firstBatch.dispatchPackets.insert(firstBatch.dispatchPackets.begin(), barrier_pkt);
          firstBatch.dispatchKernelNames.insert(firstBatch.dispatchKernelNames.begin(),
                                                kBarrierKernelNamePtr);
          firstBatch.dispatchMetadataPackets.insert(
              firstBatch.dispatchMetadataPackets.begin(), nullptr);
        }

        // nodeRanges[i].startIndex was recorded before barrier packets were prepended.
        // Update all node range indices in firstBatch to account for the inserted barriers.
        for (auto& nodeRange : firstBatch.nodeRanges) {
          nodeRange.startIndex += static_cast<size_t>(barrier_count);
        }
        leading_barrier_placed = true;
      }
    } else if (segment.leads_with_uncaptured_sdma) {
      // No dependency barrier to reuse, so add one. Its signal is attached at dispatch.
      uint8_t* barrier_pkt = device->CreateBarrierPacket();
      sync_plan_.barrier_packets.push_back(barrier_pkt);
      firstBatch.dispatchPackets.insert(firstBatch.dispatchPackets.begin(), barrier_pkt);
      firstBatch.dispatchKernelNames.insert(firstBatch.dispatchKernelNames.begin(),
                                            kBarrierKernelNamePtr);
      firstBatch.dispatchMetadataPackets.insert(firstBatch.dispatchMetadataPackets.begin(),
                                                nullptr);
      for (auto& nodeRange : firstBatch.nodeRanges) {
        nodeRange.startIndex += 1;
      }
      leading_barrier_placed = true;
    }

    // From here on the flag means a leading barrier exists.
    assert(leading_barrier_placed || !segment.leads_with_uncaptured_sdma);
    if (!leading_barrier_placed) {
      segment.leads_with_uncaptured_sdma = false;
    }

    // PASS 2 only marks segments that got no wait packet above, so the first packet is the
    // first node's own packet.
    if (follows_level_peer[segment.id]) {
      firstBatch.firstPacketUnordered = true;
      ++sync_plan_.num_unordered_segments;
    }

    // Child-graph segment: the leading batch completes the child entry
    // signal so off-stream child roots can start. The trailing batch waits on
    // the child's off-stream leaves and then completes the whole-child signal.
    if (segment.child_graph_ptr != nullptr) {
      const int entry_hw_slot = sync_plan_.seg_to_child_entry_hw_event[segment.id];
      if (entry_hw_slot >= 0) {
        if (firstBatch.dispatchPackets.empty()) {
          uint8_t* entry_barrier = device->CreateBarrierPacket();
          sync_plan_.barrier_packets.push_back(entry_barrier);
          firstBatch.dispatchPackets.push_back(entry_barrier);
          firstBatch.dispatchKernelNames.push_back(kBarrierKernelNamePtr);
          firstBatch.dispatchMetadataPackets.push_back(nullptr);
        }
        uint8_t* last_leading = firstBatch.dispatchPackets.back();
        sync_plan_.patch_list.push_back(
            {last_leading, nullptr, entry_hw_slot,
             amd::Device::HwEventPatch::kCompletionSignal});
      }
    }

    bool last_node_uncaptured = segBatch.has_uncaptured_nodes &&
        !segment.nodes.empty() && !segBatch.node_capture_status.back();

    // hw_slot >= 0 => some consumer observes this signal (set by PASS 1).
    // Otherwise skip both the completion barrier packet and its patch entry.
    const int hw_slot = sync_plan_.seg_to_hw_event[segment.id];
    const bool completion_signal_needed = (hw_slot >= 0);

    auto& lastBatch = segBatch.packet_batches.back();
    // A child graph does not enqueue an accumulate. Its off-stream leaves are
    // joined here: the trailing batch waits on their completion signals, and its
    // last packet completes this segment's signal. Same-stream leaves are already
    // ordered on this queue. The dep patches index the child's signal set and are
    // filled in at launch, after that set is acquired.
    if (segment.child_graph_ptr != nullptr) {
      auto* child = static_cast<GraphExecSegmented*>(segment.child_graph_ptr);
      std::vector<int> leaf_slots;
      for (int leaf_id : child->sync_plan_.leaf_segment_ids) {
        const auto& leaf = child->segments_[leaf_id];
        if (leaf.dev_id == segment.dev_id && leaf.stream_id == segment.stream_id) continue;
        const int slot = child->sync_plan_.seg_to_hw_event[leaf_id];
        if (slot >= 0) {
          leaf_slots.push_back(slot);
        }
      }
      auto& wait_patches = sync_plan_.child_leaf_wait_patches[segment.id];
      const int num_deps = static_cast<int>(leaf_slots.size());
      const int barrier_count = (num_deps + 4) / 5;
      for (int b = 0; b < barrier_count; ++b) {
        const int start_dep = b * 5;
        const int end_dep = std::min(start_dep + 5, num_deps);
        uint8_t* barrier_pkt = device->CreateBarrierPacket(end_dep - start_dep);
        sync_plan_.barrier_packets.push_back(barrier_pkt);
        lastBatch.dispatchPackets.push_back(barrier_pkt);
        lastBatch.dispatchKernelNames.push_back(kBarrierKernelNamePtr);
        lastBatch.dispatchMetadataPackets.push_back(nullptr);
        for (int d = start_dep; d < end_dep; ++d) {
          wait_patches.push_back({barrier_pkt, nullptr, leaf_slots[d], d - start_dep});
        }
      }
      if (completion_signal_needed) {
        // With no off-stream leaf there is no wait barrier, so a standalone
        // barrier carries the signal.
        if (lastBatch.dispatchPackets.empty()) {
          uint8_t* completion_barrier = device->CreateBarrierPacket();
          sync_plan_.barrier_packets.push_back(completion_barrier);
          lastBatch.dispatchPackets.push_back(completion_barrier);
          lastBatch.dispatchKernelNames.push_back(kBarrierKernelNamePtr);
          lastBatch.dispatchMetadataPackets.push_back(nullptr);
        }
        sync_plan_.patch_list.push_back({lastBatch.dispatchPackets.back(), nullptr, hw_slot,
                                         amd::Device::HwEventPatch::kCompletionSignal});
      }
    } else if (completion_signal_needed &&
               (last_node_uncaptured || lastBatch.dispatchPackets.empty())) {
      // A segment whose trailing nodes emit no packets at all (e.g. a leaf segment
      // holding only an empty node) has nothing to carry the signal, so it needs a
      // standalone barrier just like an uncaptured trailing node. Without this the
      // slot allocated in PASS 1 is never signalled and the leaf sync in
      // EnqueueSegmentedGraph waits on it forever.
      uint8_t* completion_barrier = device->CreateBarrierPacket();
      sync_plan_.barrier_packets.push_back(completion_barrier);

      lastBatch.dispatchPackets.push_back(completion_barrier);
      lastBatch.dispatchKernelNames.push_back(kBarrierKernelNamePtr);
      lastBatch.dispatchMetadataPackets.push_back(nullptr);

      sync_plan_.patch_list.push_back(
          {completion_barrier, nullptr, hw_slot,
           amd::Device::HwEventPatch::kCompletionSignal});
    } else if (completion_signal_needed) {
      // Safe to patch the last kernel dispatch directly
      uint8_t* last_pkt = lastBatch.dispatchPackets.back();
      sync_plan_.patch_list.push_back(
          {last_pkt, nullptr, hw_slot,
           amd::Device::HwEventPatch::kCompletionSignal});
      // The completion signal is embedded on this specific kernel packet. If the
      // owning node is later disabled (hipGraphNodeSetEnabled), that packet is
      // filtered out of the dispatch buffer and the signal would be lost,
      // deadlocking any consumer waiting on it. rebuildFilteredLists relocates the
      // signal to the last still-enabled packet; reserve a standalone barrier for
      // the corner case where every node packet in this batch is disabled.
      lastBatch.fallbackBarrier = device->CreateBarrierPacket();
      sync_plan_.barrier_packets.push_back(lastBatch.fallbackBarrier);
    }

    if (segment.segment_ids_edges.empty()) {
      sync_plan_.leaf_segment_ids.push_back(segment.id);
    }
  }

  // Create the per-graph HW event signal pool once at instantiate time
  // (single-threaded here) and pre-create the signals, so the launch hot path
  // only pops a ready set and patches it — never creating signals.
  if (signalManager_ == nullptr) {
    signalManager_ = new GraphSignalManager();
  }
  if (sync_plan_.num_hw_events > 0) {
    // Pre-create a few sets to cover a small amount of launch overlap; the pool
    // grows on demand if more launches are concurrently in flight.
    constexpr int kPrecreatedSets = 16;
    signalManager_->Prepopulate(device, sync_plan_.num_hw_events, kPrecreatedSets);
  }

  ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_CODE,
          "[hipGraph] BuildSyncPlan: %d segments, %zu barrier packets, %d completion signals, "
          "%d segments overlap a same-level peer",
          sync_plan_.num_segments, sync_plan_.barrier_packets.size(), sync_plan_.num_hw_events,
          sync_plan_.num_unordered_segments);
}

// ================================================================================================
void Graph::CalculateSegmentTopoDependencyLevels() {
  // Topological sort of segments to calculate dependency levels
  // Assume each segment is a node and the dependencies are segments edges
  // Segments with same dependency level can be processed in parallel
  std::queue<int> queue;
  std::unordered_map<int, int> in_degree;

  // Reset max dependency level, max streams, and segments per level
  max_dependency_level_ = -1;
  max_streams_ = 1;
  segments_per_level_.clear();

  // Initialize in-degree for each segment and enqueue root segments
  for (size_t i = 0; i < segments_.size(); ++i) {
    segments_[i].dependency_level = -1;
    in_degree[i] = segments_[i].segment_ids_dependencies.size();

    if (in_degree[i] == 0) {
      // Root segments have level 0
      segments_[i].dependency_level = 0;
      queue.push(i);
      max_dependency_level_ = 0;
      segments_per_level_[0].push_back(i);
    }
  }

  // Process segments in topological order
  while (!queue.empty()) {
    int current_id = queue.front();
    queue.pop();

    auto& current_segment = segments_[current_id];
    int current_level = current_segment.dependency_level;

    // Process all segments that depend on current segment
    for (int edge_id : current_segment.segment_ids_edges) {
      auto& edge_segment = segments_[edge_id];

      // Calculate the dependency level for this segment
      // It's one level higher than the maximum of its dependencies
      int new_level = current_level + 1;
      if (edge_segment.dependency_level < new_level) {
        edge_segment.dependency_level = new_level;
        // Track the maximum dependency level
        max_dependency_level_ = std::max(max_dependency_level_, new_level);
      }

      // Decrease in-degree and enqueue if all dependencies processed
      in_degree[edge_id]--;
      if (in_degree[edge_id] == 0) {
        queue.push(edge_id);
        // Add segment to its dependency level
        segments_per_level_[edge_segment.dependency_level].push_back(edge_id);
      }
    }
  }

  // Calculate max_streams_ based on maximum parallelism at any dependency level
  for (const auto& level_segments : segments_per_level_) {
    max_streams_ = std::max(max_streams_, static_cast<int>(level_segments.second.size()));
  }
}

// ================================================================================================
hipError_t Graph::FindExecutionPathsHierarchical(
    hip::Graph::GraphExecutionPaths& graph_paths, bool skip_topo_check) {
  graph_paths = {};
  graph_paths.graph_ptr = this;

  // Child graphs are not sorted elsewhere; this is their cycle check
  if (!skip_topo_check) {
    std::vector<Node> topological_order;
    if (!TopologicalOrder(topological_order)) {
      ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
              "[hipGraph] Invalid cycle in graph or nested child graph");
      return hipErrorInvalidValue;
    }
  }

  // Find all root nodes (nodes with no dependencies)
  const auto& root_nodes = GetRootNodes();

  std::unordered_set<unsigned int> visited;
  for (const auto& root : root_nodes) {
    // For each root, find all possible paths starting from it
    std::vector<Node> current_path;
    hipError_t status = FindPathsDFS(root, current_path, visited, graph_paths);
    if (status != hipSuccess) {
      return status;
    }
  }
  return hipSuccess;
}

// ================================================================================================
hipError_t Graph::FindPathsDFS(Node start, std::vector<Node>& current_path,
                               std::unordered_set<unsigned int>& visited,
                               hip::Graph::GraphExecutionPaths& graph_paths) {
  // Lambda to save current path as a HierarchicalPath
  auto savePath = [&graph_paths](std::vector<Node> path, int device_id,
                                  Node child_node = nullptr, int child_index = -1) {
    hip::Graph::HierarchicalPath h_path;
    h_path.nodes = std::move(path);
    h_path.device_id = device_id;
    h_path.child_graph_node = child_node;
    h_path.child_graph_paths_index = child_index;
    graph_paths.paths.push_back(std::move(h_path));
  };

  if (!start) return hipSuccess;

  // Stack of nodes to process.
  std::vector<Node> st;
  st.push_back(start);

  while (!st.empty()) {
    Node node = st.back();
    st.pop_back();
    if (!node) continue;

    // Check if already visited
    if (visited.find(node->GetID()) != visited.end()) {
      // Save any remaining path (treat visited as a branch end)
      if (!current_path.empty()) {
        int dev = current_path.back()->GetDeviceId();
        savePath(std::move(current_path), dev);
        current_path.clear();
      }
      continue;
    }

    // Mark regular nodes as visited
    visited.insert(node->GetID());

    // Check if device ID changed from previous node in path
    int current_device_id = node->GetDeviceId();
    if (!current_path.empty()) {
      int prev_device_id = current_path.back()->GetDeviceId();
      if (prev_device_id != current_device_id) {
        // Save current path before device change
        savePath(std::move(current_path), prev_device_id);
        current_path.clear();
      }
    }

    // Handle child graph nodes specially
    if (node->GetType() == hipGraphNodeTypeGraph) {
      // Save path before child graph node (if any)
      if (!current_path.empty()) {
        int dev = current_path.back()->GetDeviceId();
        savePath(std::move(current_path), dev);
        current_path.clear();
      }

      // Get the child graph and recursively process it
      auto childGraphNode = reinterpret_cast<hip::ChildGraphNode*>(node);
      auto childGraph = childGraphNode->GetChildGraph();

      if (childGraph != nullptr) {
        // Validate and discover the complete child hierarchy.
        hip::Graph::GraphExecutionPaths child_graph_exec_paths;
        hipError_t status =
            childGraph->FindExecutionPathsHierarchical(child_graph_exec_paths);
        if (status != hipSuccess) {
          return status;
        }

        // Store the child graph paths
        int child_graph_index = static_cast<int>(graph_paths.child_graph_paths.size());
        graph_paths.child_graph_paths.push_back(std::move(child_graph_exec_paths));

        // Create a path containing just the child graph node
        std::vector<Node> child_node_path = {childGraphNode};
        savePath(child_node_path, current_device_id, childGraphNode, child_graph_index);
      }

      // Clear current path and continue with edges from the child graph node
      current_path.clear();
      const auto& edges = node->GetEdges();
      for (int i = static_cast<int>(edges.size()) - 1; i >= 0; --i) {
        st.push_back(edges[static_cast<size_t>(i)]);
      }

      continue;
    }

    // Regular node - add to current path
    current_path.push_back(node);

    // Edges are out degrees, Dependencies are in degrees
    const auto& edges = node->GetEdges();
    const auto& dependencies = node->GetDependencies();

    // Check if this is a fork node (multiple outgoing edges)
    bool is_fork = edges.size() > 1;
    // Check if this is a join node (multiple incoming dependencies)
    bool is_join = dependencies.size() > 1;

    if (is_fork || is_join) {
      // Save current path as a separate segment
      if (!current_path.empty()) {
        Node saved_join_node = nullptr;

        // For join nodes, save path without the join node itself
        // For fork nodes, save the complete path
        if (is_join) {
          saved_join_node = current_path.back();
          current_path.pop_back();
        }

        if (!current_path.empty()) {
          int dev = current_path.back()->GetDeviceId();
          savePath(current_path, dev);
        }
        current_path.clear();

        // For nodes that are both fork and join, save them as their own segment
        if (saved_join_node != nullptr && is_fork) {
          std::vector<Node> fork_join_segment = {saved_join_node};
          savePath(std::move(fork_join_segment), saved_join_node->GetDeviceId());
        }

        // Put the join node back in current_path for further traversal
        // But not if it's also a fork node, because we'll traverse branches separately
        if (saved_join_node != nullptr && !is_fork) {
          current_path.push_back(saved_join_node);
        }
      }

      // Traverse each branch until it hits a join
      for (int i = static_cast<int>(edges.size()) - 1; i >= 0; --i) {
        st.push_back(edges[static_cast<size_t>(i)]);
      }
    } else if (edges.size() == 1) {
      // Single edge - continue on same path
      st.push_back(edges[0]);
    }

    // Save any remaining path (handles leaf nodes and leaf join nodes)
    if (!current_path.empty() && edges.size() == 0) {
      int dev = current_path.back()->GetDeviceId();
      savePath(std::move(current_path), dev);
      current_path.clear();
    }
  }
  return hipSuccess;
}

// ================================================================================================
hipError_t Graph::CreateSegmentsFromPaths(
    const hip::Graph::GraphExecutionPaths& exec_paths) {
  // Clear previous segments
  segments_.clear();
  node_to_segment_id_.clear();

  // Process child graphs first so their segment priorities are cached before
  // parent segments read them.
  for (size_t i = 0; i < exec_paths.child_graph_paths.size(); ++i) {
    const auto& child_paths = exec_paths.child_graph_paths[i];
    if (child_paths.graph_ptr != nullptr) {
      hipError_t status = child_paths.graph_ptr->CreateSegmentsFromPaths(child_paths);
      if (status != hipSuccess) {
        return status;
      }
    }
  }

  // Create a segment for each execution path at this level.
  int segment_id = 0;
  for (size_t i = 0; i < exec_paths.paths.size(); ++i) {
    const auto& h_path = exec_paths.paths[i];
    if (h_path.nodes.empty()) continue;

    Segment segment;
    segment.id = segment_id;
    segment.dev_id = h_path.device_id;
    segment.nodes = h_path.nodes;
    segment.first_node = h_path.nodes.front();
    segment.last_node = h_path.nodes.back();

    // Preserve child graph information from hierarchical path.
    if (h_path.child_graph_node != nullptr && h_path.child_graph_paths_index >= 0) {
      auto childGraphNode = reinterpret_cast<hip::ChildGraphNode*>(h_path.child_graph_node);
      segment.child_graph_ptr = childGraphNode->GetChildGraph();
    }

    // Cache declared priority from kernel nodes and child graph segments.
    // Accumulate from Low upward so all-Low segments stay Low; unset kernel
    // nodes return Normal (0) which pulls the accumulator up via std::min.
    // Non-kernel nodes (memcpy, event, …) are skipped — if no kernel or
    // child-graph node is found the segment keeps its Normal default.
    int seg_prio = hip::Stream::Priority::Low;
    bool has_priority_node = false;
    for (const auto& node : segment.nodes) {
      if (node == nullptr) continue;
      int node_priority;
      if (node->GetType() == hipGraphNodeTypeKernel) {
        node_priority = static_cast<const GraphKernelNode*>(node)->GetDeclaredPriority();
      } else if (node->GetType() == hipGraphNodeTypeGraph) {
        Graph* child = node->GetChildGraph();
        if (child == nullptr || child->segments_.empty()) continue;
        node_priority = hip::Stream::Priority::Low;
        for (const auto& child_seg : child->segments_)
          node_priority = std::min(node_priority, child_seg.declared_priority);
      } else {
        continue;
      }
      seg_prio = std::min(seg_prio, node_priority);
      has_priority_node = true;
    }
    if (has_priority_node)
      segment.declared_priority = seg_prio;

    segments_.push_back(segment);

    // Map each node in this segment to the segment ID (local to this graph).
    for (const auto& node : segment.nodes) {
      node_to_segment_id_[node] = segment_id;
      node->segment_id_ = segment_id;
    }

    segment_id++;
  }

  return hipSuccess;
}

// ================================================================================================
bool Graph::TopologicalOrder(std::vector<Node>& TopoOrder) {
  std::queue<Node> q;
  std::unordered_map<Node, int> inDegree;
  for (auto entry : vertices_) {
    if (entry->GetInDegree() == 0) {
      q.push(entry);
    }
    inDegree[entry] = entry->GetInDegree();
  }
  while (!q.empty()) {
    Node node = q.front();
    TopoOrder.push_back(node);
    q.pop();
    for (auto edge : node->GetEdges()) {
      inDegree[edge]--;
      if (inDegree[edge] == 0) {
        q.push(edge);
      }
    }
  }
  if (GetNodeCount() == TopoOrder.size()) {
    return true;
  }
  return false;
}

std::vector<Node> Graph::GetUpdateTopoOrder() {
  amd::ScopedLock lock(updateTopoOrderLock_);
  if (updateTopoOrderVersion_ != topologyVersion_) {
    updateTopoOrder_.clear();
    TopologicalOrder(updateTopoOrder_);
    updateTopoOrderVersion_ = topologyVersion_;
  }
  return updateTopoOrder_;
}

// ================================================================================================
void Graph::clone(Graph* newGraph, bool cloneNodes) const {
  newGraph->pOriginalGraph_ = this;
  newGraph->topologyVersion_ = topologyVersion_;
  newGraph->originalTopologyVersion_ = topologyVersion_;
  newGraph->originalGraphId_ = id_;
  newGraph->nextNodeID_ = nextNodeID_;
  // Child graph nodes copied into an exec need an exec of their own; elsewhere a plain graph.
  const bool forExec = newGraph->IsExec();
  for (hip::GraphNode* entry : vertices_) {
    GraphNode* node = (forExec && entry->GetType() == hipGraphNodeTypeGraph)
        ? static_cast<const ChildGraphNode*>(entry)->CloneForExec()
        : entry->clone();
    node->originalNode_ = entry;
    node->SetParentGraph(newGraph);
    newGraph->vertices_.push_back(node);
    newGraph->clonedNodes_[entry] = node;
  }

  std::vector<Node> clonedEdges;
  std::vector<Node> clonedDependencies;
  for (auto node : vertices_) {
    const std::vector<Node>& edges = node->GetEdges();
    clonedEdges.clear();
    for (auto edge : edges) {
      clonedEdges.push_back(newGraph->clonedNodes_[edge]);
    }
    newGraph->clonedNodes_[node]->SetEdges(clonedEdges);
  }
  for (auto node : vertices_) {
    const std::vector<Node>& dependencies = node->GetDependencies();
    clonedDependencies.clear();
    for (auto dep : dependencies) {
      clonedDependencies.push_back(newGraph->clonedNodes_[dep]);
    }
    newGraph->clonedNodes_[node]->SetDependencies(clonedDependencies);
  }
  for (auto& userObj : graphUserObj_) {
    userObj.first->retain();
    newGraph->graphUserObj_.insert(userObj);
    // Clone graph should have its separate graph owned ref count = 1
    newGraph->graphUserObj_[userObj.first] = 1;
    userObj.first->owning_graphs_.insert(newGraph);
  }
  // Clone the root nodes to the new graph
  // Map original root node pointers to their cloned counterparts
  if (roots_.size() > 0) {
    for (size_t i = 0; i < roots_.size(); ++i) {
      if (roots_[i] != nullptr) {
        auto it = newGraph->clonedNodes_.find(roots_[i]);
        if (it != newGraph->clonedNodes_.end()) {
          newGraph->roots_[i] = it->second;
        } else {
          newGraph->roots_[i] = nullptr;
        }
      } else {
        newGraph->roots_[i] = nullptr;
      }
    }
  }
  newGraph->memAllocNodePtrs_ = memAllocNodePtrs_;

  if (!cloneNodes) {
    newGraph->clonedNodes_.clear();
  }
}

// ================================================================================================
Graph* Graph::clone() const {
  Graph* newGraph = new Graph(getCurrentDevice());
  clone(newGraph);
  return newGraph;
}

// ================================================================================================
bool GraphExecBase::isGraphExecValid(GraphExecBase* pGraphExec) {
  std::scoped_lock lock(graphExecSetLock_);
  if (graphExecSet_.find(pGraphExec) == graphExecSet_.end()) {
    return false;
  }
  return true;
}

// ================================================================================================
hipError_t GraphExecBase::CreateStreams(uint32_t num_streams, int devId) {
  std::scoped_lock lock(graphExecStreamCreateLock_);

  if (num_streams == 0) {
    ClPrint(amd::LOG_WARNING, amd::LOG_CODE,
            "[hipGraph] Attempting to create 0 streams for device %d", devId);
    return hipSuccess;
  }

  if (devId < 0 || static_cast<size_t>(devId) >= g_devices.size() || g_devices[devId] == nullptr) {
    ClPrint(amd::LOG_ERROR, amd::LOG_CODE, "[hipGraph] Invalid device ID %d for stream creation",
            devId);
    return hipErrorInvalidDevice;
  }

  // Check if streams already exist for this device
  if (parallel_streams_.find(devId) != parallel_streams_.end() &&
      !parallel_streams_[devId].empty()) {
    ClPrint(amd::LOG_WARNING, amd::LOG_CODE,
            "[hipGraph] Streams already exist for device %d, skipping creation", devId);
    return hipSuccess;
  }

  // num_streams is already capped by Init() but guard here defensively. On the
  // capture device the launch stream fills one slot, so create one fewer there.
  uint32_t capped = std::min(num_streams, DEBUG_HIP_FORCE_GRAPH_QUEUES);
  uint32_t max_streams = (devId == captureDeviceId_ && capped > 0) ? capped - 1 : capped;
  if (max_streams == 0) {
    return hipSuccess;
  }
  ClPrint(amd::LOG_INFO, amd::LOG_CODE, "[hipGraph] Creating %u parallel streams for device %d",
          max_streams, devId);
  parallel_streams_[devId].reserve(max_streams);
  // Track queue IDs already assigned to earlier internal streams so each new
  // stream avoids colliding with them at creation time.
  std::unordered_set<uint64_t> used_qids;
  for (uint32_t i = 0; i < max_streams; ++i) {
    auto stream = new hip::Stream(g_devices[devId], hip::Stream::Priority::Normal,
                                  hipStreamNonBlocking);

    if (!stream->Create()) {
      ClPrint(amd::LOG_ERROR, amd::LOG_CODE, "[hipGraph] Failed to create stream %u for device %d",
              i, devId);
      hip::Stream::Destroy(stream);
      for (auto& created_stream : parallel_streams_[devId]) {
        created_stream->vdev()->UnpinQueue();
        hip::Stream::Destroy(created_stream);
      }
      parallel_streams_[devId].clear();
      return hipErrorOutOfMemory;
    }

    // Pin the queue so dynamic queue management won't release it between launches
    stream->vdev()->PinQueue();
    // Acquire a queue that doesn't collide with previously created internal streams.
    // On the first stream (used_qids empty) this is a normal acquisition.
    if (!used_qids.empty()) {
      stream->vdev()->ReacquireQueueExcluding(used_qids);
    }
    used_qids.insert(stream->getQueueID());

    parallel_streams_[devId].push_back(stream);
  }
  return hipSuccess;
}

// ================================================================================================
// Creates the capture-device stream needed for cross-device launches (restores
// the full internal pool; CreateStreams() holds one slot back for same-device
// launches where the user stream fills it). Deferred to first cross-device use.
hipError_t GraphExecBase::EnsureCrossDeviceStream() {
  std::scoped_lock lock(graphExecStreamCreateLock_);

  // Callers pre-test the pointer, so a steady-state launch never takes this lock.
  if (cross_device_stream_ != nullptr) {
    return hipSuccess;
  }
  if (captureDeviceId_ < 0 || static_cast<size_t>(captureDeviceId_) >= g_devices.size() ||
      g_devices[captureDeviceId_] == nullptr) {
    ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
            "[hipGraph] Invalid capture device ID %d for cross-device stream creation",
            captureDeviceId_);
    return hipErrorInvalidDevice;
  }

  auto stream = new hip::Stream(g_devices[captureDeviceId_], hip::Stream::Priority::Normal,
                                hipStreamNonBlocking);
  if (!stream->Create()) {
    ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
            "[hipGraph] Failed to create cross-device stream for device %d", captureDeviceId_);
    hip::Stream::Destroy(stream);
    return hipErrorOutOfMemory;
  }

  auto& parallel_streams = parallel_streams_[captureDeviceId_];
  stream->vdev()->PinQueue();
  // Avoid colliding with the queues already held by the capture-device pool.
  std::unordered_set<uint64_t> used_qids;
  for (auto* existing : parallel_streams) {
    if (existing != nullptr) {
      used_qids.insert(existing->getQueueID());
    }
  }
  if (!used_qids.empty()) {
    stream->vdev()->ReacquireQueueExcluding(used_qids);
  }

  // Owned by parallel_streams_, so ~GraphExecBase() tears it down with the rest.
  parallel_streams.push_back(stream);
  cross_device_stream_ = stream;
  return hipSuccess;
}

// ================================================================================================
void GraphExecBase::FindStreamsReqPerDev() {
  // Count streams required per device based on stream-to-device mappings
  for (auto const& [stream_id, dev_ids] : streams_dev_ids_) {
    for (auto dev_id : dev_ids) {
      max_streams_dev_[dev_id]++;
    }
  }

  // Recursively process child graphs to determine their stream requirements
  for (auto node : vertices_) {
    if (node->GetType() == hipGraphNodeTypeGraph) {
      GraphExecSegmented* childNode = reinterpret_cast<ChildGraphNode*>(node)->GetChildExec();
      if (childNode == nullptr) {
        continue;
      }

      // Recursively find stream requirements for child graph
      childNode->FindStreamsReqPerDev();

      // Merge child graph's stream requirements with parent graph
      // Take the maximum streams needed per device to handle concurrent execution
      for (auto const& [dev_id, num_streams] : childNode->max_streams_dev_) {
        auto it = max_streams_dev_.find(dev_id);
        if (it != max_streams_dev_.end()) {
          // Device already has stream requirements - take the maximum
          max_streams_dev_[dev_id] = std::max(max_streams_dev_[dev_id], num_streams);
        } else {
          // New device - initialize with child graph's requirement
          max_streams_dev_[dev_id] = num_streams;
        }
      }
    }
  }
}

// ================================================================================================
hipError_t GraphExecSegmented::FindStreamsReqPerDevForSegments() {
  // For packet engine mode: analyze segments to determine stream requirements per device
  // We need to track the maximum number of concurrent segments per device at any level

  max_streams_dev_.clear();
  std::unordered_map<int, int> streams_per_dev_at_level;
  std::vector<GraphExecBase*> graphs_to_process{this};
  std::vector<GraphExecBase*> processed_graphs;
  std::unordered_set<GraphExecBase*> visited_graphs;

  while (!graphs_to_process.empty()) {
    GraphExecBase* graphExec = graphs_to_process.back();
    graphs_to_process.pop_back();
    if (graphExec == nullptr || !visited_graphs.insert(graphExec).second) {
      continue;
    }
    processed_graphs.push_back(graphExec);

    for (const auto& [level, segment_ids] : graphExec->segments_per_level_) {
      streams_per_dev_at_level.clear();

      // Count segments per device at this level
      for (int segment_id : segment_ids) {
        if (segment_id >= 0 && segment_id < static_cast<int>(graphExec->segments_.size())) {
          const auto& segment = graphExec->segments_[segment_id];

          streams_per_dev_at_level[segment.dev_id]++;
        }
      }

      // Update max streams per device based on this level's requirements
      for (const auto& [dev_id, count] : streams_per_dev_at_level) {
        max_streams_dev_[dev_id] = std::max(max_streams_dev_[dev_id], count);
      }
    }

    for (const auto& segment : graphExec->segments_) {
      if (segment.child_graph_ptr != nullptr) {
        auto childGraphExec = dynamic_cast<GraphExecBase*>(segment.child_graph_ptr);
        if (childGraphExec != nullptr) {
          graphs_to_process.push_back(childGraphExec);
        }
      }
    }
  }

  // Validate only after all nested child graphs have contributed their devices.
  if (max_streams_dev_.size() > 1) {
    ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
            "[hipGraph] Multi-device graph is not supported on the segment scheduling path");
    captureDeviceId_ = -1;
    return hipErrorNotSupported;
  }

  const int capture_device_id =
      max_streams_dev_.empty() ? hip::getCurrentDevice()->deviceId()
                               : max_streams_dev_.begin()->first;
  for (GraphExecBase* graph_exec : processed_graphs) {
    graph_exec->captureDeviceId_ = capture_device_id;
  }
  return hipSuccess;
}

// ================================================================================================
void GraphExecSegmented::RoundRobinStreamAssignment() {
  // max_streams_dev_ represents the total stream-slot count uniformly per device;
  // CreateStreams() does not adjust it. The capture device's slot 0 instead comes
  // from the launch stream (same-device) or EnsureCrossDeviceStream() (cross-device).
  auto getPoolSize = [&](int dev_id) -> size_t {
    auto it = max_streams_dev_.find(dev_id);
    return (it != max_streams_dev_.end() && it->second > 0)
               ? static_cast<size_t>(it->second) : 1;
  };

  // Sort segments by declared priority so high-priority segments get slot 0 (the launch stream).
  // Only reorder when the caller opts in via hipGraphInstantiateFlagUseNodePriority; recorded
  // priorities remain available for the flagged path regardless.
  const bool priority_declared = (flags_ & hipGraphInstantiateFlagUseNodePriority) != 0;
  auto priority_of = [&](int seg_id) -> int {
    if (seg_id >= 0 && seg_id < static_cast<int>(segments_.size()))
      return segments_[seg_id].declared_priority;
    return static_cast<int>(hip::Stream::Priority::Normal);
  };

  for (int level = 0; level <= max_dependency_level_; ++level) {
    auto it = segments_per_level_.find(level);
    if (it == segments_per_level_.end()) continue;

    // Per-device round-robin counters, reset per level so parallel segments on
    // the same device spread evenly across that device's stream pool.
    std::unordered_map<int, size_t> dev_idx;
    if (level == 0 && inherited_exec_stream_id_ >= 0) {
      dev_idx[inherited_exec_dev_id_] = static_cast<size_t>(inherited_exec_stream_id_);
    }

    if (priority_declared) {
      std::stable_sort(it->second.begin(), it->second.end(),
                       [&](int lhs, int rhs) { return priority_of(lhs) < priority_of(rhs); });
    }

    for (int seg_id : it->second) {
      auto& seg = segments_[seg_id];
      seg.stream_id = static_cast<int>(dev_idx[seg.dev_id]++ % getPoolSize(seg.dev_id));
    }
  }

  ComputeCompletionSignalFlags();
  // Collapse before children inherit stream ids, so a collapsed parent keeps its
  // child on the single stream the parent actually runs on.
  ApplyCollapseSelection();

  for (auto& segment : segments_) {
    if (segment.child_graph_ptr == nullptr) {
      continue;
    }
    auto* child = static_cast<GraphExecSegmented*>(segment.child_graph_ptr);
    child->max_streams_dev_ = max_streams_dev_;
    child->inherited_exec_stream_id_ = segment.stream_id;
    child->inherited_exec_dev_id_ = segment.dev_id;
    child->RoundRobinStreamAssignment();
  }
}

// ================================================================================================
void GraphExecSegmented::ComputeCompletionSignalFlags() {
  const bool leaf_sync_required = IsLeafNodeSyncRequired();
  for (auto& seg : segments_) {
    seg.needs_completion_signal = false;
    if (seg.segment_ids_edges.empty()) {
      // Leaf segments need a completion signal so the consumer can wait: the root
      // accumulate for a top-level leaf, or the parent segment's trailing batch
      // for a leaf of a child graph.
      if (leaf_sync_required) {
        seg.needs_completion_signal = true;
      }
      continue;
    }
    for (int edge_id : seg.segment_ids_edges) {
      if (edge_id >= 0 && edge_id < static_cast<int>(segments_.size())) {
        const auto& edge_seg = segments_[edge_id];
        // Signal needed if downstream segment is on a different stream OR a
        // different device — both cases require explicit HW synchronization.
        if (edge_seg.dev_id != seg.dev_id || edge_seg.stream_id != seg.stream_id) {
          seg.needs_completion_signal = true;
          break;
        }
      }
    }
  }
}

// ================================================================================================
// DFS-based stream assignment for segment DAG.
// Modeled after the classic path's ScheduleOneNode traversal pattern:
//   - linear chains stay on the same stream
//   - sid rotates at leaf segments (end of branch), not at forks
//   - DFS is started from every unscheduled segment (not just dependency-free
//     roots), with sid incrementing once per outer-loop iteration
//   - stream pool size is derived from graph parallelism, not DEBUG_HIP_FORCE_GRAPH_QUEUES
void GraphExecSegmented::DFSStreamAssignment() {
  // Use actual graph parallelism (max concurrent segments at any level) as the
  // pool size — avoids allocating more streams than the graph can use in parallel,
  // which would add unnecessary cross-stream barrier/signal overhead.
  auto getPoolSize = [&](int dev_id) -> int {
    auto it = max_streams_dev_.find(dev_id);
    return (it != max_streams_dev_.end() && it->second > 0) ? it->second : 1;
  };

  // Reset all stream IDs
  for (auto& seg : segments_) {
    seg.stream_id = -1;
  }

  // Child stream IDs are absolute in the shared parent pool, so start from the
  // parent child-node's stream; a root graph starts from pool slot 0.
  int sid = inherited_exec_stream_id_ >= 0 ? inherited_exec_stream_id_ : 0;

  // Mirrors ScheduleNodes(): iterate all segments, start a new DFS for each
  // unscheduled one with the current sid, then increment sid for the next entry.
  for (int i = 0; i < static_cast<int>(segments_.size()); ++i) {
    if (segments_[i].stream_id != -1) continue;

    // Determine pool size for this entry's device
    int pool = getPoolSize(segments_[i].dev_id);

    // Stack carries segment ids — sid is shared across the entire DFS from this
    // entry point, exactly like ScheduleOneNode's single `sid` variable.
    std::vector<int> pending;
    pending.push_back(i);

    while (!pending.empty()) {
      int cur_id = pending.back();
      pending.pop_back();

      if (cur_id < 0 || cur_id >= static_cast<int>(segments_.size())) continue;
      auto& cur = segments_[cur_id];

      if (cur.stream_id != -1) continue;

      cur.stream_id = sid % pool;

      // Push unassigned successors in reverse order (preserve left-to-right)
      bool end_of_branch = true;
      for (int j = static_cast<int>(cur.segment_ids_edges.size()) - 1; j >= 0; --j) {
        int edge_id = cur.segment_ids_edges[j];
        if (edge_id >= 0 && edge_id < static_cast<int>(segments_.size()) &&
            segments_[edge_id].stream_id == -1) {
          pending.push_back(edge_id);
          end_of_branch = false;
        }
      }

      // Rotate sid at leaf — mirrors ScheduleOneNode exactly
      if (end_of_branch) {
        sid = (sid + 1) % pool;
      }
    }

    // Mirrors ScheduleNodes()'s stream_id = (stream_id+1) % pool after each entry
    sid = (sid + 1) % pool;
  }

  ComputeCompletionSignalFlags();
  ApplyCollapseSelection();

  for (auto& segment : segments_) {
    if (segment.child_graph_ptr == nullptr) {
      continue;
    }
    auto* child = static_cast<GraphExecSegmented*>(segment.child_graph_ptr);
    child->max_streams_dev_ = max_streams_dev_;
    child->inherited_exec_stream_id_ = segment.stream_id;
    child->inherited_exec_dev_id_ = segment.dev_id;
    child->DFSStreamAssignment();
  }
}

// ================================================================================================
// Select stream assignment algorithm (DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING):
//   0 = Collapse (with existing ROI check + max_level<=4 guard) then round-robin
//   1 = Round-robin only, no collapse
//   2 = DFS only, no collapse
void GraphExecSegmented::SelectStreamAssignment() {
  if (DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING == 1) {
    ClPrint(amd::LOG_INFO, amd::LOG_CODE,
            "[hipGraph] SelectStreamAssignment: round-robin, no collapse (%zu segs)",
            segments_.size());
    RoundRobinStreamAssignment();
  } else if (DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING == 2) {
    ClPrint(amd::LOG_INFO, amd::LOG_CODE,
            "[hipGraph] SelectStreamAssignment: DFS, no collapse (%zu segs)", segments_.size());
    DFSStreamAssignment();
  } else {
    // 0 = collapse-eligible (ROI heuristic + max_level<=4) then round-robin.
    // The max_level guard prevents collapse on deep graphs where multi-stream
    // overlap is genuinely valuable.
    const bool deep_graph = max_dependency_level_ > 4;
    if (deep_graph) {
      ClPrint(amd::LOG_INFO, amd::LOG_CODE,
              "[hipGraph] SelectStreamAssignment: deep graph (max_level=%d>4), skip collapse -> "
              "round-robin (%zu segs)",
              max_dependency_level_, segments_.size());
    } else {
      ClPrint(amd::LOG_INFO, amd::LOG_CODE,
              "[hipGraph] SelectStreamAssignment: collapse-eligible (max_level=%d) -> round-robin "
              "(%zu segs)",
              max_dependency_level_, segments_.size());
    }
    RoundRobinStreamAssignment();
  }
}

// ================================================================================================
void GraphExecSegmented::ApplyCollapseSelection() {
  const bool collapse_eligible = (DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING == 0) &&
                                 (max_dependency_level_ <= 4);
  if (!collapse_eligible || !ShouldCollapseToSingleStream()) {
    return;
  }

  // A collapsed child graph must stay on its parent child-node's absolute stream;
  // only the root graph defaults to stream 0.
  const int collapse_stream = inherited_exec_stream_id_ >= 0 ? inherited_exec_stream_id_ : 0;
  for (auto& segment : segments_) {
    segment.stream_id = collapse_stream;
    // Every segment is on one (device, stream), so no completion signal is consumed. This
    // includes leaves: ComputeCompletionSignalFlags() would re-enable them because leaf sync
    // is required for any multi-segment graph, and PASS 1 would then allocate and patch unused
    // signals on every launch. Same as develop's PASS 0.
    segment.needs_completion_signal = false;
  }
}

// ================================================================================================
// Barrier-ROI heuristic.
//
// Multi-stream segment scheduling only pays off when the device-side overlap it
// unlocks exceeds the cost of the cross-stream barriers/signals it requires. For
// launch-overhead-bound graphs (many tiny kernels, near-serial dependencies) the
// barriers have a high overhead: collapsing every segment onto one in-order stream
// removes them entirely and is measurably faster on both the launch and the
// instantiate path.
//
// Both sides are estimated in cheap structural units, with no device timing:
//   * barrier_est   = number of barrier *packets* multi-stream would emit. This
//                     mirrors BuildSyncPlan's materialization rather than the raw
//                     dependency count: a single barrier packet resolves up to 5
//                     dependencies ((deps + 4) / 5 packets), and a lone
//                     dependency is folded into the segment's ext kernel-dispatch
//                     packet with no separate barrier at all. SelectStream-
//                     Assignment() has already run by the time this is called, so
//                     only *cross-stream/device* deps are counted (same-stream
//                     deps are ordered by the in-order queue and emit no barrier),
//                     matching what PASS 2/PASS 3 of BuildSyncPlan actually do.
//   * signal_est    = number of completion *signals* multi-stream would emit.
//                     Reuses each segment's needs_completion_signal flag (set by
//                     SelectStreamAssignment with the same cross-stream/leaf
//                     criteria BuildSyncPlan uses), so producers whose consumers
//                     share their stream are not over-counted. Signals are real
//                     per-launch host cost (signal-pool acquire + packet patch)
//                     that the barrier count alone misses, so they belong in the
//                     ROI denominator alongside barriers.
//   * parallel_slack = total work - critical-path work. The work that is
//                      genuinely off the longest dependency chain and could
//                      therefore overlap on another stream. Work is measured in
//                      machine-occupancy passes, not node count: each kernel
//                      weighs ceil(launch_threads / machine_threads) (>=1), so a
//                      kernel that fills the GPU once is 1 unit and one needing N
//                      passes is N. Non-kernel nodes and sub-machine launches are
//                      1 unit, preserving the original node-count behaviour for
//                      the small launch-bound kernels the gate targets. This is
//                      what keeps two *long-running* independent kernels multi-
//                      stream (their slack outgrows the threshold) while tiny
//                      independent kernels (e.g. PyFR's stubs) still collapse.
//
// Collapse when parallel_slack < min_overlap * (barrier_est + signal_est): i.e.
// keep multi-stream only when each unit of cross-stream sync overhead buys at
// least min_overlap nodes of overlappable work. Folding collapse onto the launch
// stream removes both barriers and signals (it runs inline, 0/0), so the full
// sync cost is what multi-stream genuinely pays over collapse. Tunable via
// DEBUG_HIP_GRAPH_MIN_OVERLAP; 0 disables the gate.
//
// DEBUG_HIP_GRAPH_COLLAPSE_RULE=1 (C1) checks first for a cross-stream edge that touches a node
// that isn't AQL-captured (its producer segment's last node or its consumer segment's first node:
// host<->device memcpy, host, event and memory nodes; not a child graph node, which synchronizes
// its own nodes): such an edge is synchronized across engines on every launch, so the graph
// collapses. Otherwise the slack rule applies only if
// DEBUG_HIP_GRAPH_MIN_OVERLAP is set explicitly. Rule 0 is the slack rule alone, as before.
bool GraphExecSegmented::ShouldCollapseToSingleStream() const {
  const uint32_t rule = DEBUG_HIP_GRAPH_COLLAPSE_RULE;
  const uint32_t min_overlap =
      ((rule == 1) && flagIsDefault(DEBUG_HIP_GRAPH_MIN_OVERLAP)) ? 0 : DEBUG_HIP_GRAPH_MIN_OVERLAP;
  if ((rule == 0) && (min_overlap == 0)) {  // gate disabled
    ClPrint(amd::LOG_DEBUG, amd::LOG_CODE,
            "[hipGraph] Single-stream gate: rule=%u segments=%zu decided by none (min_overlap=0) "
            "-> keep multi-stream",
            rule, segments_.size());
    return false;
  }
  if (segments_.size() < 2) return false;               // nothing to parallelize

  const int dev0 = segments_.front().dev_id;
  for (const auto& seg : segments_) {
    if (seg.dev_id != dev0) return false;
  }

  if (rule == 1) {
    // A child graph node is a segment of its own, launched with its own synchronization, so its
    // capture status (false unless set) doesn't describe the edges into or out of it: multi-stream
    // child graphs with kernels, a memcpy or a host node inside measured 13-24% faster than
    // collapsed
    auto uncaptured = [](Node node) {
      return (node->GetType() != hipGraphNodeTypeGraph) && !node->GraphCaptureEnabled();
    };
    for (const auto& seg : segments_) {
      for (int dep_id : seg.segment_ids_dependencies) {
        if (dep_id < 0 || dep_id >= static_cast<int>(segments_.size())) continue;
        const auto& dep_seg = segments_[dep_id];
        if (dep_seg.stream_id == seg.stream_id) continue;
        const bool consumer_uncaptured = !seg.nodes.empty() && uncaptured(seg.nodes.front());
        const bool producer_uncaptured = !dep_seg.nodes.empty() && uncaptured(dep_seg.nodes.back());
        if (consumer_uncaptured || producer_uncaptured) {
          ClPrint(amd::LOG_DEBUG, amd::LOG_CODE,
                  "[hipGraph] Single-stream gate: rule=%u segments=%zu decided by uncaptured-edge "
                  "(segment %d -> %d, %s node uncaptured) -> collapse to single stream",
                  rule, segments_.size(), dep_id, seg.id,
                  producer_uncaptured ? "producer's last" : "consumer's first");
          return true;
        }
      }
    }
    if (min_overlap == 0) {
      ClPrint(amd::LOG_DEBUG, amd::LOG_CODE,
              "[hipGraph] Single-stream gate: rule=%u segments=%zu decided by none "
              "(no uncaptured cross-stream edge, slack rule off) -> keep multi-stream",
              rule, segments_.size());
      return false;
    }
  }

  size_t machine_threads = 0;
  if (dev0 >= 0) {
    const auto& dinfo = g_devices[dev0]->devices()[0]->info();
    machine_threads = static_cast<size_t>(dinfo.maxComputeUnits_) * dinfo.maxThreadsPerCU_;
  }
  auto node_work = [machine_threads](Node n) -> size_t {
    if (n == nullptr || n->GetType() != hipGraphNodeTypeKernel) return 1;
    const size_t threads = static_cast<GraphKernelNode*>(n)->GetLaunchThreadCount();
    if (threads == 0 || machine_threads == 0) return 1;
    return std::max<size_t>(1, (threads + machine_threads - 1) / machine_threads);
  };

  size_t barrier_est = 0;
  size_t signal_est = 0;
  size_t total_work = 0;
  std::vector<size_t> seg_work(segments_.size(), 0);
  for (size_t i = 0; i < segments_.size(); ++i) {
    const auto& seg = segments_[i];
    size_t cross_deps = 0;
    for (int dep_id : seg.segment_ids_dependencies) {
      if (dep_id < 0 || dep_id >= static_cast<int>(segments_.size())) continue;
      const auto& dep_seg = segments_[dep_id];
      if (dep_seg.dev_id != seg.dev_id || dep_seg.stream_id != seg.stream_id) {
        ++cross_deps;
      }
    }
    if (cross_deps >= 2) {
      barrier_est += (cross_deps + 4) / 5;
    }
    if (seg.needs_completion_signal) {
      ++signal_est;
    }
    for (Node n : seg.nodes) seg_work[i] += node_work(n);
    total_work += seg_work[i];
  }
  const size_t sync_cost = barrier_est + signal_est;
  if (sync_cost == 0) {
    ClPrint(amd::LOG_DEBUG, amd::LOG_CODE,
            "[hipGraph] Single-stream gate: rule=%u segments=%zu decided by slack (no cross-stream "
            "sync) -> keep multi-stream",
            rule, segments_.size());
    return false;
  }

  std::vector<size_t> cp(segments_.size(), 0);
  size_t critical_path_work = 0;
  for (int level = 0; level <= max_dependency_level_; ++level) {
    auto it = segments_per_level_.find(level);
    if (it == segments_per_level_.end()) continue;
    for (int seg_id : it->second) {
      if (seg_id < 0 || seg_id >= static_cast<int>(segments_.size())) continue;
      const auto& seg = segments_[seg_id];
      size_t best_dep = 0;
      for (int dep_id : seg.segment_ids_dependencies) {
        if (dep_id < 0 || dep_id >= static_cast<int>(segments_.size())) continue;
        best_dep = std::max(best_dep, cp[dep_id]);
      }
      cp[seg_id] = best_dep + seg_work[seg_id];
      critical_path_work = std::max(critical_path_work, cp[seg_id]);
    }
  }

  const size_t parallel_slack =
      (total_work > critical_path_work) ? (total_work - critical_path_work) : 0;
  const bool collapse = parallel_slack < static_cast<size_t>(min_overlap) * sync_cost;

  ClPrint(amd::LOG_DEBUG, amd::LOG_CODE,
          "[hipGraph] Single-stream gate: rule=%u segments=%zu decided by slack: work=%zu "
          "critical_path=%zu slack=%zu barrier_packets~=%zu signals~=%zu sync_cost=%zu "
          "min_overlap=%u -> %s",
          rule, segments_.size(), total_work, critical_path_work, parallel_slack, barrier_est,
          signal_est, sync_cost, min_overlap,
          collapse ? "collapse to single stream" : "keep multi-stream");
  return collapse;
}

// Carries the per-launch state needed by the completion callback: the graph
// whose refcount to drop and all root/child signal sets to recycle.
struct GraphLaunchCleanup {
  GraphExecBase* exec;
  std::vector<GraphLaunchSignalSet> signal_sets;
};

// ================================================================================================
// GraphExecClassic — PAL/Windows path: classic topological enqueue, no AQL capture.
// ================================================================================================
hipError_t GraphExecClassic::Init() {
  hipError_t status = hipSuccess;

  // ScheduleNodes does DFS stream assignment + TopologicalOrder
  status = ScheduleNodes();
  if (status != hipSuccess) {
    return status;
  }

  if (max_streams_ >= 1) {
    FindStreamsReqPerDev();

    if (max_streams_dev_.size() == 1) {
      captureDeviceId_ = max_streams_dev_.begin()->first;
    } else if (max_streams_dev_.size() > 1) {
      ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
              "[hipGraph] Multi-device graph is not supported for classic scheduling path");
      captureDeviceId_ = -1;
      return hipErrorNotSupported;
    }
    for (auto& [dev_id, count] : max_streams_dev_) {
      count = std::min(count, static_cast<int>(DEBUG_HIP_FORCE_GRAPH_QUEUES));
    }

    for (auto const& [dev_id, num_streams] : max_streams_dev_) {
      if (num_streams > 0) {
        status = CreateStreams(num_streams, dev_id);
        if (status != hipSuccess) {
          return status;
        }
      }
    }
  }

  return status;
}

// ================================================================================================
bool GraphExecBase::TopologicalOrder() {
  if (!Graph::TopologicalOrder(topoOrder_)) {
    return false;
  }
  memAllocNodes_.clear();
  for (auto* node : topoOrder_) {
    if (node->GetType() == hipGraphNodeTypeMemAlloc) {
      memAllocNodes_.push_back(static_cast<GraphMemAllocNode*>(node));
    }
  }
  return true;
}

// ================================================================================================
hipError_t GraphExecClassic::Run(hip::Stream* launch_stream) {
  hipError_t status = hipSuccess;

  {
    std::shared_lock<std::shared_mutex> trim_guard(graphExecTrimLock_);
    std::shared_lock<std::shared_mutex> update_guard(execUpdateLock_);
    this->retain();
  }

  Node firstNode = topoOrder_.empty() ? nullptr : topoOrder_[0];

  if (flags_ & hipGraphInstantiateFlagAutoFreeOnLaunch) {
    if (firstNode != nullptr) {
      auto* parentGraph = firstNode->GetParentGraph();
      auto* pool = parentGraph->Device()->GetGraphMemoryPool();
      for (auto* node : memAllocNodes_) {
        node->ReleaseCachedMapping(pool, launch_stream);
      }
      parentGraph->FreeAllMemory(launch_stream);
      parentGraph->memalloc_nodes_ = 0;
      if (!AMD_DIRECT_DISPATCH) {
        launch_stream->finish();
      }
    }
  }

  if (repeatLaunch_ == true) {
    if (firstNode != nullptr && firstNode->GetParentGraph()->GetMemAllocNodeCount() > 0) {
      this->release();
      return hipErrorInvalidValue;
    }
  } else {
    repeatLaunch_ = true;
  }

  ClPrint(amd::LOG_DEBUG, amd::LOG_CODE, "GraphExecClassic::Run max_streams: %d, on device: %d",
          max_streams_, launch_stream->DeviceId());

  launch_stream->vdev()->SetPreferredQueue();
  launch_stream->vdev()->AcquireQueueWithPreference();
  UpdateStreams(launch_stream);

  if (max_streams_ == 1 && captureDeviceId_ != launch_stream->DeviceId()) {
    for (size_t i = 0; i < topoOrder_.size(); i++) {
      topoOrder_[i]->SetStream(launch_stream);
      status = topoOrder_[i]->CreateCommand(topoOrder_[i]->GetQueue());
      if (status != hipSuccess) {
        this->release();
        return status;
      }
      status = topoOrder_[i]->EnqueueCommands(launch_stream);
      if (status != hipSuccess) {
        this->release();
        return status;
      }
    }
  } else {
    // Execute all nodes in the graph
    status = RunNodes();
    if (status != hipSuccess) {
      LogError("Failed to launch nodes!");
      this->release();
      return status;
    }
  }

  if (DEBUG_HIP_GRAPH_DOT_PRINT == 2 && !graph_dumped_) {
    graph_dumped_ = true;
    std::string filename =
        "graph_" + std::to_string(amd::Os::getProcessId()) + "_dot_print_launch_1";
    hipError_t dot_status = ihipGraphDebugDotPrint(this, filename.c_str(), 0);
    if (dot_status == hipSuccess) {
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_CODE, "[hipGraph] graph dump:%s", filename.c_str());
    }
  }

  // Enqueue a lightweight marker to carry the launch-complete callback.
  auto* marker = new amd::Marker(*launch_stream, kMarkerDisableFlush, {});
  marker->setCommandEntryScope(amd::Device::kCacheStateIgnore);
  amd::Event& event = marker->event();
  constexpr bool kBlocking = false;
  auto* cleanup = new GraphLaunchCleanup();
  cleanup->exec = this;
  if (!event.setCallback(CL_COMPLETE, GraphExecBase::OnLaunchComplete, cleanup, kBlocking)) {
    launch_stream->finish();
    GraphExecBase::OnLaunchComplete(nullptr, CL_COMPLETE, cleanup);
    marker->release();
    return hipErrorInvalidHandle;
  }
  marker->enqueue();
  marker->release();
  return status;
}

// ================================================================================================
hipError_t GraphExecSegmented::Init() {
  hipError_t status = hipSuccess;

  // Schedule nodes into segments for batch execution
  status = ScheduleNodesIntoBatches();
  if (status != hipSuccess) {
    return status;
  }

  // Allocate kernel argument manager for packet capture
  if (kernArgManager_ == nullptr) {
    SetKernelArgManager(new GraphKernelArgManager());
  }

  // captureDeviceId_ is set inside FindStreamsReqPerDevForSegments() from
  // max_streams_dev_ once all segments are analysed. Must run unconditionally
  // so that captureDeviceId_ is valid before CaptureAQLPackets/BuildSyncPlan.
  status = FindStreamsReqPerDevForSegments();
  if (status != hipSuccess) {
    return status;
  }

  // create extra stream to avoid queue collision with the default execution stream
  if (max_streams_ >= 1) {
    // Cap per-device stream counts to the hardware queue limit.
    // SelectStreamAssignment() reads max_streams_dev_ to assign segment stream ids,
    // so both must see the capped values.
    for (auto& [dev_id, count] : max_streams_dev_) {
      count = std::min(count, static_cast<int>(DEBUG_HIP_FORCE_GRAPH_QUEUES));
    }
  }

  // Select and apply stream assignment before packet capture so that BuildSyncPlan
  // (called inside CaptureAQLPackets) can see each segment's stream_id and
  // skip same-stream dependency barriers.
  SelectStreamAssignment();

  if (!max_streams_dev_.empty()) {
    // FindStreamsReqPerDevForSegments() determines the shared pool size. Reduce
    // it to one only when every segment in the parent/child hierarchy was
    // assigned absolute stream 0 after collapse selection.
    bool all_segments_on_stream_zero = true;
    std::vector<GraphExecSegmented*> graphs_to_process{this};
    while (!graphs_to_process.empty() && all_segments_on_stream_zero) {
      auto* graph = graphs_to_process.back();
      graphs_to_process.pop_back();
      for (const auto& segment : graph->segments_) {
        if (segment.stream_id != 0) {
          all_segments_on_stream_zero = false;
          break;
        }
        if (segment.child_graph_ptr != nullptr) {
          graphs_to_process.push_back(
              static_cast<GraphExecSegmented*>(segment.child_graph_ptr));
        }
      }
    }
    if (all_segments_on_stream_zero) {
      max_streams_dev_[captureDeviceId_] = 1;
    }
  }

  // For graph nodes capture AQL packets to dispatch them directly during graph launch.
  // Stream assignment and collapse selection are final before packet materialization.
  status = CaptureAQLPackets();
  if (status != hipSuccess) {
    return status;
  }

  uint32_t total_streams = 0;
  for (auto const& [dev_id, count] : max_streams_dev_) {
    total_streams += static_cast<uint32_t>(std::max(count, 0));
  }
  ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_CODE,
          "[hipGraph] Init: %zu device(s), %u total stream(s) (per-device cap: %u)",
          max_streams_dev_.size(), total_streams, DEBUG_HIP_FORCE_GRAPH_QUEUES);
  for (auto const& [dev_id, num_streams] : max_streams_dev_) {
    if (num_streams > 0) {
      status = CreateStreams(num_streams, dev_id);
      if (status != hipSuccess) {
        return status;
      }
    }
  }

  return status;
}

//! Chunk size to add to kern arg pool
constexpr uint32_t kKernArgChunkSize = 128 * Ki;
// ================================================================================================
void GraphExecSegmented::GetKernelArgSizeForGraph(std::unordered_map<int, size_t>& kernArgSizeForGraph) {
  // Calculate the kernel argument size required for all graph kernel nodes
  // when GPU packet capture is enabled

  if (!segments_.empty()) {
    for (const auto& segment : segments_) {
      // Handle child graph segments - skip node iteration, process recursively
      if (segment.child_graph_ptr != nullptr) {
        auto childGraphExec = dynamic_cast<GraphExecSegmented*>(segment.child_graph_ptr);
        if (childGraphExec != nullptr) {
          // Child graphs share the same kernel arg manager as parent
          if (childGraphExec->GetKernelArgManager() == nullptr) {
            auto kernArgMgr = GetKernelArgManager();
            if (kernArgMgr != nullptr) {
              kernArgMgr->retain();  // Increment ref count for child's reference
              childGraphExec->SetKernelArgManager(kernArgMgr);
            }
          }
          childGraphExec->GetKernelArgSizeForGraph(kernArgSizeForGraph);
        }
        continue;  // Skip processing nodes in this segment
      }

      // Process regular nodes in this segment
      for (hip::GraphNode* node : segment.nodes) {
        if (node->GraphCaptureEnabled()) {
          // Accumulate the kernel argument size for each device
          kernArgSizeForGraph[node->dev_id_] += node->GetKerArgSize();
        }
      }
    }
  }
}
// ================================================================================================
// Enable or disable a graph node's packets in the batch
// Simply updates the enabled state and count of disabled nodes
void GraphExecSegmented::PacketBatch::setEnabled(GraphNode* node, bool enabled) {
  auto it = nodeToRangeIndex.find(node);
  if (it == nodeToRangeIndex.end()) {
    return;
  }
  NodeRange& range = nodeRanges[it->second];
  // Early return if state hasn't changed
  if (range.enabled == enabled) {
    return;
  }
  // Update counter based on state change
  if (enabled) {
    // Node being enabled: decrement counter
    // Defensive check to prevent underflow
    if (disabledNodeCount > 0) {
      disabledNodeCount--;
    }
  } else {
    // Node being disabled: increment counter
    disabledNodeCount++;
  }
  range.enabled = enabled;
  filteredCacheValid = false;
}

// ================================================================================================
// Rebuild cached filtered lists of enabled packets.
// Barrier packets (prepended/appended by BuildSyncPlan) live in dispatchPackets
// but are not tracked in nodeRanges.  A linear scan with a per-index enabled
// bitmap preserves them while filtering out disabled node packets.
// ================================================================================================
// True when |fullHeader| is a format-4 ext dispatch, which carries a launch descriptor.
static bool HasLaunchDescriptor(uint32_t fullHeader) {
  constexpr uint32_t kPktTypeMask = 0xFF;
  constexpr uint32_t kVendorSpecificType = 0;
  constexpr uint32_t kExtDispatchWithLaunchDescriptor = 4;
  return ((fullHeader & kPktTypeMask) == kVendorSpecificType) &&
         (((fullHeader >> 16) & 0xFF) == kExtDispatchWithLaunchDescriptor);
}

static bool HasLaunchDescriptors(const std::vector<uint32_t>& fullHeaders) {
  return std::any_of(fullHeaders.begin(), fullHeaders.end(), HasLaunchDescriptor);
}

void GraphExecSegmented::PacketBatch::rebuildFilteredLists(
    std::vector<amd::Device::HwEventPatch>& patch_list) {
  if (filteredCacheValid) {
    return;
  }

  // Default every packet to enabled; mark disabled-node packets false.
  std::vector<bool> packetEnabled(dispatchPackets.size(), true);
  for (const auto& range : nodeRanges) {
    if (!range.enabled) {
      for (size_t j = 0; j < range.packetCount; ++j) {
        packetEnabled[range.startIndex + j] = false;
      }
    }
  }

  enabledPackets.clear();
  enabledKernelNames.clear();
  filteredFlatPacketData.clear();
  filteredValidPacketFullHeaders.clear();
  filteredFlatMetadataData.clear();
  filteredIndex.assign(dispatchPackets.size(), kNotFiltered);

  enabledPackets.reserve(dispatchPackets.size());
  enabledKernelNames.reserve(dispatchPackets.size());
  filteredFlatPacketData.reserve(dispatchPackets.size() * kAqlPktSize);
  filteredValidPacketFullHeaders.reserve(dispatchPackets.size());
  filteredFlatMetadataData.reserve(dispatchPackets.size() * kMetadataPktSize);

  const bool hasMetadata = !dispatchMetadataPackets.empty();

  // The first packet carries the segment's one dependency in its dep_signal. With its node
  // disabled, the reserved standalone barrier takes over that wait ahead of the other packets.
  const bool splice_dep_barrier =
      fallbackDepBarrier != nullptr && !packetEnabled.empty() && !packetEnabled[0];
  if (splice_dep_barrier) {
    enabledPackets.push_back(fallbackDepBarrier);
    enabledKernelNames.push_back(nullptr);
    appendPacketToFlatBuffer(fallbackDepBarrier, nullptr, filteredFlatPacketData,
                             filteredValidPacketFullHeaders, filteredFlatMetadataData);
  }

  for (size_t i = 0; i < dispatchPackets.size(); ++i) {
    if (packetEnabled[i]) {
      size_t filteredIdx = enabledPackets.size();
      enabledPackets.push_back(dispatchPackets[i]);
      enabledKernelNames.push_back(dispatchKernelNames[i]);
      const uint8_t* metadata_raw =
          (hasMetadata && i < dispatchMetadataPackets.size()) ? dispatchMetadataPackets[i]
                                                              : nullptr;
      appendPacketToFlatBuffer(dispatchPackets[i], metadata_raw, filteredFlatPacketData,
                               filteredValidPacketFullHeaders, filteredFlatMetadataData);
      filteredIndex[i] = filteredIdx;
    }
  }
  // Only the original first packet carries the segment's dependency; a later packet moved to the
  // front by disabling the first node keeps its barrier bit.
  if (!packetEnabled.empty() && packetEnabled[0]) {
    clearFirstBarrierBit(filteredValidPacketFullHeaders);
  }

  // Re-point flat_packet pointers in patch_list into filteredFlatPacketData.
  for (auto& owned : ownedPatches) {
    auto& patch = patch_list[owned.patch];
    // The reserved dependency barrier sits at filtered slot 0 when spliced in. Otherwise patch
    // its standalone copy, which is never dispatched, rather than a stale slot of an earlier
    // filtered buffer.
    if (patch.packet == fallbackDepBarrier) {
      if (splice_dep_barrier) {
        pointPatchAtSlot(patch, filteredFlatPacketData, filteredFlatMetadataData, 0);
      } else {
        patch.flat_packet = nullptr;
        patch.flat_metadata = nullptr;
      }
      continue;
    }

    const size_t idx = findAndCachePacketSlot(owned, patch.packet);
    if (filteredIndex[idx] != kNotFiltered) {
      pointPatchAtSlot(patch, filteredFlatPacketData, filteredFlatMetadataData,
                       filteredIndex[idx]);
      continue;
    }

    // The patch's packet was disabled.
    // Only completion signals are relocatable here. Any other patch on a disabled packet
    // (its dependency is covered by fallbackDepBarrier) goes to the unfiltered copy, which is
    // not dispatched while nodes are disabled; a pointer left in an earlier filtered buffer
    // could now land on a different packet.
    if (patch.dep_slot != amd::Device::HwEventPatch::kCompletionSignal) {
      pointPatchAtSlot(patch, flatPacketData, flatMetadataData, idx);
      continue;
    }

    if (!enabledPackets.empty()) {
      // Relocate the signal to the last still-enabled packet of this batch.
      const size_t last_idx = enabledPackets.size() - 1;
      pointPatchAtSlot(patch, filteredFlatPacketData, filteredFlatMetadataData, last_idx);
    } else if (fallbackBarrier != nullptr) {
      // Every node packet in this batch is disabled: no packet remains to host
      // the signal. Splice the reserved standalone barrier into the *filtered*
      // buffer only — dispatchPackets/flatPacketData stay untouched.
      const size_t fallback_idx = enabledPackets.size();
      enabledPackets.push_back(fallbackBarrier);
      enabledKernelNames.push_back(nullptr);
      appendPacketToFlatBuffer(fallbackBarrier, nullptr, filteredFlatPacketData,
                               filteredValidPacketFullHeaders, filteredFlatMetadataData);
      pointPatchAtSlot(patch, filteredFlatPacketData, filteredFlatMetadataData, fallback_idx);
    }
  }

  filteredHasLaunchDescriptors = HasLaunchDescriptors(filteredValidPacketFullHeaders);
  filteredCacheValid = true;
}

// ================================================================================================
// Restore flat_packet pointers in patch_list back to flatPacketData.
// Called when all nodes are re-enabled (disabledNodeCount == 0) so that
// ApplyHwEventPatches writes into the buffer the dispatch path will use.
// ================================================================================================
void GraphExecSegmented::PacketBatch::restorePatchListPointers(
    std::vector<amd::Device::HwEventPatch>& patch_list) {
  for (auto& owned : ownedPatches) {
    auto& patch = patch_list[owned.patch];
    // The reserved dependency barrier is not in flatPacketData; its filtered slot is stale.
    if (patch.packet == fallbackDepBarrier) {
      patch.flat_packet = nullptr;
      patch.flat_metadata = nullptr;
      continue;
    }
    const size_t idx = findAndCachePacketSlot(owned, patch.packet);
    pointPatchAtSlot(patch, flatPacketData, flatMetadataData, idx);
  }
}

// ================================================================================================
void GraphExecSegmented::PacketBatch::pointPatchAtSlot(amd::Device::HwEventPatch& patch,
                                                       amd::AlignedVector64<uint8_t>& flatData,
                                                       std::vector<uint8_t>& flatMetadata,
                                                       size_t idx) {
  patch.flat_packet = flatData.data() + idx * kAqlPktSize;
  patch.flat_metadata = flatMetadata.data() + idx * kMetadataPktSize;
}

// ================================================================================================
size_t GraphExecSegmented::PacketBatch::findAndCachePacketSlot(OwnedPatch& owned,
                                                               const uint8_t* packet) {
  if (owned.slot < dispatchPackets.size() && dispatchPackets[owned.slot] == packet) {
    return owned.slot;
  }
  auto it = std::find(dispatchPackets.begin(), dispatchPackets.end(), packet);
  // fallbackDepBarrier is the only owned packet that is not in the batch, and callers skip it
  // before this search. A miss means an update removed the packet and left the patch on it.
  assert(it != dispatchPackets.end() && "patch packet is not in its batch");
  owned.slot = static_cast<size_t>(it - dispatchPackets.begin());
  return owned.slot;
}

// ================================================================================================
hipError_t GraphExecSegmented::CaptureAndFormPacketsForGraph(bool reuseKernargSlots) {
  hipError_t status = hipSuccess;

  // Clear previous batches
  segmentBatches_.clear();
  nodeToPacketBatch_.clear();

  // Process nodes from segments
  for (const auto& segment : segments_) {
    // Child-graph segments: create a SegmentBatch with leading + trailing empty batches
    // so BuildSyncPlan can prepend dep barriers and append a completion barrier
    if (segment.child_graph_ptr != nullptr) {
      auto [it, inserted] = segmentBatches_.emplace(segment.id, segment.id);
      auto& childSegBatch = it->second;
      childSegBatch.node_capture_status.resize(segment.nodes.size(), false);
      childSegBatch.has_uncaptured_nodes = true;
      childSegBatch.packet_batches.emplace_back();  // leading: dep barriers, child entry
      childSegBatch.packet_batches.emplace_back();  // trailing: completion barrier
      continue;
    }

    // Always create a SegmentBatch for every non-child-graph segment
    auto [it, inserted] = segmentBatches_.emplace(segment.id, segment.id);
    // Initialize node_capture_status for this segment
    auto& currentSegBatch = it->second;
    currentSegBatch.node_capture_status.resize(segment.nodes.size(), false);

    bool first_node_is_uncaptured = !segment.nodes.empty() &&
                                    !segment.nodes[0]->GraphCaptureEnabled();

    // Leading empty batch: gives BuildSyncPlan a slot to prepend the cross-dep
    // BARRIER_AND so it physically precedes the uncaptured node's GPU commands.
    if (first_node_is_uncaptured) {
      currentSegBatch.packet_batches.emplace_back();
    }

    size_t i = 0;
    while (i < segment.nodes.size()) {
      auto& node = segment.nodes[i];

      // Check if kernel node requires hidden heap and set it for the entire graph
      if (node->GetType() == hipGraphNodeTypeKernel) {
        static bool initialized = false;
        if (!initialized && reinterpret_cast<hip::GraphKernelNode*>(node)->HasHiddenHeap()) {
          SetHiddenHeap();
          initialized = true;
        }
      }

      if (node->GraphCaptureEnabled()) {
        // Start of a new batch
        PacketBatch newBatch;

        // Size the batch once from the nodes it will hold. A node count is only a
        // floor on the packet count: a node's packets are known only after
        // CaptureAndFormPacket has run, and BuildSyncPlan may splice in barriers
        // later, so the appends can grow past it.
        size_t batchNodeCount = 0;
        for (size_t j = i; j < segment.nodes.size() && segment.nodes[j]->GraphCaptureEnabled();
             ++j) {
          ++batchNodeCount;
        }
        newBatch.dispatchPackets.reserve(batchNodeCount);
        newBatch.dispatchKernelNames.reserve(batchNodeCount);
        newBatch.dispatchMetadataPackets.reserve(batchNodeCount);
        newBatch.nodeRanges.reserve(batchNodeCount);
        newBatch.nodeToRangeIndex.reserve(batchNodeCount);

        // Collect packets from consecutive captured nodes
        const size_t batchEnd = i + batchNodeCount;
        for (size_t j = i; j < batchEnd; ++j) {
          auto& currentNode = segment.nodes[j];
          const size_t rangeIndex = newBatch.nodeRanges.size();
          const size_t startIndex = newBatch.dispatchPackets.size();
          const bool nodeEnabled = currentNode->GetEnabled() != 0;
          if (!nodeEnabled) {
            currentNode->SetEnabled(1);
          }

          status = currentNode->CaptureAndFormPacket(
              GetKernelArgManager(), &newBatch.dispatchPackets, &newBatch.dispatchKernelNames,
              &newBatch.dispatchMetadataPackets, reuseKernargSlots);
          currentNode->SetEnabled(nodeEnabled);

          if (status != hipSuccess) {
            ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
                    "[hipGraph] Packet capture failed for node (type=%d), status=%d",
                    currentNode->GetType(), status);
            return status;
          }

          // CaptureAndFormPacket should only append to the batch. Existing packets must remain
          // intact, and the parallel name and metadata vectors must grow by the same amount.
          const size_t packetEnd = newBatch.dispatchPackets.size();
          assert(packetEnd >= startIndex && "CaptureAndFormPacket removed existing packets");
          assert(newBatch.dispatchKernelNames.size() == packetEnd &&
                 newBatch.dispatchMetadataPackets.size() == packetEnd &&
                 "CaptureAndFormPacket produced misaligned batch vectors");

          const size_t packetCount = packetEnd - startIndex;
          // CaptureAndFormPacket should return an error when capture produces no packets.
          assert(packetCount != 0 && "Successful capture must produce packets");

          // Store node mapping with range info
          newBatch.nodeRanges.push_back({startIndex, packetCount, nodeEnabled});
          newBatch.nodeToRangeIndex[currentNode] = rangeIndex;
          if (!nodeEnabled) {
            ++newBatch.disabledNodeCount;
          }

          // Mark this node as successfully captured
          currentSegBatch.node_capture_status[j] = true;
        }

        currentSegBatch.packet_batches.push_back(std::move(newBatch));
        i = batchEnd;
      } else {
        // Non-capturable node
        currentSegBatch.has_uncaptured_nodes = true;
        currentSegBatch.node_capture_status[i] = false;
        ++i;
      }
    }

    // Trailing empty batch: separate slot for the completion barrier so it
    // cannot fire before the uncaptured last node's commands finish.
    bool last_node_uncaptured = currentSegBatch.has_uncaptured_nodes &&
        !segment.nodes.empty() && !currentSegBatch.node_capture_status.back();
    if (last_node_uncaptured) {
      currentSegBatch.packet_batches.emplace_back();
    }

    // No batch is added to this segment after this point, so the pointers stay valid.
    for (auto& batch : currentSegBatch.packet_batches) {
      for (const auto& entry : batch.nodeToRangeIndex) {
        nodeToPacketBatch_[entry.first] = &batch;
      }
    }
  }

  // Recursively process child graphs to capture their packets
  for (const auto& segment : segments_) {
    if (segment.child_graph_ptr != nullptr) {
      auto childGraphExec = dynamic_cast<GraphExecSegmented*>(segment.child_graph_ptr);
      if (childGraphExec != nullptr) {
        if (childGraphExec->captureDeviceId_ == -1) {
          childGraphExec->captureDeviceId_ = captureDeviceId_;
        }

        // Child graphs share the same kernel arg manager as parent
        // This is critical for packet capture to work correctly
        if (childGraphExec->GetKernelArgManager() == nullptr) {
          auto kernArgMgr = GetKernelArgManager();
          if (kernArgMgr != nullptr) {
            kernArgMgr->retain();  // Increment ref count for child's reference
            childGraphExec->SetKernelArgManager(kernArgMgr);
          }
        }

        status = childGraphExec->CaptureAndFormPacketsForGraph(reuseKernargSlots);
        if (status != hipSuccess) {
          ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
                  "[hipGraph] Child graph packet capture failed for child graph in segment, "
                  "status=%d",
                  status);
          return status;
        }
      }
    }
  }

  // Build sync plan now that all segment batches are populated --
  // prepends barrier packets and generates the patch list
  BuildSyncPlan();

  // Build flat buffers once now that all dispatchPackets are finalized
  // (capture populated them, BuildSyncPlan may have prepended/appended barriers).
  // Also build a map from dispatchPacket pointer -> the batch holding the packet and its slot
  // in the flat buffers, so ApplyHwEventPatches can patch flatPacketData and flatMetadataData
  // directly at launch time, and each batch knows the patches it owns.
  std::unordered_map<const uint8_t*, std::pair<PacketBatch*, size_t>> pktToFlat;
  for (auto& [seg_id, segBatch] : segmentBatches_) {
    for (auto& batch : segBatch.packet_batches) {
      if (!batch.dispatchPackets.empty()) {
        batch.rebuildFlatBuffer();
        for (size_t i = 0; i < batch.dispatchPackets.size(); ++i) {
          pktToFlat[batch.dispatchPackets[i]] = {&batch, i};
        }
      }
      // Not in flatPacketData: its patch keeps a null flat_packet until it is spliced in.
      if (batch.fallbackDepBarrier != nullptr) {
        pktToFlat[batch.fallbackDepBarrier] = {&batch, PacketBatch::kNoSlot};
      }
    }
  }

  // Resolves the patch's flat_packet and flat_metadata pointers. Returns the batch and slot of
  // the patch's packet, or nullptr when no batch holds it.
  auto resolveFlatSlot =
      [&pktToFlat](amd::Device::HwEventPatch& patch) -> const std::pair<PacketBatch*, size_t>* {
    auto it = pktToFlat.find(patch.packet);
    if (it == pktToFlat.end()) {
      return nullptr;
    }
    auto [batch, slot] = it->second;
    if (slot == PacketBatch::kNoSlot) {
      patch.flat_packet = nullptr;
      patch.flat_metadata = nullptr;
    } else {
      PacketBatch::pointPatchAtSlot(patch, batch->flatPacketData, batch->flatMetadataData, slot);
    }
    return &it->second;
  };
  // Resolve flat_packet and flat_metadata pointers for all HwEventPatches
  for (size_t i = 0; i < sync_plan_.patch_list.size(); ++i) {
    const auto* batch_slot = resolveFlatSlot(sync_plan_.patch_list[i]);
    if (batch_slot != nullptr) {
      batch_slot->first->ownedPatches.push_back({i, batch_slot->second});
    }
  }
  for (auto& wait_patches : sync_plan_.child_leaf_wait_patches) {
    for (auto& patch : wait_patches) {
      resolveFlatSlot(patch);
    }
  }

  for (auto& [seg_id, segBatch] : segmentBatches_) {
    for (auto& batch : segBatch.packet_batches) {
      if (batch.disabledNodeCount > 0) {
        batch.rebuildFilteredLists(sync_plan_.patch_list);
      }
    }
  }

  return status;
}

// ================================================================================================
hipError_t GraphExecSegmented::CaptureAQLPackets() {
  hipError_t status = hipSuccess;

  // Create a map to track kernel argument sizes for each device
  std::unordered_map<int, size_t> kernArgSizeForGraph;
  // Reserve space for all available devices and Initialize to 0
  kernArgSizeForGraph.reserve(g_devices.size());
  for (size_t devId = 0; devId < g_devices.size(); devId++) {
    kernArgSizeForGraph[devId] = 0;
  }
  GetKernelArgSizeForGraph(kernArgSizeForGraph);

  // Allocate kernel argument pools on respective devices with extra space for updates
  for (const auto& deviceKernArgPair : kernArgSizeForGraph) {
    const int deviceId = deviceKernArgPair.first;
    const size_t kernArgSize = deviceKernArgPair.second;

    if (kernArgSize == 0) {
      continue;
    }

    const size_t totalPoolSize = kernArgSize + kKernArgChunkSize;
    if (!kernArgManager_->AllocGraphKernargPool(totalPoolSize, g_devices[deviceId]->devices()[0])) {
      ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
              "[hipGraph] Failed to allocate kernel argument pool of size %zu for device %d",
              totalPoolSize, deviceId);
    return hipErrorMemoryAllocation;
    }
  }

  status = CaptureAndFormPacketsForGraph();
  if (status != hipSuccess) {
    return status;
  }

  kernArgManager_->ReadBackOrFlush();
  return hipSuccess;;
}

// ================================================================================================
hipError_t GraphExecSegmented::UpdateAQLPacket(hip::GraphNode* node) {
  if (node->GetType() == hipGraphNodeTypeGraph) {
    return hipSuccess;
  }
  auto rebuildPackets = [&]() {
    for (auto* packetBatch : updatedPacketBatches_) {
      packetBatch->updatePending = false;
    }
    updatedPacketBatches_.clear();
    return CaptureAndFormPacketsForGraph(reuseKernargSlots_);
  };
  // Todo: Add batching support for multi-device linear graph
  auto batchIt = nodeToPacketBatch_.find(node);
  if (batchIt == nodeToPacketBatch_.end()) {
    // Node not captured into any packet batch. Rebuild if the update moved a leading
    // uncaptured copy across the blit/SDMA threshold.
    auto segIdIt = node_to_segment_id_.find(node);
    if (segIdIt == node_to_segment_id_.end()) {
      return hipSuccess;
    }
    auto segBatchIt = segmentBatches_.find(segIdIt->second);
    if (segBatchIt == segmentBatches_.end()) {
      return hipSuccess;
    }
    const auto& segment = segments_[segIdIt->second];
    if (!segment.nodes.empty() && segment.nodes[0] == node && !node->GraphCaptureEnabled() &&
        IsUncapturedSdmaMemcpy(segBatchIt->second.node_capture_status, segment.nodes, 0) !=
            segment.leads_with_uncaptured_sdma) {
      return rebuildPackets();
    }
    return hipSuccess;
  }
  PacketBatch& packetBatch = *batchIt->second;
  auto it = packetBatch.nodeToRangeIndex.find(node);
  if (it == packetBatch.nodeToRangeIndex.end()) {
    return hipSuccess;
  }
  if (!node->GraphCaptureEnabled()) {
    return rebuildPackets();
  }
  PacketBatch::NodeRange& range = packetBatch.nodeRanges[it->second];

  // A disabled node's CreateCommand returns early without emitting any
  // command, so CaptureAndFormPacket would yield zero packets and the
  // packet-count-change path below would delete the node's dispatch slot
  // entirely -- leaving nothing to run once it is re-enabled. Force the
  // node enabled just for the capture so the updated packet materializes,
  // then restore the disabled state.
  const unsigned int saved_enabled_state = node->GetEnabled();
  if (saved_enabled_state == 0) {
    node->SetEnabled(1);
  }
  hipError_t status = node->CaptureAndFormPacket(kernArgManager_, nullptr, nullptr, nullptr,
                                                 reuseKernargSlots_);
  node->SetEnabled(saved_enabled_state);
  if (status != hipSuccess) {
    return status;
  }
  const std::vector<uint8_t*>& newPackets = node->GetAqlPackets();
  const std::vector<uint8_t*>& newMetadataPackets = node->GetMetadataPackets();
  const std::string* newKernelName = node->GetKernelName();

  // BuildSyncPlan embeds a single dependency only in the first packet of a batch, and only
  // when it is a format-3 ext dispatch. Format 4 keeps its launch descriptor in those dwords,
  // so when an update changes that packet's format, rebuild the plan to wait with a barrier.
  if (range.startIndex == 0 && (newPackets.empty() || !IsExtDispatchFormat3(newPackets[0]))) {
    for (const auto& owned : packetBatch.ownedPatches) {
      const auto& patch = sync_plan_.patch_list[owned.patch];
      if (patch.dep_slot == amd::Device::HwEventPatch::kExtDispatchDepSignal &&
          patch.packet == packetBatch.dispatchPackets[0]) {
        return rebuildPackets();
      }
    }
  }
  // Number of packets per node can change
  const size_t oldPacketCount = range.packetCount;
  const size_t newPacketCount = newPackets.size();

  if (newPacketCount != oldPacketCount) {
    const size_t rangeIdx = it->second;
    const int64_t packetDelta =
        static_cast<int64_t>(newPacketCount) - static_cast<int64_t>(oldPacketCount);

    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_CODE,
            "[hipGraph] Packet count change for node (type=%d): %zu -> %zu packets (delta=%ld)",
            node->GetType(), oldPacketCount, newPacketCount, packetDelta);

    if (packetDelta > 0) {
      // Insert additional packet slots at the end of this node's range
      const size_t insertPos = range.startIndex + oldPacketCount;
      packetBatch.dispatchPackets.insert(packetBatch.dispatchPackets.begin() + insertPos,
                                         static_cast<size_t>(packetDelta), nullptr);
      packetBatch.dispatchKernelNames.insert(packetBatch.dispatchKernelNames.begin() + insertPos,
                                             static_cast<size_t>(packetDelta), nullptr);
      if (packetBatch.dispatchMetadataPackets.size() >= insertPos) {
        packetBatch.dispatchMetadataPackets.insert(
            packetBatch.dispatchMetadataPackets.begin() + insertPos,
            static_cast<size_t>(packetDelta), nullptr);
      }
    } else {
      // Negative packetDelta, remove excess packet slots from the end of this node's range
      const size_t removePos = range.startIndex + newPacketCount;
      const size_t removeCount = oldPacketCount - newPacketCount;

      // Validate bounds before erasing
      if (removePos + removeCount > packetBatch.dispatchPackets.size()) {
        ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
                "[hipGraph] Invalid packet removal bounds: pos=%zu, count=%zu, size=%zu",
                removePos, removeCount, packetBatch.dispatchPackets.size());
        return hipErrorInvalidValue;
      }

      packetBatch.dispatchPackets.erase(
          packetBatch.dispatchPackets.begin() + removePos,
          packetBatch.dispatchPackets.begin() + removePos + removeCount);
      packetBatch.dispatchKernelNames.erase(
          packetBatch.dispatchKernelNames.begin() + removePos,
          packetBatch.dispatchKernelNames.begin() + removePos + removeCount);
      if (packetBatch.dispatchMetadataPackets.size() >= removePos + removeCount) {
        packetBatch.dispatchMetadataPackets.erase(
            packetBatch.dispatchMetadataPackets.begin() + removePos,
            packetBatch.dispatchMetadataPackets.begin() + removePos + removeCount);
      }
    }

    // Update this node's packet count and adjust startIndex for all subsequent nodes
    range.packetCount = newPacketCount;
    for (size_t i = rangeIdx + 1; i < packetBatch.nodeRanges.size(); ++i) {
      packetBatch.nodeRanges[i].startIndex = static_cast<size_t>(
          static_cast<int64_t>(packetBatch.nodeRanges[i].startIndex) + packetDelta);
    }
  }

  // Metadata-prefetch packets are kept parallel to dispatchPackets; the vector is
  // empty when the gfx1250 prefetch path is inactive.
  const bool hasMetadata = !packetBatch.dispatchMetadataPackets.empty();

  // Update dispatch packets (always update regardless of enabled state)
  // The enabled/disabled check happens during dispatch, not here
  for (size_t i = 0; i < range.packetCount && i < newPackets.size(); ++i) {
    size_t packetIndex = range.startIndex + i;
    uint8_t* oldPkt = packetBatch.dispatchPackets[packetIndex];
    uint8_t* newPkt = newPackets[i];
    packetBatch.dispatchPackets[packetIndex] = newPkt;
    packetBatch.dispatchKernelNames[packetIndex] = newKernelName;
    if (hasMetadata) {
      packetBatch.dispatchMetadataPackets[packetIndex] =
          (i < newMetadataPackets.size()) ? newMetadataPackets[i] : nullptr;
    }

    // Update SyncPlan patch list to point to the new packet
    // ApplyHwEventPatches patches the correct packet at launch time.
    if (oldPkt != newPkt) {
      for (const auto& owned : packetBatch.ownedPatches) {
        auto& patch = sync_plan_.patch_list[owned.patch];
        if (patch.packet == oldPkt) {
          patch.packet = newPkt;
        }
      }
    }
  }
  // A batch is queued only when its slots moved during a batched update, so updatePending
  // also means the flat buffers no longer match dispatchPackets until EndAQLPacketUpdates.
  if (newPacketCount == oldPacketCount && !packetBatch.updatePending &&
      (packetBatch.disabledNodeCount == 0 || packetBatch.filteredCacheValid)) {
    // No slot moved in the flat or filtered buffers, so patch_list flat_packet pointers
    // stay valid.
    for (size_t i = 0; i < range.packetCount; ++i) {
      packetBatch.rewriteFlatSlot(range.startIndex + i);
      if (packetBatch.disabledNodeCount > 0) {
        packetBatch.rewriteFilteredSlot(range.startIndex + i);
      }
    }
  } else if (batchAQLPacketUpdates_) {
    if (!packetBatch.updatePending) {
      packetBatch.updatePending = true;
      updatedPacketBatches_.push_back(&packetBatch);
    }
  } else {
    RebuildAQLPacketBatch(packetBatch);
  }
  return hipSuccess;
}

void GraphExecSegmented::BeginAQLPacketUpdates(bool allowKernargReuse) {
  for (auto* packetBatch : updatedPacketBatches_) {
    packetBatch->updatePending = false;
  }
  updatedPacketBatches_.clear();
  reuseKernargSlots_ = allowKernargReuse && referenceCount() == 1;
  batchAQLPacketUpdates_ = true;
  for (auto node : Graph::GetNodes()) {
    if (node->GetType() == hipGraphNodeTypeGraph) {
      static_cast<ChildGraphNode*>(node)->SetParentKernargReuse(reuseKernargSlots_);
    }
  }
}

void GraphExecSegmented::EndAQLPacketUpdates() {
  batchAQLPacketUpdates_ = false;
  reuseKernargSlots_ = false;
  for (auto* packetBatch : updatedPacketBatches_) {
    RebuildAQLPacketBatch(*packetBatch);
    packetBatch->updatePending = false;
  }
  updatedPacketBatches_.clear();
}

void GraphExecSegmented::RebuildAQLPacketBatch(PacketBatch& packetBatch) {
  packetBatch.rebuildFlatBuffer();
  packetBatch.restorePatchListPointers(sync_plan_.patch_list);
  if (packetBatch.disabledNodeCount > 0) {
    packetBatch.rebuildFilteredLists(sync_plan_.patch_list);
  }
}

// ================================================================================================
// Write one 64-byte AQL packet into a flat buffer slot: copies the body, saves the original
// full_header and invalidates the header.
void GraphExecSegmented::PacketBatch::writePacketToFlatSlot(const uint8_t* pkt_raw,
                                                           const uint8_t* metadata_raw,
                                                           uint8_t* dst, uint32_t* fullHeader,
                                                           uint8_t* metadataDst) {
  static constexpr size_t kSigOff = 56;
  memcpy(dst, pkt_raw, kAqlPktSize);
  memcpy(fullHeader, pkt_raw, sizeof(*fullHeader));
  // Set header to HSA_PACKET_TYPE_INVALID (type=1) so the GPU CP skips this
  // packet until the valid header is committed with release semantics during
  // dispatch. Using type=0 (VENDOR_SPECIFIC) would be a processable packet type
  // that the CP could attempt to execute with incomplete body data.
  static constexpr uint16_t kInvalidAqlHeader = 1;
       //HSA_PACKET_TYPE_INVALID << HSA_PACKET_HEADER_TYPE;
  memcpy(dst, &kInvalidAqlHeader, sizeof(kInvalidAqlHeader));
  // Zero completion signal; ApplyHwEventPatches re-patches it directly via flat_packet pointers.
  memset(dst + kSigOff, 0, sizeof(uint64_t));

  // Write the matching metadata-prefetch packet so the metadata buffer stays index-
  // aligned with the packet buffer. A nullptr |metadata_raw| yields an invalid slot.
  if (metadata_raw != nullptr) {
    memcpy(metadataDst, metadata_raw, kMetadataPktSize);
  } else {
    memset(metadataDst, 0, kMetadataPktSize);
    invalidateMetadataSlot(metadataDst);
  }
}

// ================================================================================================
// Append one 64-byte AQL packet to a flat buffer.
void GraphExecSegmented::PacketBatch::appendPacketToFlatBuffer(const uint8_t* pkt_raw,
                                                      const uint8_t* metadata_raw,
                                                      amd::AlignedVector64<uint8_t>& flatData,
                                                      std::vector<uint32_t>& fullHeaders,
                                                      std::vector<uint8_t>& flatMetadata) {
  const size_t baseOff = flatData.size();
  flatData.resize(baseOff + kAqlPktSize);
  fullHeaders.push_back(0);
  const size_t metaOff = flatMetadata.size();
  flatMetadata.resize(metaOff + kMetadataPktSize);
  writePacketToFlatSlot(pkt_raw, metadata_raw, flatData.data() + baseOff, &fullHeaders.back(),
                        flatMetadata.data() + metaOff);
}

// ================================================================================================
// Rewrite slot |idx| of the flat buffers from dispatchPackets[idx] without moving any other slot.
void GraphExecSegmented::PacketBatch::rewriteFlatSlot(size_t idx) {
  const uint8_t* metadata_raw =
      (idx < dispatchMetadataPackets.size()) ? dispatchMetadataPackets[idx] : nullptr;
  writePacketToFlatSlot(dispatchPackets[idx], metadata_raw,
                        flatPacketData.data() + idx * kAqlPktSize, &validPacketFullHeaders[idx],
                        flatMetadataData.data() + idx * kMetadataPktSize);
  flatHasLaunchDescriptors |= HasLaunchDescriptor(validPacketFullHeaders[idx]);
  if (idx == 0) {
    clearFirstBarrierBit(validPacketFullHeaders);
  }
}

// ================================================================================================
// Rewrite the filtered-buffer slot of dispatchPackets[idx] without moving any other slot.
void GraphExecSegmented::PacketBatch::rewriteFilteredSlot(size_t idx) {
  const size_t filteredIdx = filteredIndex[idx];
  if (filteredIdx == kNotFiltered) {
    return;
  }
  const uint8_t* metadata_raw =
      (idx < dispatchMetadataPackets.size()) ? dispatchMetadataPackets[idx] : nullptr;
  writePacketToFlatSlot(dispatchPackets[idx], metadata_raw,
                        filteredFlatPacketData.data() + filteredIdx * kAqlPktSize,
                        &filteredValidPacketFullHeaders[filteredIdx],
                        filteredFlatMetadataData.data() + filteredIdx * kMetadataPktSize);
  filteredHasLaunchDescriptors |= HasLaunchDescriptor(filteredValidPacketFullHeaders[filteredIdx]);
  enabledPackets[filteredIdx] = dispatchPackets[idx];
  enabledKernelNames[filteredIdx] = dispatchKernelNames[idx];
  // An enabled first packet stays at filtered slot 0: the dependency barrier is only spliced
  // in front when it is disabled.
  if (idx == 0) {
    clearFirstBarrierBit(filteredValidPacketFullHeaders);
  }
}

// ================================================================================================
// Publish an empty metadata slot as HSA_PACKET_TYPE_INVALID. The four metadata packet headers
// live at offsets {0, 64, 128, 192} within the 256-byte AqlMetadataPrefetchPacket layout, and
// the low byte of each is the packet type.
void GraphExecSegmented::PacketBatch::invalidateMetadataSlot(uint8_t* slot) {
  static constexpr size_t kHdrOff[4] = {0, 64, 128, 192};
  static constexpr uint32_t kInvalidMetadataHeader = 1;  // HSA_PACKET_TYPE_INVALID
  for (size_t h = 0; h < 4; ++h) {
    std::memcpy(slot + kHdrOff[h], &kInvalidMetadataHeader, sizeof(kInvalidMetadataHeader));
  }
}

// ================================================================================================
// Rebuild the flat packet buffer from the current dispatchPackets contents.
void GraphExecSegmented::PacketBatch::rebuildFlatBuffer() {
  const size_t n = dispatchPackets.size();
  flatPacketData.clear();
  validPacketFullHeaders.clear();
  flatMetadataData.clear();
  filteredCacheValid = false;
  flatPacketData.reserve(n * kAqlPktSize);
  validPacketFullHeaders.reserve(n);
  flatMetadataData.reserve(n * kMetadataPktSize);
  for (size_t i = 0; i < n; ++i) {
    const uint8_t* metadata_raw =
        (i < dispatchMetadataPackets.size()) ? dispatchMetadataPackets[i] : nullptr;
    appendPacketToFlatBuffer(dispatchPackets[i], metadata_raw, flatPacketData,
                             validPacketFullHeaders, flatMetadataData);
  }
  flatHasLaunchDescriptors = HasLaunchDescriptors(validPacketFullHeaders);
  clearFirstBarrierBit(validPacketFullHeaders);
}

// ================================================================================================
void GraphExecSegmented::PacketBatch::clearFirstBarrierBit(
    std::vector<uint32_t>& fullHeaders) const {
  static constexpr uint32_t kAqlBarrierBit = 1u << 8;  // HSA_PACKET_HEADER_BARRIER
  if (firstPacketUnordered && !fullHeaders.empty()) {
    fullHeaders[0] &= ~kAqlBarrierBit;
  }
}

// ================================================================================================
hipError_t GraphExecSegmented::UpdatePacketBatchesForNodeEnableDisable(hip::GraphNode* node,
                                                              bool isEnabled) {
  if (!node->GraphCaptureEnabled()) {
    // Only handle single stream case with captured nodes
    return hipSuccess;
  }

  auto batchIt = nodeToPacketBatch_.find(node);
  if (batchIt == nodeToPacketBatch_.end()) {
    return hipSuccess;  // Node not captured into any packet batch
  }
  PacketBatch& packetBatch = *batchIt->second;
  packetBatch.setEnabled(node, isEnabled);
  if (packetBatch.disabledNodeCount > 0) {
    // Eagerly rebuild filtered lists and re-resolve patch_list flat_packet
    // pointers so the launch path doesn't need to scan all segment batches.
    packetBatch.rebuildFilteredLists(sync_plan_.patch_list);
  } else {
    // All nodes re-enabled: restore flat_packet pointers back to
    // flatPacketData so ApplyHwEventPatches patches the correct buffer.
    packetBatch.restorePatchListPointers(sync_plan_.patch_list);
  }
  return hipSuccess;
}

void GraphExecBase::OnLaunchComplete(cl_event event, cl_int command_exec_status, void* user_data) {
  auto* cleanup = reinterpret_cast<GraphLaunchCleanup*>(user_data);
  GraphExecBase* execBase = cleanup->exec;
  // DEBUG_CLR_GRAPH_FAST_LAUNCH: the launch's end marker holds the command its side queues' fork
  // waits waited on. The launch completed, so those waits are done: drop it now rather than when
  // the end marker is destroyed, which the next launch's end marker holding this one would defer,
  // launch after launch
  if (event != nullptr) {
    auto* accumulate = dynamic_cast<amd::AccumulateCommand*>(&as_amd(event)->command());
    if (accumulate != nullptr) {
      accumulate->releaseHeldCommands();
    }
  }
  // The retained root exec owns every child and signal manager until all sets
  // have been returned.
  for (auto& signal_set : cleanup->signal_sets) {
    signal_set.manager->ReleaseSet(signal_set.device, signal_set.signals);
  }
  delete cleanup;
  // This may be the last reference: hipGraphExecDestroy may have been called while the launch was
  // in flight. terminate() then hands the exec to a deferred-destroy worker.
  tls_in_launch_complete = true;
  execBase->release();
  tls_in_launch_complete = false;
}

// ================================================================================================
amd::Command* GraphExecSegmented::EnqueueSegmentedGraph(hip::Stream* launch_stream,
                                               const std::vector<hip::Stream*>& streams,
                                               hipError_t* out_status,
                                               std::vector<GraphLaunchSignalSet>* signal_sets,
                                               const std::vector<void*>* parent_hw_events,
                                               int parent_entry_hw_event_index,
                                               bool sync_launch_stream_deps,
                                               amd::AccumulateCommand* dispatch_accumulate,
                                               std::vector<void*>* out_hw_events) {
  hipError_t status = hipSuccess;
  if (out_status != nullptr) {
    *out_status = hipSuccess;
  }

  auto* device = g_devices[launch_stream->DeviceId()]->devices()[0];

  // Root and recursive child graph launches recycle signals through their
  // per-graph pools.
  const bool recycle = (signal_sets != nullptr);

  std::vector<void*> segment_hw_events;
  if (sync_plan_.num_hw_events > 0) {
    const bool ok = recycle
        ? signalManager_->AcquireSet(device, sync_plan_.num_hw_events, segment_hw_events)
        : device->CreateHwEvents(sync_plan_.num_hw_events, /*batched=*/false,
                                 segment_hw_events);
    if (!ok) {
      if (out_status != nullptr) {
        *out_status = hipErrorOutOfMemory;
      }
      return nullptr;
    }
  }

  // Stream ids index this pool: both assignment modes take them modulo the pool size
  auto resolveSegmentStream = [&](const Segment& seg) -> hip::Stream* {
    return streams[seg.stream_id];
  };

  // The graph passed to hipGraphLaunch owns the one AccumulateCommand. It is the
  // dispatch anchor (kernel records are added in dispatchAqlPacketBatchFlat) and,
  // once enqueued, the launch completion. A nested child reuses that command and
  // does not enqueue another: its off-stream leaves are joined by the parent
  // segment's trailing batch.
  const bool enqueue_accumulate = (dispatch_accumulate == nullptr);
  amd::AccumulateCommand* graph_accumulate = dispatch_accumulate;
  if (enqueue_accumulate) {
    graph_accumulate = new amd::AccumulateCommand(*launch_stream, {}, nullptr);
    // A launch whose segments all run on the launch stream (one segment, or collapsed
    // to a single stream) has no side queue waiting on its end marker
    // (DEBUG_CLR_GRAPH_FAST_LAUNCH)
    graph_accumulate->setMultiStream(
        std::any_of(segments_.begin(), segments_.end(), [&](const Segment& seg) {
          return resolveSegmentStream(seg) != launch_stream;
        }));
  }

  // Child entry waits are part of the normal patch list and name the immediate parent's
  // entry signal, which stays in the parent's set
  void* external_hw_event = nullptr;
  if (needs_entry_wait_) {
    external_hw_event = (*parent_hw_events)[parent_entry_hw_event_index];
  }

  // Apply pre-computed patches -- writes HW events directly into flatPacketData
  // via the flat_packet pointers resolved at instantiate time, so no rebuild needed.
  if (!sync_plan_.patch_list.empty()) {
    device->ApplyHwEventPatches(sync_plan_.patch_list, segment_hw_events,
                                graph_accumulate->profilingInfo().timed_, external_hw_event);
  }

  // Register HW events with graph_accumulate so profiling can read them.
  for (auto& hw_event : segment_hw_events) {
    if (hw_event != nullptr) {
      graph_accumulate->addHwEvent(hw_event, device);
    }
  }

  // The pool owns the signals: hand the set back to the caller, which forwards
  // it to the completion callback (OnLaunchComplete) that re-arms and returns
  // it to the pool. Tell the AccumulateCommand destructor not to destroy them.
  if (recycle && !segment_hw_events.empty()) {
    graph_accumulate->setOwnsHwEvents(false);
    signal_sets->push_back({signalManager_, device, segment_hw_events});
  }

  // Process segments level by level
  for (int level = 0; level <= max_dependency_level_; ++level) {
    auto level_it = segments_per_level_.find(level);
    if (level_it == segments_per_level_.end()) {
      continue;
    }

    const auto& segments_at_level = level_it->second;

    if (level == 0 && sync_launch_stream_deps) {
      // Synchronize internal streams with launch stream's last command if available
      amd::Command* launch_last_cmd = launch_stream->getLastQueuedCommand(true);
      if (launch_last_cmd != nullptr) {
        amd::Command::EventWaitList launch_wait_list;
        launch_wait_list.push_back(launch_last_cmd);

        // For each segment at level 0, if it's on a different stream, add a wait marker
        for (int segment_id : segments_at_level) {
          hip::Stream* seg_stream = resolveSegmentStream(segments_[segment_id]);
          if (seg_stream != launch_stream) {
            // DEBUG_CLR_GRAPH_FAST_LAUNCH: the marker is a batch head, so its completion signal
            // is an interrupt signal, ahead of the segment's first kernel. The wait goes on the
            // side queue without a command instead; graph_accumulate, which completes after
            // every segment, holds the waited command
            if (DEBUG_CLR_GRAPH_FAST_LAUNCH &&
                seg_stream->vdev()->dispatchGraphForkWait(launch_last_cmd, graph_accumulate)) {
              continue;
            }
            auto marker = new amd::Marker(*seg_stream, true, launch_wait_list);
            if (marker != nullptr) {
              // Like hipStreamWaitEvent, the fork only orders the side stream after the
              // launch stream; each kernel dispatch performs its own acquire.
              marker->setCommandEntryScope(amd::Device::kCacheStateIgnore);
              marker->enqueue();
              marker->release();
            }
          }
        }
        launch_last_cmd->release();
      }
    }

    // Dispatch each segment -- barriers are in the batch, signals are patched
    for (int segment_id : segments_at_level) {
      const auto& segment = segments_[segment_id];
      hip::Stream* current_stream = resolveSegmentStream(segment);

      status = EnqueueSegment(segment, current_stream, streams, signal_sets, graph_accumulate,
                              &segment_hw_events);

      if (status != hipSuccess) {
        if (enqueue_accumulate) {
          graph_accumulate->release();
        }
        if (out_status != nullptr) {
          *out_status = status;
        }
        return nullptr;
      }
    }
  }

  // Sync parallel-stream leaves back to launch_stream via graph_accumulate's
  // dep_signal[]. Same-stream leaves rely on in-order queue semantics instead.
  // A nested child skips this: the parent segment's trailing batch waits on those
  // leaves, and only the hipGraphLaunch accumulate is enqueued.
  if (enqueue_accumulate && IsLeafNodeSyncRequired()) {
    for (int seg_id : sync_plan_.leaf_segment_ids) {
      if (seg_id < 0 || seg_id >= static_cast<int>(segments_.size())) continue;
      hip::Stream* seg_stream = resolveSegmentStream(segments_[seg_id]);
      if (seg_stream == launch_stream) continue;
      int hw_slot = sync_plan_.seg_to_hw_event[seg_id];
      if (hw_slot < 0 || hw_slot >= static_cast<int>(segment_hw_events.size())) continue;
      graph_accumulate->addDepHwEvent(segment_hw_events[hw_slot]);
    }
  }

  if (enqueue_accumulate) {
    graph_accumulate->enqueue();
  }
  if (out_hw_events != nullptr) {
    *out_hw_events = std::move(segment_hw_events);
  }

  if (out_status != nullptr) {
    *out_status = status;
  }
  return enqueue_accumulate ? graph_accumulate : nullptr;
}

// ================================================================================================
// Graph segment to queue dispatch matching
hipError_t GraphExecSegmented::EnqueueSegment(const Segment& segment, hip::Stream* stream,
                                              const std::vector<hip::Stream*>& streams,
                                              std::vector<GraphLaunchSignalSet>* signal_sets,
                                              amd::AccumulateCommand* accumulate,
                                              const std::vector<void*>* parent_segment_hw_events) {
  hipError_t status = hipSuccess;

  // Find the SegmentBatch for this segment using O(1) map lookup
  SegmentBatch* segBatch = nullptr;
  auto segBatchIt = segmentBatches_.find(segment.id);
  if (segBatchIt != segmentBatches_.end()) {
    segBatch = &segBatchIt->second;
  }

  size_t batchIndex = 0;

  // Lambda to dispatch the current batch at batchIndex.
  // attach_signal=true asks the dispatcher to give the last packet a real
  // completion signal (via Barriers().ActiveSignal) so a downstream
  // uncaptured node — typically an SDMA memcpy on a different engine — can
  // wait on it directly through HwQueueTracker::WaitingSignal.
  auto dispatchCurrentBatch = [&](bool attach_signal = false) -> hipError_t {
    if (!segBatch || batchIndex >= segBatch->packet_batches.size()) {
      return hipSuccess;
    }
    auto& packetBatch = segBatch->packet_batches[batchIndex];
    if (packetBatch.dispatchPackets.empty()) {
      ++batchIndex;
      return hipSuccess;
    }

    amd::AlignedVector64<uint8_t>* flatData;
    const std::vector<uint32_t>* flatHdrs;
    const std::vector<uint8_t>* metaData = nullptr;
    bool hasLaunchDescriptors = false;

    if (packetBatch.disabledNodeCount == 0) {
      flatData = &packetBatch.flatPacketData;
      flatHdrs = &packetBatch.validPacketFullHeaders;
      hasLaunchDescriptors = packetBatch.flatHasLaunchDescriptors;
      if (!packetBatch.flatMetadataData.empty()) {
        metaData = &packetBatch.flatMetadataData;
      }
    } else {
      // Guard against stale filtered buffers: rebuildFlatBuffer (called from
      // UpdateAQLPacket) invalidates the cache. This is a no-op when valid.
      packetBatch.rebuildFilteredLists(sync_plan_.patch_list);
      flatData = &packetBatch.filteredFlatPacketData;
      flatHdrs = &packetBatch.filteredValidPacketFullHeaders;
      hasLaunchDescriptors = packetBatch.filteredHasLaunchDescriptors;
      if (!packetBatch.filteredFlatMetadataData.empty()) {
        metaData = &packetBatch.filteredFlatMetadataData;
      }
    }

    if (!flatData->empty()) {
      bool batchStatus = stream->vdev()->dispatchAqlPacketBatchFlat(
          *flatData, *flatHdrs, accumulate, attach_signal, true, false, metaData,
          hasLaunchDescriptors);
      if (!batchStatus) {
        return hipErrorUnknown;
      }
    }

    ++batchIndex;
    return hipSuccess;
  };

  // Handle child graph segments - recursively enqueue the entire child graph
  if (segment.child_graph_ptr != nullptr) {
    // Leading batch: parent predecessor waits, and the child entry signal when
    // this child has off-stream roots. It is submitted before any child packet.
    status = dispatchCurrentBatch();
    if (status != hipSuccess) return status;

    auto* childGraphExec = static_cast<GraphExecSegmented*>(segment.child_graph_ptr);
    // Child graphs share the same kernel arg manager as parent (for packet capture)
    if (childGraphExec->GetKernelArgManager() == nullptr) {
      auto kernArgMgr = GetKernelArgManager();
      if (kernArgMgr != nullptr) {
        kernArgMgr->retain();
        childGraphExec->SetKernelArgManager(kernArgMgr);
      }
    }

    // Submit the child's packets on the root accumulate. The child's own signal
    // set is appended to signal_sets and recycled when the whole launch finishes.
    hipError_t child_status = hipSuccess;
    const int child_entry_hw_event_index =
        sync_plan_.seg_to_child_entry_hw_event[segment.id];
    std::vector<void*> child_hw_events;
    childGraphExec->EnqueueSegmentedGraph(
        stream, streams, &child_status, signal_sets, parent_segment_hw_events,
        child_entry_hw_event_index, false, accumulate, &child_hw_events);

    if (child_status != hipSuccess) {
      ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
              "[hipGraph] EnqueueSegment: Failed to enqueue child graph, status=%d",
              child_status);
      return child_status;
    }

    // Trailing batch: wait on the child's off-stream leaves, then complete this
    // segment's signal. The dep slots index child_hw_events.
    const auto& leaf_wait_patches = sync_plan_.child_leaf_wait_patches[segment.id];
    if (!leaf_wait_patches.empty()) {
      auto* device = g_devices[stream->DeviceId()]->devices()[0];
      device->ApplyHwEventPatches(leaf_wait_patches, child_hw_events,
                                  accumulate->profilingInfo().timed_, nullptr);
    }

    while (segBatch && batchIndex < segBatch->packet_batches.size()) {
      status = dispatchCurrentBatch();
      if (status != hipSuccess) return status;
    }

    return hipSuccess;
  }

  // Dispatch the leading batch (cross-dep barrier from BuildSyncPlan) before
  // the uncaptured first node so the AQL barrier precedes its GPU commands.
  if (segBatch && !segBatch->node_capture_status.empty() &&
      !segBatch->node_capture_status[0] &&
      batchIndex < segBatch->packet_batches.size()) {
    // Signal the barrier for the SDMA copy to wait on, with a system-scope release.
    assert(!segment.leads_with_uncaptured_sdma ||
           !segBatch->packet_batches[batchIndex].dispatchPackets.empty());
    if (segment.leads_with_uncaptured_sdma) {
      stream->vdev()->addSystemScope();
    }
    status = dispatchCurrentBatch(segment.leads_with_uncaptured_sdma);
    if (status != hipSuccess) return status;
  }

  // Process all nodes in this segment
  for (size_t i = 0; i < segment.nodes.size(); ++i) {
    auto& node = segment.nodes[i];

    if (segBatch && i < segBatch->node_capture_status.size() &&
        segBatch->node_capture_status[i]) {
      // Node was successfully captured - dispatch its batch
      if (segBatch && batchIndex < segBatch->packet_batches.size()) {
        auto& packetBatch = segBatch->packet_batches[batchIndex];
        if (DEBUG_HIP_GRAPH_DOT_PRINT) {
          for (size_t j = i; j < i + packetBatch.nodeRanges.size(); j++) {
            segment.nodes[j]->stream_id_ = stream->GetStreamId();
            segment.nodes[j]->hw_queue_id_ = stream->getQueueID();
          }
        }
        // Skip all consecutive captured nodes that belong to this batch
        i += packetBatch.nodeRanges.size() - 1;
        // Only an uncaptured SDMA memcpy needs the handoff signal.
        const bool sdma_follows =
            IsUncapturedSdmaMemcpy(segBatch->node_capture_status, segment.nodes, i + 1);
        if (sdma_follows && !packetBatch.dispatchPackets.empty()) {
          stream->vdev()->addSystemScope();
        }
        status = dispatchCurrentBatch(sdma_follows);
        if (status != hipSuccess) return status;
      }
    } else {
      // Node doesn't support capture - execute individually. Upstream flat batches
      // hand off via attach_signal (SDMA memcpy) or BuildSyncPlan dep barriers;
      // no pre/post Markers needed around the uncaptured node.
      if (DEBUG_HIP_GRAPH_DOT_PRINT) {
        node->stream_id_ = stream->GetStreamId();
        node->hw_queue_id_ = stream->getQueueID();
      }
      node->SetStream(stream);
      status = node->CreateCommand(node->GetQueue());
      if (status != hipSuccess) return status;
      status = node->EnqueueCommands(stream);
      if (status != hipSuccess) return status;
    }
  }

  // Dispatch any remaining batches (e.g. trailing completion barrier for segments
  // with uncaptured nodes where the last node was non-captured)
  if (segBatch) {
    while (batchIndex < segBatch->packet_batches.size()) {
      status = dispatchCurrentBatch();
      if (status != hipSuccess) return status;
    }
  }

  return status;
}

// ================================================================================================
void GraphExecBase::UpdateStreams(hip::Stream* launch_stream) {
  int devId = (launch_stream != nullptr) ? launch_stream->vdev()->device().index()
                                         : captureDeviceId_;
  streams_.clear();
  if (launch_stream != nullptr) {
    streams_.push_back(launch_stream);
  }
  if (parallel_streams_.find(devId) == parallel_streams_.end()) {
    if (launch_stream == nullptr) {
      LogPrintfError("UpdateStreams failed for capture device id:%d", devId);
    }
    return;
  }
  auto& parallel_streams = parallel_streams_[devId];

  // Collect queue IDs already in use, starting with the launch stream if present.
  std::unordered_set<uint64_t> used_qids;
  hip::Stream* skipped_stream = nullptr;
  if (launch_stream != nullptr) {
    used_qids.insert(launch_stream->getQueueID());
    // The launch stream fills slot 0 here, so a stream added for cross-device use
    // stays idle.
    skipped_stream = (devId == captureDeviceId_) ? cross_device_stream_ : nullptr;
  }

  for (auto* stream : parallel_streams) {
    if (stream == skipped_stream) {
      continue;
    }
    uint64_t qid = stream->getQueueID();
    if (used_qids.count(qid) > 0) {
      // Collision: this stream shares a HW queue with the launch stream or another
      // internal stream. Re-acquire a different queue, avoiding all used ones.
      if (stream->vdev()->ReacquireQueueExcluding(used_qids)) {
        qid = stream->getQueueID();
        ClPrint(amd::LOG_INFO, amd::LOG_CODE,
                "[hipGraph] Resolved queue collision: stream reassigned to queueID %lu", qid);
      } else {
        ClPrint(amd::LOG_WARNING, amd::LOG_CODE,
                "[hipGraph] Could not resolve queue collision for stream (best-effort)");
      }
    }
    used_qids.insert(qid);
    streams_.push_back(stream);
  }
}
// ================================================================================================
hipError_t ChildGraphNode::EnqueueCommands(hip::Stream* stream) {
  // Only nodes of an executable graph run, and those always hold a child exec.
  GraphExecSegmented* exec = childExec_;
  if (exec == nullptr) {
    return hipErrorInvalidValue;
  }
  // Note: For segmented graphs, EnqueueSegment now calls EnqueueSegmentedGraph recursively
  // This method is kept as a fallback for non-segmented execution or legacy paths
  if (graphCaptureStatus_ || exec->HasSegments()) {
    // Use hierarchical segment-based enqueue via EnqueueSegmentedGraph
    // Use this child graph's own parallel_streams_, so pass empty vector
    hipError_t status = hipSuccess;
    amd::Command* last_cmd = exec->EnqueueSegmentedGraph(stream, {}, &status);

    if (last_cmd != nullptr) {
      // This is a fallback path - we don't need to track the command
      last_cmd->release();
    }

    if (status != hipSuccess) {
      ClPrint(amd::LOG_ERROR, amd::LOG_CODE,
              "[hipGraph] ChildGraphNode::EnqueueCommands failed with status=%d", status);
    }
    return status;
  }
  // Classic path: no segments, no AQL capture — walk the child's topological order directly.
  // Populate it on first launch if not yet done.
  if (exec->GetTopoOrder().empty() && !exec->TopologicalOrder()) {
    return hipErrorInvalidValue;
  }
  for (auto* node : exec->GetTopoOrder()) {
    node->SetStream(stream);
    hipError_t status = node->CreateCommand(node->GetQueue());
    if (status != hipSuccess) {
      return status;
    }
    status = node->EnqueueCommands(stream);
    if (status != hipSuccess) {
      return status;
    }
  }
  return hipSuccess;
}

// ================================================================================================
hipError_t ChildGraphNode::SetParamsInternal(const Graph* childGraph, bool allowKernargReuse) {
  // A node of a graph that is still being built has no child exec, hence no packets to
  // update: only the node params are copied, and instantiate captures them later.
  GraphExecSegmented* exec = childExec_;
  const std::vector<Node>& newNodes = childGraph->GetNodes();
  const std::vector<Node>& oldNodes = childGraph_->GetNodes();
  if (exec != nullptr) {
    exec->BeginAQLPacketUpdates(allowKernargReuse);
  }
  MAKE_SCOPE_GUARD(endAQLPacketUpdates, [&]() {
    if (exec != nullptr) {
      exec->EndAQLPacketUpdates();
    }
  });
  for (std::vector<Node>::size_type i = 0; i != newNodes.size(); i++) {
    if (!oldNodes[i]->NeedsRecapture() && oldNodes[i]->HasSameParams(newNodes[i])) {
      continue;
    }
    hipError_t status = oldNodes[i]->SetParams(newNodes[i]);
    if (status != hipSuccess) {
      return status;
    }
    if (exec == nullptr) {
      continue;
    }
    status = exec->UpdateAQLPacket(oldNodes[i]);
    oldNodes[i]->SetNeedsRecapture(status != hipSuccess);
    if (status != hipSuccess) {
      return status;
    }
  }
  return hipSuccess;
}

// ================================================================================================
GraphExecBase::ResolvedExecNode GraphExecBase::ResolveClonedNode(Node node) {
  if (node == nullptr) {
    return {};
  }
  // Depth 0: the node belongs directly to the graph this exec was instantiated from.
  auto it = clonedNodes_.find(node);
  if (it != clonedNodes_.end()) {
    return {it->second, this};
  }
  // Depth >= 1: the node may live inside a child graph. Its parent graph is then the
  // caller-visible ChildGraphNode; resolve that one level up, then translate within it.
  auto* parentGraph = node->GetParentGraph();
  auto* parentChildNode = (parentGraph != nullptr) ? parentGraph->GetOwningNode() : nullptr;
  if (parentChildNode == nullptr) {
    return {};  // not a member of any child graph -> not part of this exec
  }
  ResolvedExecNode resolvedParent = ResolveClonedNode(parentChildNode);
  if (!resolvedParent) {
    return {};
  }
  GraphExecSegmented* childExec =
      static_cast<ChildGraphNode*>(resolvedParent.node)->GetChildExec();
  if (childExec == nullptr) {
    return {};
  }
  Node cloned = childExec->GetClonedNode(node);
  if (cloned == nullptr) {
    return {};
  }
  return {cloned, childExec};
}
// ================================================================================================
hipError_t Graph::RunOneNode(Node node) {
  // Clear the storage of the wait nodes
  memset(&wait_order_[0], 0, sizeof(Node) * wait_order_.size());
  amd::Command::EventWaitList waitList;
  auto releaseWaitOrderCommands = [&]() {
    for (auto dep : wait_order_) {
      if (dep != nullptr) {
        for (auto command : dep->GetCommands()) {
          command->release();
        }
      }
    }
  };
  // Walk through dependencies and find the last launches on each parallel stream
  for (auto depNode : node->GetDependencies()) {
    // Process only the nodes that have been submitted
    if (depNode->launch_id_ != -1) {
      // Child graph nodes may internally dispatch work on streams other
      // than their assigned stream_id_, so the same-stream in-order
      // assumption does not hold.  Always treat them as cross-stream deps.
      if (depNode->stream_id_ != node->stream_id_ ||
          depNode->GetType() == hipGraphNodeTypeGraph) {
        // Wait only on the latest launch per stream, since the stream runs in order. Each edge
        // holds a reference on its dependency's commands, so release the one of the dependency
        // dropped here (the queue keeps its own). E.g. C depends on A and B, both on stream 0
        // with B launched later: C waits on B and releases A's reference for the A->C edge.
        Node& kept = wait_order_[depNode->stream_id_];
        if (kept == nullptr) {
          kept = depNode;
        } else {
          Node dropped = depNode;
          if (kept->launch_id_ < depNode->launch_id_) {
            dropped = kept;
            kept = depNode;
          }
          for (auto command : dropped->GetCommands()) {
            command->release();
          }
        }
      } else {
        // Release nodes that were enqueued on the same stream, since they are not included in the
        // wait list. Their references were retained for all outgoing edges.
        for (auto command : depNode->GetCommands()) {
          command->release();
        }
      }
    } else {
      node->SetWait(false);
      // It should be a safe return,
      // since the last edge to this dependency has to submit the command
      return hipSuccess;
    }
  }

  // Create a wait list from the last launches of all dependencies
  for (auto dep : wait_order_) {
    if (dep != nullptr) {
      for (auto command : dep->GetCommands()) {
        waitList.push_back(command);
      }
    }
  }
  if (node->GetType() == hipGraphNodeTypeGraph) {
    // Process child graph separately, since there is no connection
    auto child = reinterpret_cast<hip::ChildGraphNode*>(node)->GetChildGraph();
    if (!reinterpret_cast<hip::ChildGraphNode*>(node)->GetGraphCaptureStatus()) {
      auto status = child->RunNodes(node->stream_id_, &streams_, &waitList);
      if (status != hipSuccess) {
        releaseWaitOrderCommands();
        return status;
      }
      // Store the child graph's completion command so that downstream
      // dependency handling can use node->GetCommands() directly,
      // instead of querying getLastQueuedCommand at dependency time
      // (which could return unrelated later work on the same stream).
      auto completion = streams_[node->stream_id_]->getLastQueuedCommand(true);
      if (completion != nullptr) {
        // Release any previously stored completion command (from prior launches)
        for (auto cmd : node->GetCommands()) {
          cmd->release();
        }
        node->GetCommands().clear();
        node->GetCommands().push_back(completion);
      }
    }
  } else {
    // Assign a stream to the current node
    node->SetStream(streams_);
    if (DEBUG_HIP_GRAPH_DOT_PRINT) {
      node->hw_queue_id_ = node->GetQueue()->getQueueID();
    }
    // Create the execution commands on the assigned stream
    auto status = node->CreateCommand(node->GetQueue());
    if (status != hipSuccess) {
      LogPrintfError("Command creation for node id(%d) failed!", current_id_ + 1);
      releaseWaitOrderCommands();
      return status;
    }
    // If a wait was requested, then process the list
    if (node->GetWait() && !waitList.empty()) {
      node->UpdateEventWaitLists(waitList);
    }
    // Start the execution
    status = node->EnqueueCommands(node->GetQueue());
    if (status != hipSuccess) {
      releaseWaitOrderCommands();
      return status;
    }
  }
  // Release commands of dependency nodes that were included in the wait list after enqueue
  releaseWaitOrderCommands();
  // Assign the launch ID of the submitted node
  // This is also applied to childGraphs to prevent them from being reprocessed
  node->launch_id_ = current_id_++;
  uint32_t i = 0;
  // Execute the nodes in the edges list
  for (auto edge : node->GetEdges()) {
    // Don't wait in the nodes, executed on the same streams and if it has just one dependency
    bool wait =
        ((i < DEBUG_HIP_FORCE_GRAPH_QUEUES) || (edge->GetDependencies().size() > 1)) ? true : false;
    edge->SetWait(wait);
    i++;
    // Retain the current node for all its outgoing edges.
    // Each edge will include this node in its waitlist and release it after their commands are
    // enqueued.
    for (auto command : node->GetCommands()) {
      command->retain();
    }
  }
  if (node->GetEdges().size() == 0) {
    // Add a leaf node into the list for a wait.
    // Always use the last node, since it's the latest for the particular queue.
    // RunNodes() releases only the last leaf per stream, so release the extra reference of
    // the leaf replaced here. leafs_ holds only leaves of this launch: RunNodes() clears it
    // before running the nodes and empties each slot once it releases that leaf.
    if (leafs_[node->stream_id_] != nullptr) {
      for (auto command : leafs_[node->stream_id_]->GetCommands()) {
        command->release();
      }
    }
    leafs_[node->stream_id_] = node;
    // An extra retain is needed for the leaves in order to be able to later enqueue a marker
    // on the app stream that has these commands in the waitlist.
    // Child graph nodes now have completion commands stored via GetCommands(),
    // so they participate in the leaf retain/release cycle like regular nodes.
    for (auto command : node->GetCommands()) {
      command->retain();
    }
  }

  node->SetWait(false);
  return hipSuccess;
}

// ================================================================================================
hipError_t Graph::RunNodes(int32_t base_stream, const std::vector<hip::Stream*>* parallel_streams,
                           const amd::Command::EventWaitList* parent_waitlist) {
  if (parallel_streams != nullptr) {
    streams_ = *parallel_streams;
  }

  // childgraph node has dependencies on parent graph nodes from other streams
  if (parent_waitlist != nullptr) {
    auto start_marker = new amd::Marker(*streams_[base_stream], true, *parent_waitlist);
    start_marker->enqueue();
    start_marker->release();
  }
  amd::Command::EventWaitList wait_list;
  current_id_ = 0;
  memset(&leafs_[0], 0, sizeof(Node) * leafs_.size());

  // Add possible waits in parallel streams for the app's default launch stream
  constexpr bool kRetainCommand = true;
  auto last_command = streams_[base_stream]->getLastQueuedCommand(kRetainCommand);
  if (last_command != nullptr) {
    // Add the last command into the waiting list
    wait_list.push_back(last_command);
    // Check if the graph has multiple root nodes
    for (uint32_t i = 0; i < DEBUG_HIP_FORCE_GRAPH_QUEUES; ++i) {
      if ((static_cast<uint32_t>(base_stream) != i) && (roots_[i] != nullptr)) {
        // Wait for the app's queue
        auto start_marker = new amd::Marker(*streams_[i], true, wait_list);
        start_marker->enqueue();
        start_marker->release();
      }
    }
    // For child graphs launched on a non-zero base_stream, the root nodes
    // are on stream 0 (roots_[0] is never set because scheduling always
    // assigns the first root to stream 0 and skips it in root recording).
    // Sync stream 0 with base_stream so the child's work waits for the
    // parent's dependencies.
    if (base_stream != 0) {
      auto start_marker = new amd::Marker(*streams_[0], true, wait_list);
      start_marker->enqueue();
      start_marker->release();
    }
    last_command->release();
  }

  // Run all commands in the graph
  for (auto node : GetTopoOrder()) {
    node->launch_id_ = -1;
    auto status = RunOneNode(node);
    if (status != hipSuccess) {
      return status;
    }
  }
  wait_list.clear();
  // Check if the graph has multiple leaf nodes
  for (uint32_t i = 0; i < DEBUG_HIP_FORCE_GRAPH_QUEUES; ++i) {
    if (leafs_[i] != nullptr) {
      for (auto command : leafs_[i]->GetCommands()) {
        if (static_cast<uint32_t>(base_stream) != i) {
          wait_list.push_back(command);
        } else {
          command->release();
        }
      }
      // Released here or after the end marker below; empty the slot so it is not released twice.
      leafs_[i] = nullptr;
    }
  }
  // Wait for leafs in the graph's app stream
  if (wait_list.size() > 0) {
    auto end_marker = new amd::Marker(*streams_[base_stream], true, wait_list);
    end_marker->enqueue();
    end_marker->release();
    for (auto command : wait_list) {
      command->release();
    }
  }

  return hipSuccess;
}

// ================================================================================================
hipError_t GraphExecSegmented::Run(hip::Stream* launch_stream) {
  hipError_t status = hipSuccess;

  {
    std::shared_lock<std::shared_mutex> trim_guard(graphExecTrimLock_);
    std::shared_lock<std::shared_mutex> update_guard(execUpdateLock_);
    this->retain();
  }

  // Get the first node
  Node firstNode = nullptr;
  if (!segments_.empty() && !segments_[0].nodes.empty()) {
    firstNode = segments_[0].nodes[0];
  } else if (!topoOrder_.empty()) {
    firstNode = topoOrder_[0];
  }

  if (flags_ & hipGraphInstantiateFlagAutoFreeOnLaunch) {
    if (firstNode != nullptr) {
      auto* parentGraph = firstNode->GetParentGraph();
      auto* pool = parentGraph->Device()->GetGraphMemoryPool();
      for (auto* node : memAllocNodes_) {
        node->ReleaseCachedMapping(pool, launch_stream);
      }
      parentGraph->FreeAllMemory(launch_stream);
      parentGraph->memalloc_nodes_ = 0;
      if (!AMD_DIRECT_DISPATCH) {
        // The MemoryPool::FreeAllMemory queues a memory unmap command that for !AMD_DIRECT_DISPATCH
        // runs asynchonously. Make sure that freeAllMemory is complete before creating new commands
        // to prevent races to the MemObjMap.
        launch_stream->finish();
      }
    }
  }

  // If this is a repeat launch, make sure corresponding MemFreeNode exists for a MemAlloc node
  if (repeatLaunch_ == true) {
    if (firstNode != nullptr && firstNode->GetParentGraph()->GetMemAllocNodeCount() > 0) {
      this->release();
      return hipErrorInvalidValue;
    }
  } else {
    repeatLaunch_ = true;
  }

  ClPrint(amd::LOG_DEBUG, amd::LOG_CODE, "GraphExecSegmented::Run max_streams: %d, on device: %d",
          max_streams_, launch_stream->DeviceId());

  // If the launch stream lost its HW queue due to dynamic queue management,
  // try to re-acquire the same one it used last time.
  // Then run collision detection to ensure graph-internal streams don't share
  // a HW queue with the launch stream.
  const bool cross_device_launch = (captureDeviceId_ != launch_stream->DeviceId());
  launch_stream->vdev()->SetPreferredQueue();
  launch_stream->vdev()->AcquireQueueWithPreference();
  // Slot 0 must be an internal capture-device stream when the launch stream lives on
  // another device. Built on first use; later launches only test the pointer.
  if (cross_device_launch && cross_device_stream_ == nullptr) {
    status = EnsureCrossDeviceStream();
    if (status != hipSuccess) {
      this->release();
      return status;
    }
  }
  UpdateStreams(cross_device_launch ? nullptr : launch_stream);

  // Root and child signal sets borrowed for this launch. The root completion
  // callback re-arms and returns all of them to their respective managers.
  std::vector<GraphLaunchSignalSet> launch_signal_sets;

  // Command whose completion drives OnLaunchComplete. On the segmented path we
  // reuse the graph's own accumulate command instead of enqueuing a dedicated marker
  amd::Command* completion_cmd = nullptr;

  // If the graph has kernels that do device-side allocation, packet capture
  // needs the hidden heap on the graph/capture device, not necessarily the
  // user-visible launch stream device.
  hip::Stream* graph_launch_stream = cross_device_launch ? streams_[0] : launch_stream;
  if (HasHiddenHeap() &&
      hiddenHeapInitializedDevices_.insert(captureDeviceId_).second) {
    graph_launch_stream->vdev()->HiddenHeapInit();
  }

  amd::Command* last_cmd = nullptr;
  if (!cross_device_launch) {
    if (max_streams_dev_.size() == 1) {
      // Single-device: pass collision-handled streams_ to EnqueueSegmentedGraph
      last_cmd = EnqueueSegmentedGraph(launch_stream, streams_, &status, &launch_signal_sets);
    } else {
      // No segments (multi-device graphs fail instantiation), so no stream is used
      last_cmd = EnqueueSegmentedGraph(launch_stream, {}, &status, &launch_signal_sets);
    }
  } else {
    // Cross-device launch: replay segmented AQL on a capture-device stream.
    // A marker on the graph stream preserves prior foreign launch-stream
    // ordering when such work exists. The completion marker below makes graph
    // completion visible on the foreign launch stream.
    hip::Stream* graph_stream = streams_[0];
    constexpr bool kRetainCommand = true;
    amd::Command* launch_last_cmd = launch_stream->getLastQueuedCommand(kRetainCommand);
    if (launch_last_cmd != nullptr) {
      amd::Command::EventWaitList launch_wait_list;
      launch_wait_list.push_back(launch_last_cmd);
      auto* graph_start = new amd::Marker(*graph_stream, true, launch_wait_list);
      graph_start->enqueue();
      graph_start->release();
      launch_last_cmd->release();
    }

    last_cmd = EnqueueSegmentedGraph(graph_stream, streams_, &status, &launch_signal_sets);
    if (status == hipSuccess && last_cmd != nullptr) {
      amd::Command::EventWaitList completion_wait_list;
      completion_wait_list.push_back(last_cmd);

      auto* launch_done = new amd::Marker(*launch_stream, kMarkerDisableFlush, completion_wait_list);
      launch_done->enqueue();
      // The launch stream queue owns this marker now. Keep last_cmd as the
      // capture-device completion command that drives graph resource cleanup.
      launch_done->release();
    }
  }

  // Error path only: EnqueueSegmentedGraph may have queued partial work on
  // multiple graph streams before failing. Drain all of them before the common
  // cleanup path can recycle launch signals or drop this exec reference.
  if (status != hipSuccess) {
    for (auto* stream : streams_) {
      if (stream != nullptr) {
        stream->finish();
      }
    }
  }

  // Drive OnLaunchComplete off this command's completion (its leaf-sync deps
  // already imply all parallel work is done). Our reference is released after
  // the callback is registered below; the queue keeps it alive until done.
  completion_cmd = last_cmd;
  if (DEBUG_HIP_GRAPH_DOT_PRINT == 2 && !graph_dumped_) {
    graph_dumped_ = true;
    std::string filename =
        "graph_" + std::to_string(amd::Os::getProcessId()) + "_dot_print_launch_1";
    hipError_t status = ihipGraphDebugDotPrint(this, filename.c_str(), 0);
    if (status == hipSuccess) {
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_CODE, "[hipGraph] graph dump:%s", filename.c_str());
    }
  }
  // Register the refcount/recycle callback. Prefer the graph's own accumulate
  // command (segmented path); otherwise enqueue a lightweight marker just to
  // carry the callback.
  amd::Command* CallbackCommand = completion_cmd;
  const bool own_callback_cmd = (CallbackCommand == nullptr);
  if (own_callback_cmd) {
    CallbackCommand = new amd::Marker(*graph_launch_stream, kMarkerDisableFlush, {});
    // we may not need to flush any caches.
    CallbackCommand->setCommandEntryScope(amd::Device::kCacheStateIgnore);
  }
  amd::Event& event = CallbackCommand->event();
  constexpr bool kBlocking = false;
  auto* cleanup = new GraphLaunchCleanup();
  cleanup->exec = this;
  cleanup->signal_sets = std::move(launch_signal_sets);
  if (!event.setCallback(CL_COMPLETE, GraphExecBase::OnLaunchComplete, cleanup, kBlocking)) {
    // setCallback essentially never fails, but if it does the launch's GPU work
    // is already queued (the accumulate is enqueued and was told not to destroy
    // its signals). Drain that work, then run the same completion handling the
    // callback would have (recycle the borrowed pooled signals + drop our
    // reference) so they are not leaked and the pool does not shrink.
    graph_launch_stream->finish();
    OnLaunchComplete(nullptr, CL_COMPLETE, cleanup);
    CallbackCommand->release();
    return hipErrorInvalidHandle;
  }
  // The marker must be enqueued to run; the accumulate command is already
  // enqueued by EnqueueSegmentedGraph. Either way, release our reference: the
  // queue keeps the command alive until completion, when the callback fires.
  if (own_callback_cmd) {
    CallbackCommand->enqueue();
  }
  CallbackCommand->release();
  return status;
}

// ================================================================================================
GraphSignalManager::~GraphSignalManager() {
  // No launches can be in flight at this point (GraphExecBase refcount guarantees
  // it outlives all launches), so every set is back in the free pool.
  for (auto& dev_pool : free_sets_) {
    amd::Device* device = dev_pool.first;
    for (auto& set : dev_pool.second) {
      device->ReturnHwEvents(set);
    }
  }
  free_sets_.clear();
}

bool GraphSignalManager::Prepopulate(amd::Device* device, int count, int num_sets) {
  if (count <= 0 || num_sets <= 0) {
    return true;
  }
  std::lock_guard<std::mutex> lock(lock_);
  auto& pool = free_sets_[device];

  // BuildSyncPlan is re-runnable, so Prepopulate may be called more than once.
  // If a prior run sized the sets for a different segment count, those sets are
  // unusable -- return them and rebuild. No launches are in flight at (re)instantiate
  // time, so every set for this device is present in the free pool here.
  if (!pool.empty() && static_cast<int>(pool.back().size()) != count) {
    for (auto& set : pool) {
      device->ReturnHwEvents(set);
    }
    pool.clear();
  }

  // Top up to num_sets only; do not unconditionally append on every call, which
  // would grow the pool without bound across re-instantiations.
  for (int i = static_cast<int>(pool.size()); i < num_sets; ++i) {
    std::vector<void*> set;
    if (!device->AcquireHwEvents(count, set)) {
      return false;
    }
    pool.push_back(std::move(set));
  }
  return true;
}

bool GraphSignalManager::AcquireSet(amd::Device* device, int count,
                                    std::vector<void*>& out_set) {
  if (count <= 0) {
    out_set.clear();
    return true;
  }

  {
    std::lock_guard<std::mutex> lock(lock_);
    auto& pool = free_sets_[device];
    if (!pool.empty()) {
      // Hot path: just hand out a ready (already-armed) set, then patch it.
      out_set = std::move(pool.back());
      pool.pop_back();
      return true;
    }
  }

  // Fallback only: more launches in flight than pre-created sets. Take another
  // armed set from the device; it joins this pool when released.
  return device->AcquireHwEvents(count, out_set);
}

void GraphSignalManager::ReleaseSet(amd::Device* device, std::vector<void*>& set) {
  if (set.empty()) {
    return;
  }
  // Re-arm the signals for the next launch. Safe here because this runs from
  // the launch completion callback, so the GPU work that used them is done.
  device->ResetHwEvents(set);
  std::lock_guard<std::mutex> lock(lock_);
  free_sets_[device].push_back(std::move(set));
}

// ================================================================================================
bool GraphKernelArgManager::AllocGraphKernargPool(size_t pool_size, amd::Device* device) {
  assert(pool_size > 0);
  address graph_kernarg_base;
  if (device->info().largeBar_) {
    amd::Device::AllocationFlags flags = {};
    flags.executable_ = true;
    graph_kernarg_base = reinterpret_cast<address>(device->deviceLocalAlloc(pool_size, flags));
    device_kernarg_pool_ = true;
  } else {
    graph_kernarg_base = reinterpret_cast<address>(
        device->hostAlloc(pool_size, 0, amd::Device::MemorySegment::kKernArg));
  }

  if (graph_kernarg_base == nullptr) {
    return false;
  }
  kernarg_graph_[device].push_back(KernelArgPoolGraph(graph_kernarg_base, pool_size));
  return true;
}

address GraphKernelArgManager::AllocKernArg(size_t size, size_t alignment, int devId) {
  if (size == 0) {
    return nullptr;
  }

  amd::Device* device = g_devices[devId]->devices()[0];
  assert(alignment != 0 && "Alignment must be non-zero");

  // Check if we have any pools allocated for this device
  auto& device_pools = kernarg_graph_[device];
  if (device_pools.empty()) {
    return nullptr;
  }

  auto& current_pool = device_pools.back();
  // Calculate aligned address for the allocation
  address aligned_addr = amd::alignUp(current_pool.kernarg_pool_addr_ + current_pool.kernarg_pool_offset_, alignment);
  const size_t new_pool_usage = (aligned_addr + size) - current_pool.kernarg_pool_addr_;

  // Check if allocation fits in current pool
  if (new_pool_usage <= current_pool.kernarg_pool_size_) {
    current_pool.kernarg_pool_offset_ = new_pool_usage;
    return aligned_addr;
  }

  // Current pool is full - allocate a new pool with the same size
  if (!AllocGraphKernargPool(current_pool.kernarg_pool_size_, device)) {
    return nullptr;
  }

  // Recursively allocate from the new pool
  return AllocKernArg(size, alignment, devId);
}

void GraphKernelArgManager::ReadBackOrFlush() {
  if (!device_kernarg_pool_) {
    return;
  }

  for (const auto& kernarg : kernarg_graph_) {
    const auto kernArgImpl = kernarg.first->settings().kernel_arg_impl_;

    if (kernArgImpl == KernelArgImpl::DeviceKernelArgsReadback) {
      const auto& pool = kernarg.second.back();
      if (pool.kernarg_pool_addr_ == 0) {
        continue;
      }

      // Perform readback operation on the last byte of the pool
      address dev_ptr = pool.kernarg_pool_addr_ + pool.kernarg_pool_size_;
      volatile unsigned char* sentinel_ptr = reinterpret_cast<volatile unsigned char*>(dev_ptr - 1);

      // Read-modify-write sequence with memory barriers
      volatile unsigned char kSentinel = *sentinel_ptr;
#if defined(ATI_ARCH_X86)
      _mm_sfence();
#else
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
      *sentinel_ptr = kSentinel;
#if defined(ATI_ARCH_X86)
      _mm_mfence();
#else
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
      kSentinel = *sentinel_ptr;
      (void)kSentinel; // Suppress unused variable warning
    }
  }
}
}  // namespace hip
