// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "litert/vendors/intel_openvino/dispatch/invocation_context.h"

#include <algorithm>
#include <atomic>
#include <chrono>  // NOLINT
#include <cstddef>
#include <cstdint>
#include <future>  // NOLINT
#include <map>
#include <memory>
#include <optional>
#include <ratio>  // NOLINT
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/cc/options/litert_intel_openvino_options.h"
#if defined(__ANDROID__)
#include <unistd.h>

#include "litert/vendors/intel_openvino/dispatch/npu_hal_wrapper.h"
#endif

#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model.h"  // NOLINT
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer.h"  // NOLINT
#include "litert/c/litert_tensor_buffer_requirements.h"  // NOLINT
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/c/options/litert_intel_openvino_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/intel_openvino/bytecode_header.h"
#include "litert/vendors/intel_openvino/compiler/global_graph.h"
#include "litert/vendors/intel_openvino/dispatch/mapped_pages.h"
#include "litert/vendors/intel_openvino/dispatch/ov_c.h"
#include "litert/vendors/intel_openvino/dispatch/weight_bank_runtime.h"

namespace {

// Extracts supported runtime configuration options and performance mode from
// IntelOpenVinoOptions to apply when the model is imported. Names and values
// are the strings the OpenVINO C API takes.
std::map<std::string, std::string> ExtractDispatchRuntimeProperties(
    const ::litert::intel_openvino::IntelOpenVinoOptions* intel_openvino_opts) {
  std::map<std::string, std::string> properties;
  if (intel_openvino_opts == nullptr) {
    return properties;
  }

  // 1. Extract allowed runtime properties from configs_map
  int num_custom_options = intel_openvino_opts->GetNumConfigsMapOptions();
  for (int i = 0; i < num_custom_options; ++i) {
    auto [key, value] = intel_openvino_opts->GetConfigsMapOption(i);
    if (litert::openvino::IsSupportedRuntimeOption(key)) {
      properties[key] = value;
      LITERT_LOG(LITERT_INFO, "Dispatch: applying runtime config: %s = %s",
                 key.c_str(), value.c_str());
    }
  }

  // 2. Set performance mode hint if not explicitly configured in configs_map
  if (properties.find("PERFORMANCE_HINT") == properties.end()) {
    switch (intel_openvino_opts->GetPerformanceMode()) {
      case kLiteRtIntelOpenVinoPerformanceModeThroughput:
        properties["PERFORMANCE_HINT"] = "THROUGHPUT";
        break;
      case kLiteRtIntelOpenVinoPerformanceModeCumulativeThroughput:
        properties["PERFORMANCE_HINT"] = "CUMULATIVE_THROUGHPUT";
        break;
      case kLiteRtIntelOpenVinoPerformanceModeLatency:
      default:
        properties["PERFORMANCE_HINT"] = "LATENCY";
        break;
    }
  }

  return properties;
}

}  // namespace

litert::Expected<LiteRtDispatchInvocationContextT::Ptr>
LiteRtDispatchInvocationContextT::Create(
    LiteRtDispatchDeviceContextT& device_context,
    LiteRtDispatchExecutableType exec_type,
    const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
    int num_inputs, int num_outputs,
    const IntelOpenVinoOptions* intel_openvino_opts) {
  // Create() records WHAT to import and returns; the import itself happens in
  // EnsureImported() on first real use. A multi-context bundle delegates every
  // tier's signatures, and a session that never leaves its first tier must
  // never pay for the others' blobs.
  //
  // Nothing import-related is pre-resolved here: holding derived state between
  // Create() and the import is what makes a deferred object complicated. The
  // whole job, container parse included, runs in one piece at import time.
  // Consequence to be aware of: a bad container, an absent device or an
  // out-of-bounds pool span is now reported on first use rather than at model
  // load.
  if (exec_bytecode_buffer == nullptr) {
    return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                         "Null bytecode buffer");
  }
  LITERT_LOG(
      LITERT_INFO, "Openvino InvocationContext created, import deferred ('%s')",
      (function_name != nullptr && function_name[0] != '\0') ? function_name
                                                             : "<unnamed>");
  // The one thing read here: the node's KV tier, an immutable field of its
  // subgraph record that release and prefetch need before any import.
  int64_t kv_tier = 0;
  const auto* bytes =
      static_cast<const uint8_t*>(exec_bytecode_buffer->base_addr) +
      exec_bytecode_buffer->offset;
  if (function_name != nullptr &&
      litert::openvino::OpenVinoGlobalGraph::HasMagic(
          bytes, exec_bytecode_buffer->size)) {
    // A parse error is left for the import to report.
    if (auto graph = litert::openvino::OpenVinoGlobalGraph::Parse(
            bytes, exec_bytecode_buffer->size)) {
      auto it = graph->subgraphs.find(function_name);
      if (it != graph->subgraphs.end()) kv_tier = it->second.kv_tier;
    }
  }
  auto runtime_properties =
      ExtractDispatchRuntimeProperties(intel_openvino_opts);
  Ptr context(new LiteRtDispatchInvocationContextT(
      device_context, *exec_bytecode_buffer,
      function_name != nullptr ? std::string(function_name) : std::string(),
      kv_tier, num_inputs, num_outputs, std::move(runtime_properties)));
  device_context.RegisterInvocationContext(context.get());
  return context;
}

LiteRtDispatchInvocationContextT::~LiteRtDispatchInvocationContextT() {
  // Unregister first, so no new prefetch can start; then wait for one still
  // running, which would otherwise touch a freed context.
  device_context_.UnregisterInvocationContext(this);
  absl::MutexLock lock(prefetch_mutex_);
  if (prefetch_.valid()) prefetch_.wait();
}

bool LiteRtDispatchInvocationContextT::TryReleaseImported() {
  if (!use_mutex_.try_lock()) return false;
  const bool locked = import_mutex_.try_lock();
  if (locked) {
    ReleaseImportedLocked();
    import_mutex_.unlock();
  }
  use_mutex_.unlock();
  return locked;
}

void LiteRtDispatchInvocationContextT::ReleaseImportedLocked() {
  if (!imported_) return;
  // Freeing the infer request and the compiled model drops this node's
  // imported blob. bound_weights_ are views the request borrowed, so they go
  // with it. attached_inputs_/attached_outputs_ are kept on purpose.
  infer_request_.reset();
  compiled_model_.reset();
  bound_weights_.clear();
  // The next import creates a new compiled model at the default priority.
  requested_model_priority_.reset();
  imported_ = false;
  LITERT_LOG(LITERT_INFO,
             "EVICT released imported model for '%s' (%zu byte payload); it "
             "will re-import on next use",
             function_name_.empty() ? "<unnamed>" : function_name_.c_str(),
             imported_bytes_);
  imported_bytes_ = 0;
}

litert::Expected<void> LiteRtDispatchInvocationContextT::EnsureImported() {
  return EnsureImported(/*foreground=*/true);
}

litert::Expected<void> LiteRtDispatchInvocationContextT::EnsureImported(
    bool foreground) {
  // Make room BEFORE importing, not after. The host peak is set at the moment
  // a tier crossing holds the old tier's blob and the new one at once, so an
  // eviction that runs afterwards -- however correct -- cannot lower it.
  // Outside the import lock, so a node never holds its own while trying
  // others'. Only for the foreground: a background import of a tier the
  // foreground has already left must not evict the tier it moved to.
  if (foreground && !imported_.load(std::memory_order_relaxed)) {
    device_context_.ReleaseOthersForImport(this);
  }

  {
    absl::MutexLock lock(import_mutex_);
    if (imported_) return {};
    LITERT_RETURN_IF_ERROR(ImportLocked());
    imported_ = true;

    // Re-bind this node's buffers from our record. Needed after a release: the
    // kernel attaches a node's buffers only on its first run and will not
    // attach them again for the re-import.
    for (const auto& [index, handle] : attached_inputs_) {
      LITERT_RETURN_IF_ERROR(BindInput(index, handle));
    }
    for (const auto& [index, handle] : attached_outputs_) {
      LITERT_RETURN_IF_ERROR(BindOutput(index, handle));
    }
  }
  // Outside the lock: start importing this tier's other nodes in the
  // background, so e.g. the decode partition is ready by the time prefill
  // ends instead of importing inside the first decode step.
  if (foreground) device_context_.PrefetchSameTier(this);
  return {};
}

void LiteRtDispatchInvocationContextT::StartBackgroundImport() {
  absl::MutexLock lock(prefetch_mutex_);
  if (prefetch_.valid() || imported_.load(std::memory_order_relaxed)) return;
  // EnsureImported takes this node's import lock, so a foreground use that
  // arrives mid-import waits for it instead of importing twice.
  prefetch_ = std::async(std::launch::async, [this]() {
    const auto t0 = std::chrono::steady_clock::now();
    auto status = EnsureImported(/*foreground=*/false);
    // The foreground left this tier while we were importing; its release
    // skipped us as busy, so release now.
    if (status && KvTier() != device_context_.ActiveTier()) {
      TryReleaseImported();
    }
    LITERT_LOG(status ? LITERT_INFO : LITERT_WARNING,
               "PREFETCH '%s' background import %s in %.1f ms",
               function_name_.empty() ? "<unnamed>" : function_name_.c_str(),
               status ? "done" : "FAILED",
               std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
                   .count());
  });
}

litert::Expected<void> LiteRtDispatchInvocationContextT::ImportLocked() {
  const LiteRtMemBuffer* exec_bytecode_buffer = &exec_bytecode_buffer_;
  const char* function_name =
      function_name_.empty() ? nullptr : function_name_.c_str();
  const void* exec_bytecode_ptr =
      static_cast<const uint8_t*>(exec_bytecode_buffer->base_addr) +
      exec_bytecode_buffer->offset;
  auto exec_bytecode_size = exec_bytecode_buffer->size;

  // GlobalGraph weight sharing: the compiler returns ONE container blob for all
  // partitions (magic "OVGLOBAL") holding a contiguous shared buffer pool +
  // per-subgraph {payload, const_map, device}. We Parse it ZERO-COPY (the pool
  // can be multi-GB; only the small weightless payload is copied out) ONCE and
  // select THIS partition's subgraph (by function_name, which the plugin sets
  // to the graph name; fall back to the sole subgraph). The subgraph's weights
  // are resolved against the pool at import below:
  //   - GPU: bound as views into a shared USM-host copy of the pool.
  //   - NPU: the pool is handed to NPUW as a file region -- the model file
  //     itself when it is fd-backed, else a staged temp file -- and each
  //     Constant's WeightlessCacheAttribute bin_offset resolves to
  //     mmap->data() + bin_offset.
  // Non-shared models skip this and use the raw bytecode directly.
  // |global_graph| is kept at function scope (its spans alias
  // exec_bytecode_buffer, which outlives this function) so the GPU bank fill
  // below can reuse it -- no second parse.
  bool has_container = false;
  std::optional<litert::openvino::OpenVinoGlobalGraph> global_graph;
  std::map<std::string, uint32_t> selected_const_map;
  std::optional<LiteRtIntelOpenVinoGraphBackend> selected_device;
  // Zero-copy view of the contiguous weight pool (aliases exec_bytecode_buffer,
  // which outlives this function). Used by the NPU arm to stage the pool.
  const uint8_t* pool_ptr = nullptr;
  size_t pool_size = 0;
  if (litert::openvino::OpenVinoGlobalGraph::HasMagic(
          static_cast<const uint8_t*>(exec_bytecode_ptr), exec_bytecode_size)) {
    has_container = true;
    LITERT_ASSIGN_OR_RETURN(global_graph,
                            litert::openvino::OpenVinoGlobalGraph::Parse(
                                static_cast<const uint8_t*>(exec_bytecode_ptr),
                                exec_bytecode_size));
    pool_ptr = global_graph->pool.data();
    pool_size = global_graph->pool.size();

    const litert::openvino::OpenVinoGlobalGraph::Subgraph* selected = nullptr;
    if (function_name != nullptr && function_name[0] != '\0') {
      auto it = global_graph->subgraphs.find(function_name);
      if (it != global_graph->subgraphs.end()) selected = &it->second;
    }
    if (selected == nullptr && !global_graph->subgraphs.empty()) {
      // Only fall back to the sole subgraph; with multiple partitions a
      // missing/mismatched function_name is ambiguous, so fail rather than
      // silently load the wrong partition's payload.
      if (global_graph->subgraphs.size() == 1) {
        LITERT_LOG(LITERT_WARNING,
                   "GlobalGraph: function_name '%s' not found, falling back "
                   "to sole subgraph '%s'",
                   function_name ? function_name : "(null)",
                   global_graph->subgraphs.begin()->first.c_str());
        selected = &global_graph->subgraphs.begin()->second;
      } else {
        return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                             "GlobalGraph: function_name not found and "
                             "multiple subgraphs exist");
      }
    }
    if (selected == nullptr) {
      return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                           "GlobalGraph: no subgraph for function_name");
    }
    LITERT_LOG(LITERT_INFO,
               "GlobalGraph: selected subgraph (%zu byte payload) for "
               "function_name '%s'",
               selected->payload.size(),
               function_name ? function_name : "(null)");
    selected_const_map = selected->const_map;
    selected_device =
        static_cast<LiteRtIntelOpenVinoGraphBackend>(selected->device);
    // Import straight from the selected (weightless-on-NPU /
    // Parameters-on-GPU) payload: it aliases exec_bytecode_buffer, which
    // outlives this function, so no copy is needed.
    exec_bytecode_ptr = selected->payload.data();
    exec_bytecode_size = selected->payload.size();
  }

  // If the compiler embedded a self-describing header, honor the device
  // recorded there.  Per-partition bytecode produced by the LiteRT OpenVINO
  // compiler plugin always carries this header, so each partition can be
  // dispatched to its own target device (NPU/CPU/GPU) even when the
  // model-wide options request a different default.
  std::string device = "NPU";  // Default device
  LiteRtIntelOpenVinoGraphBackend embedded_graph_backend =
      kLiteRtIntelOpenVinoGraphBackendNPU;
  size_t payload_offset = 0;
  bool device_from_header = litert::openvino::TryParseBytecodeHeader(
      exec_bytecode_ptr, exec_bytecode_size, &embedded_graph_backend,
      &payload_offset);
  if (device_from_header) {
    device = litert::openvino::GraphBackendToString(embedded_graph_backend);
    exec_bytecode_ptr =
        static_cast<const uint8_t*>(exec_bytecode_ptr) + payload_offset;
    exec_bytecode_size -= payload_offset;
    LITERT_LOG(LITERT_INFO, "Dispatch: using device '%s' from bytecode header",
               device.c_str());
  } else if (selected_device.has_value()) {
    // GlobalGraph subgraphs carry their target device in the container.
    device = litert::openvino::GraphBackendToString(*selected_device);
    LITERT_LOG(LITERT_INFO, "Dispatch: using device '%s' from GlobalGraph",
               device.c_str());
  } else {
    LITERT_LOG(LITERT_INFO,
               "Dispatch: no bytecode header found, defaulting to '%s'",
               device.c_str());
  }

  // Validate that the requested device is actually available on this system
  // before setting the device.
  auto core = device_context_.getCore();
  if (!core) {
    return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                         "Failed to get OpenVINO core from device context");
  }
  {
    const std::vector<std::string>& available_devices =
        OpenVINOSharedCore::GetInstance()->GetAvailableDevices();

    auto matches = [&device](const std::string& name) {
      if (name == device) return true;
      auto dot = name.find('.');
      return dot != std::string::npos && name.substr(0, dot) == device;
    };

    if (std::none_of(available_devices.begin(), available_devices.end(),
                     matches)) {
      std::string available_list;
      for (const auto& d : available_devices) {
        if (!available_list.empty()) available_list += ", ";
        available_list += d;
      }
      LITERT_LOG(LITERT_ERROR,
                 "Dispatch: requested OpenVINO device '%s' is not available. "
                 "Available devices: [%s]",
                 device.c_str(), available_list.c_str());
      return litert::Error(
          kLiteRtStatusErrorRuntimeFailure,
          "Requested OpenVINO device is not available on this system");
    }
  }
  const char* partition_name =
      function_name != nullptr && function_name[0] != '\0' ? function_name
                                                           : "(unnamed)";
  LITERT_LOG(LITERT_INFO, "OpenVINO partition '%s' using device: %s",
             partition_name, device.c_str());

  OpenVINOSharedCore::GetInstance()->SetDevice(device);

  if (!exec_bytecode_ptr || exec_bytecode_size == 0) {
    return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                         "Empty bytecode buffer");
  }

  // Resolve a GlobalGraph subgraph's weights against the shared pool. Two
  // consumption strategies over one container format:
  //   - GPU: weights are Parameters imported plainly, then bound to views into
  //     a shared usm-host buffer (below).
  //   - NPU: weights are Constants tagged with WeightlessCacheAttribute; NPUW
  //     is pointed at the pool as a file region (the model file itself, or a
  //     staged temp file) and mmaps it, resolving each constant as
  //     mmap->data() + bin_offset.
  // A non-shared model (no container) imports its payload directly.
  const bool gpu_shared = has_container && device == "GPU";
  const bool npu_shared = has_container && device == "NPU";

  // Cross-check the pool span against the ACTUAL bytecode buffer extent before
  // staging. Parse validated the pool against exec_bytecode_size, but if that
  // size overstated the truly-mapped region (e.g. a partially loaded model)
  // staging would read past the mapping and crash. Fail loudly instead.
  if (npu_shared) {
    const uint8_t* buf_base =
        static_cast<const uint8_t*>(exec_bytecode_buffer->base_addr);
    const uint8_t* buf_end =
        buf_base + exec_bytecode_buffer->offset + exec_bytecode_buffer->size;
    const uint8_t* pool_end = pool_ptr + pool_size;
    if (pool_ptr < buf_base || pool_end > buf_end) {
      LITERT_LOG(LITERT_ERROR,
                 "Dispatch: pool span [%p,%p) escapes bytecode buffer "
                 "[%p,%p); refusing to stage (container/model size mismatch)",
                 static_cast<const void*>(pool_ptr),
                 static_cast<const void*>(pool_end),
                 static_cast<const void*>(buf_base),
                 static_cast<const void*>(buf_end));
      return litert::Error(
          kLiteRtStatusErrorRuntimeFailure,
          "Shared weight pool escapes the bytecode buffer bounds");
    }
  }

  static std::atomic<bool> version_logged{false};
  if (!version_logged.exchange(true, std::memory_order_relaxed)) {
    LITERT_LOG(LITERT_INFO, "OpenVINO Dispatch: OpenVINO %s (C API)",
               litert::openvino::OvVersionString().c_str());
  }

  // Property name -> value. Through the C API every value is a string, except
  // the handle provider, which is passed by address.
  std::map<std::string, std::string> import_properties = runtime_properties_;
  ov_file_handle_provider_t handle_provider = {nullptr, nullptr};

  if (npu_shared) {
    // Hand the deduplicated pool to NPUW. Two ways, preferred first:
    //
    //  1. Straight out of the model file: the bank gives NPUW a descriptor
    //     seeked to the pool's offset, NPUW reads that position back and
    //     maps [pool, EOF). Nothing is copied, nothing is written to disk,
    //     and the pool is paged in by NPUW's own per-weight mappings.
    //  2. Staged to a temp file via WEIGHTS_PATH, when (1) is not
    //     possible -- a model loaded from memory, or Windows, where the
    //     model fd belongs to another module's C runtime. The temp file is
    //     a byte-for-byte copy of the pool starting at byte 0.
    //
    // Either way the mapping NPUW ends up with starts at the pool, so each
    // Constant's pool-relative bin_offset resolves as data() + bin_offset.
    // The bank is owned by this device context, i.e. by the CompiledModel,
    // and shared by all of its partitions: it resolves once per model.
    litert::openvino::PoolSource pool_source;
    pool_source.data = pool_ptr;
    pool_source.size = pool_size;
    if (exec_bytecode_buffer->fd >= 0) {
      const auto* buf_base =
          static_cast<const uint8_t*>(exec_bytecode_buffer->base_addr);
      pool_source.fd = exec_bytecode_buffer->fd;
      pool_source.file_offset =
          static_cast<uint64_t>(exec_bytecode_buffer->alloc_base_file_offset) +
          static_cast<uint64_t>(pool_ptr - buf_base);
    }
    // NPU_USE_NPUW is required or the plain NPU plugin rejects the NPUW blob;
    // a weight source (handle provider or WEIGHTS_PATH) + ENABLE_WEIGHTLESS
    // are required or NPUW asserts "Blob is weightless but no WEIGHTS_PATH
    // nor MODEL_PTR property is provided!".
    import_properties["NPU_USE_NPUW"] = "YES";
    import_properties["ENABLE_WEIGHTLESS"] = "YES";
    handle_provider = device_context_.NpuBank().MakeHandleProvider(pool_source);
    if (handle_provider.open != nullptr) {
      LITERT_LOG(LITERT_INFO,
                 "GlobalGraph: importing weightless NPU blob with the pool "
                 "(%zu bytes) mapped in place from the model file",
                 pool_size);
    } else {
      const std::string bank_path =
          device_context_.NpuBank().EnsureOnDisk(pool_source);
      if (bank_path.empty()) {
        return litert::Error(
            kLiteRtStatusErrorRuntimeFailure,
            "Failed to stage shared weights bank to a temp file");
      }
      import_properties["WEIGHTS_PATH"] = bank_path;
      LITERT_LOG(LITERT_INFO,
                 "GlobalGraph: importing weightless NPU blob with "
                 "WEIGHTS_PATH='%s' (%zu byte pool)",
                 bank_path.c_str(), pool_size);
    }
  }

  std::vector<ov_property_t> properties;
  properties.reserve(import_properties.size() + 1);
  for (const auto& [key, value] : import_properties) {
    properties.push_back({key.c_str(), value.c_str()});
  }
  if (handle_provider.open != nullptr) {
    properties.push_back(
        {ov_property_key_npuw_weights_handle_provider, &handle_provider});
  }

  // The blob is imported straight from the model buffer, which outlives this
  // context (see exec_bytecode_buffer_): the NPU plugin keeps using the
  // buffer after the import returns.
  ov_compiled_model_t* raw_model = nullptr;
  ov_status_e status = ov_core_import_model_props(
      core.get(), static_cast<const char*>(exec_bytecode_ptr),
      exec_bytecode_size, device.c_str(), properties.size(), properties.data(),
      &raw_model);
  if (status != OK) {
    return litert::openvino::OvError(status, "Failed to import the model");
  }
  litert::openvino::OvCompiledModelPtr compiled_model =
      litert::openvino::AdoptOvCompiledModel(raw_model);
  // Paged out, not freed: the plugin reads the payload again on first use.
  litert::openvino::ReleaseMappedPagesFromWorkingSet(exec_bytecode_ptr,
                                                     exec_bytecode_size);

  ov_infer_request_t* raw_request = nullptr;
  status =
      ov_compiled_model_create_infer_request(compiled_model.get(), &raw_request);
  if (status != OK) {
    return litert::openvino::OvError(status,
                                     "Failed to create the infer request");
  }
  litert::openvino::OvInferRequestPtr infer_request =
      litert::openvino::AdoptOvInferRequest(raw_request);

  // Bind the shared weights onto the infer request and hold the views for its
  // lifetime. GPU only: NPU weights are resolved inside NPUW from the model
  // file or the staged temp file, so nothing to bind.
  std::vector<litert::openvino::OvTensorPtr> bound_weights;
  if (gpu_shared) {
    LITERT_ASSIGN_OR_RETURN(
        std::vector<litert::openvino::BoundWeight> bound,
        device_context_.GpuBank().Bind(*global_graph, selected_const_map));
    bound_weights.reserve(bound.size());
    for (auto& b : bound) {
      status = ov_infer_request_set_input_tensor_by_index(
          infer_request.get(), b.input_index, b.view.get());
      if (status != OK) {
        return litert::openvino::OvError(status,
                                         "Failed to bind a shared weight");
      }
      bound_weights.push_back(std::move(b.view));
    }
    LITERT_LOG(LITERT_INFO, "GlobalGraph: bound %zu shared weights on GPU",
               bound_weights.size());
  }

  compiled_model_ = std::move(compiled_model);
  infer_request_ = std::move(infer_request);
  bound_weights_ = std::move(bound_weights);
  imported_bytes_ = exec_bytecode_size;

  LITERT_LOG(LITERT_INFO, "Openvino InvocationContext import SUCCESS ('%s')",
             (function_name != nullptr && function_name[0] != '\0')
                 ? function_name
                 : "<unnamed>");
  // TODO: add support for loading cached model
  return {};
}

litert::Expected<LiteRtTensorBufferRequirements>
LiteRtDispatchInvocationContextT::GetTensorBufferRequirements(
    const LiteRtRankedTensorType& tensor_type) {
  LiteRtTensorBufferType supported_tensor_buffer_types[] = {
      kLiteRtTensorBufferTypeOpenVINOTensorBuffer,
      // OpenVINO RemoteTensor doesn't support copy-free AHWB buffer. Until
      // it's supported, we use DMA-BUF.
      kLiteRtTensorBufferTypeDmaBuf,
      kLiteRtTensorBufferTypeAhwb,
      kLiteRtTensorBufferTypeHostMemory,
  };

  int num_supported_tensor_buffer_types =
      sizeof(supported_tensor_buffer_types) /
      sizeof(supported_tensor_buffer_types[0]);
  auto buffer_size = litert::RankedTensorType(tensor_type).Bytes();
  if (!buffer_size) {
    return litert::Unexpected(buffer_size.Error());
  }

  LiteRtTensorBufferRequirements requirements;
  auto status =
      device_context_.runtime_context()->create_tensor_buffer_requirements(
          num_supported_tensor_buffer_types, supported_tensor_buffer_types,
          *buffer_size, 0, /*strides=*/nullptr, &requirements);
  if (status != kLiteRtStatusOk)
    return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                              "Failed to get buffer requirements");

  return requirements;
}

litert::Expected<LiteRtTensorBufferRequirements>
LiteRtDispatchInvocationContextT::GetInputRequirements(
    int input_index, const LiteRtRankedTensorType& tensor_type) {
  return GetTensorBufferRequirements(tensor_type);
}

litert::Expected<LiteRtTensorBufferRequirements>
LiteRtDispatchInvocationContextT::GetOutputRequirements(
    int output_index, const LiteRtRankedTensorType& tensor_type) {
  return GetTensorBufferRequirements(tensor_type);
}

litert::Expected<void> LiteRtDispatchInvocationContextT::AttachInput(
    int graph_input_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  // AttachInput/AttachOutput fire in the same Eval as the first Invoke, so
  // this is the natural materialization point: a signature that is never run
  // is never attached either, and so never imports.
  absl::ReaderMutexLock use(use_mutex_);
  LITERT_RETURN_IF_ERROR(EnsureImported());
  attached_inputs_.emplace_back(graph_input_index, tensor_buffer_handle);
  return BindInput(graph_input_index, tensor_buffer_handle);
}

litert::Expected<void> LiteRtDispatchInvocationContextT::BindInput(
    int graph_input_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  LITERT_ASSIGN_OR_RETURN(litert::openvino::OvTensorPtr ov_tensor,
                          device_context_.getOVTensor(tensor_buffer_handle));
  // TODO: visit this if need to maintain graph indices for inputs and outputs
  // in dispatch_api
  const ov_status_e status = ov_infer_request_set_input_tensor_by_index(
      infer_request_.get(), graph_input_index, ov_tensor.get());
  if (status != OK) {
    return litert::openvino::OvError(status, "Failed to set an input tensor");
  }
  return {};
}

litert::Expected<void> LiteRtDispatchInvocationContextT::AttachOutput(
    int graph_output_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  absl::ReaderMutexLock use(use_mutex_);
  LITERT_RETURN_IF_ERROR(EnsureImported());
  attached_outputs_.emplace_back(graph_output_index, tensor_buffer_handle);
  return BindOutput(graph_output_index, tensor_buffer_handle);
}

litert::Expected<void> LiteRtDispatchInvocationContextT::BindOutput(
    int graph_output_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  LITERT_ASSIGN_OR_RETURN(litert::openvino::OvTensorPtr ov_tensor,
                          device_context_.getOVTensor(tensor_buffer_handle));
  // TODO: visit this if need to maintain graph indices for inputs and outputs
  // in dispatch_api
  const ov_status_e status = ov_infer_request_set_output_tensor_by_index(
      infer_request_.get(), graph_output_index, ov_tensor.get());
  if (status != OK) {
    return litert::openvino::OvError(status, "Failed to set an output tensor");
  }
  return {};
}

#if defined(LITERT_INTEL_OPENVINO_NPU_HAL)
namespace {

// State shared with the NPU HAL hook's callbacks for one inference. The hook
// calls back on the invoking thread; nothing OpenVINO crosses into it.
struct GatedRun {
  ov_infer_request_t* request;
  int timeout_ms;
  // Set once the hook has called start. After that, a failure must not be
  // retried by running the inference again.
  bool started = false;
  bool timed_out = false;
  // OpenVINO error text for a failed start or wait.
  std::optional<std::string> error;
};

void GatedStart(void* user) {
  auto* run = static_cast<GatedRun*>(user);
  run->started = true;
  const ov_status_e status = ov_infer_request_start_async(run->request);
  if (status != OK) {
    // `start` returns void, so the failure is reported through `wait`.
    run->error = litert::openvino::OvErrorMessage(status);
  }
}

// `timeout_ns` is the hook's optional deadline. The hook passes UINT64_MAX,
// which its header defines as "no HAL-side deadline; the shim owns its own
// timeout", so the dispatch's own limit (run->timeout_ms) applies. Honor the
// smaller of the two if a hook ever passes a finite value.
int GatedWait(void* user, uint64_t /*timeout_ns*/) {
  auto* run = static_cast<GatedRun*>(user);
  if (run->error.has_value()) return litert::openvino::kGatedWaitFailed;
  const ov_status_e status =
      ov_infer_request_wait_for(run->request, run->timeout_ms);
  if (status == RESULT_NOT_READY) {
    // Known limitation: the request is not cancelled (the Intel NPU plugin
    // does not support cancel), so it may still be running. The hook reports
    // the NPU HAL work as ended when this returns non-zero, and the next
    // invoke gets REQUEST_BUSY until the device finishes.
    run->timed_out = true;
    return litert::openvino::kGatedWaitFailed;
  }
  if (status != OK) {
    run->error = litert::openvino::OvErrorMessage(status);
    return litert::openvino::kGatedWaitFailed;
  }
  return litert::openvino::kGatedWaitOk;
}

}  // namespace
#endif  // defined(LITERT_INTEL_OPENVINO_NPU_HAL)

litert::Expected<void> LiteRtDispatchInvocationContextT::Invoke() {
  // Normally a no-op: AttachInput/AttachOutput already imported. Kept so a
  // graph with no attachable I/O still works.
  absl::ReaderMutexLock use(use_mutex_);
  LITERT_RETURN_IF_ERROR(EnsureImported());
#if defined(LITERT_INTEL_OPENVINO_NPU_HAL)
  const LiteRtSchedulingInfo* scheduling_info = GetSchedulingInfo();
  const bool has_job_priority =
      scheduling_info != nullptr &&
      (scheduling_info->fields_mask & kLiteRtSchedulingInfoFieldJobPriority);
  const litert::openvino::NpuHalHooks& npu_hal_hooks =
      litert::openvino::GetNpuHalHooks();

  // The HAL library loaded but is missing a required entry point: this is a
  // broken HAL, not a HAL-less device. Abort instead of silently continuing.
  if (npu_hal_hooks.load_error) {
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        "libnpu_hal_hook.so loaded but required symbols are missing");
  }

  // Route every inference through the NPU HAL whenever the hook is present.
  // When the caller supplied no job priority, schedule at the default priority
  // instead of bypassing the HAL.
  if (npu_hal_hooks.run_gated != nullptr) {
    const bool has_original_uid =
        scheduling_info != nullptr &&
        (scheduling_info->fields_mask & kLiteRtSchedulingInfoFieldOriginalUid);
    const int32_t original_uid = has_original_uid
                                     ? scheduling_info->original_uid
                                     : static_cast<int32_t>(getuid());

    // Caller's own job priority, [0, 1000] with smaller values meaning higher
    // priority. Reported to the HAL as-is.
    const int32_t job_priority = has_job_priority
                                     ? scheduling_info->job_priority
                                     : litert::openvino::kDefaultJobPriority;
    // The hook owns the priority model and maps the result to the OpenVINO
    // hint.
    const std::optional<std::string_view> ov_priority =
        litert::openvino::ResolveOvModelPriority(job_priority, original_uid);
    if (ov_priority.has_value() && ov_priority != requested_model_priority_) {
      // Best-effort: a plugin that rejects the model-priority property must not
      // fail the invoke. OpenVINO before 26.5 does not implement this property
      // on the NPUW compiled model.
      const ov_property_t priority[] = {
          {"MODEL_PRIORITY", ov_priority->data()}};
      const ov_status_e status =
          ov_compiled_model_set_properties(compiled_model_.get(), 1, priority);
      if (status != OK) {
        LITERT_LOG(LITERT_WARNING,
                   "NPU HAL model priority not applied, ignoring: %s",
                   litert::openvino::OvErrorMessage(status).c_str());
      }
      // Remembered either way so a failing plugin is not retried every
      // inference.
      requested_model_priority_ = ov_priority;
    }

    // `run` and `ops` live on this stack frame. The hook calls start and wait
    // synchronously on this thread and does not use either one after
    // run_gated returns; the context it hands back is released below.
    GatedRun run{infer_request_.get(), kInferRequestTimeoutMs};
    const npu_hal_infer_ops_t ops = {sizeof(npu_hal_infer_ops_t), &GatedStart,
                                     &GatedWait, /*cancel=*/nullptr,
                                     /*get_output=*/nullptr};
    const int rc = npu_hal_hooks.run_gated(job_priority, original_uid, &ops,
                                           &run, &ctx);
    if (ctx != nullptr) {
      if (npu_hal_hooks.release_context != nullptr) {
        npu_hal_hooks.release_context(ctx);
      }
      ctx = nullptr;
    }
    // run_gated returns OK only after start has run and wait returned 0 (the
    // inference is complete), so success needs no further check here.
    if (rc == NPU_HAL_SUBMIT_OK) {
      return {};
    }
    if (rc == NPU_HAL_SUBMIT_ACCESS_DENIED) {
      // The HAL refused this app. Running the inference anyway would bypass
      // the policy. The request was never started, so it is kept: the context
      // is still marked imported, and a later invoke can be admitted.
      return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                                "NPU HAL denied direct NPU access to this app");
    }
    if (run.started) {
      // The inference started and then failed: do not run it again.
      if (run.timed_out) {
        return litert::Unexpected(
            kLiteRtStatusErrorRuntimeFailure,
            "Failed to execute inference request due to timeout");
      }
      return litert::Unexpected(
          kLiteRtStatusErrorRuntimeFailure,
          run.error.has_value() ? *run.error
                                : "NPU HAL inference failed after it started");
    }
    // The HAL never started the inference (unreachable, or an error before
    // admission): run it directly, as if the HAL were not there.
    LITERT_LOG(LITERT_WARNING,
               "NPU HAL not used (rc=%d), running without HAL notification",
               rc);
    // Falls through to the direct path below.
  }
#endif  // defined(LITERT_INTEL_OPENVINO_NPU_HAL)
  ov_status_e status = ov_infer_request_start_async(infer_request_.get());
  if (status != OK) {
    return litert::openvino::OvError(status,
                                     "Failed to start the inference request");
  }
  status =
      ov_infer_request_wait_for(infer_request_.get(), kInferRequestTimeoutMs);
  if (status == RESULT_NOT_READY) {
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        "Failed to execute inference request due to timeout");
  }
  if (status != OK) {
    return litert::openvino::OvError(status,
                                     "Failed to execute inference request");
  }
  return {};
}
