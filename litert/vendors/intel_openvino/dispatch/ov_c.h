// Copyright 2026 Google LLC.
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

#ifndef ODML_LITERT_LITERT_VENDORS_OPENVINO_DISPATCH_OV_C_H_
#define ODML_LITERT_LITERT_VENDORS_OPENVINO_DISPATCH_OV_C_H_

// Helpers for calling OpenVINO through its C API (libopenvino_c.so) only, so
// that no C++ object crosses between this library and OpenVINO.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "openvino/c/openvino.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/cc/litert_expected.h"

namespace litert {
namespace openvino {

// Shared handles: the dispatch copies tensors around and keeps a compiled
// model alive next to its infer request.
using OvCorePtr = std::shared_ptr<ov_core_t>;
using OvTensorPtr = std::shared_ptr<ov_tensor_t>;
using OvCompiledModelPtr = std::shared_ptr<ov_compiled_model_t>;
using OvInferRequestPtr = std::shared_ptr<ov_infer_request_t>;
using OvRemoteContextPtr = std::shared_ptr<ov_remote_context_t>;

inline OvCorePtr AdoptOvCore(ov_core_t* core) {
  return OvCorePtr(core, ov_core_free);
}
inline OvTensorPtr AdoptOvTensor(ov_tensor_t* tensor) {
  return OvTensorPtr(tensor, ov_tensor_free);
}
inline OvCompiledModelPtr AdoptOvCompiledModel(ov_compiled_model_t* model) {
  return OvCompiledModelPtr(model, ov_compiled_model_free);
}
inline OvInferRequestPtr AdoptOvInferRequest(ov_infer_request_t* request) {
  return OvInferRequestPtr(request, ov_infer_request_free);
}
inline OvRemoteContextPtr AdoptOvRemoteContext(ov_remote_context_t* context) {
  return OvRemoteContextPtr(context, ov_remote_context_free);
}

// Text for a failed C call. ov_get_last_err_msg() is one process-wide message
// that another thread can replace, so it is for logs only: branch on the
// status.
inline std::string OvErrorMessage(ov_status_e status) {
  std::string message = ov_get_error_info(status);
  if (const char* detail = ov_get_last_err_msg()) {
    message += ": ";
    message += detail;
    ov_free(detail);
  }
  return message;
}

inline Unexpected OvError(ov_status_e status, std::string_view what) {
  return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                    std::string(what) + ": " + OvErrorMessage(status));
}

// The OpenVINO build number, e.g. "2026.5.0-23836-f36b4c17f38".
inline std::string OvVersionString() {
  ov_version_t version = {nullptr, nullptr};
  if (ov_get_openvino_version(&version) != OK) return "unknown";
  std::string build = version.buildNumber ? version.buildNumber : "unknown";
  ov_version_free(&version);
  return build;
}

// Non-owning ov_shape_t over `dims`, for the duration of one C call.
inline ov_shape_t OvShapeView(std::vector<int64_t>& dims) {
  return ov_shape_t{static_cast<int64_t>(dims.size()), dims.data()};
}

inline std::string OvShapeToString(const std::vector<int64_t>& dims) {
  std::string out = "[";
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i != 0) out += ",";
    out += std::to_string(dims[i]);
  }
  return out + "]";
}

inline size_t OvTensorByteSize(const OvTensorPtr& tensor) {
  size_t bytes = 0;
  if (tensor) ov_tensor_get_byte_size(tensor.get(), &bytes);
  return bytes;
}

inline void* OvTensorData(const OvTensorPtr& tensor) {
  void* data = nullptr;
  if (tensor) ov_tensor_data(tensor.get(), &data);
  return data;
}

inline bool IsSupportedRuntimeOption(std::string_view key) {
  return key == "NPU_TURBO" || key == "PERFORMANCE_HINT";
}

// Bits per element, or 0 for a type without a fixed size.
inline size_t OvElementBitWidth(ov_element_type_e type) {
  switch (type) {
    case U1:
      return 1;
    case U2:
      return 2;
    case U3:
      return 3;
    case I4:
    case U4:
    case NF4:
    case F4E2M1:
      return 4;
    case U6:
      return 6;
    case BOOLEAN:
    case I8:
    case U8:
    case F8E4M3:
    case F8E5M3:
    case F8E8M0:
      return 8;
    case BF16:
    case F16:
    case I16:
    case U16:
      return 16;
    case F32:
    case I32:
    case U32:
      return 32;
    case F64:
    case I64:
    case U64:
      return 64;
    default:
      return 0;
  }
}

// A tensor over caller-owned memory; the memory must outlive the tensor.
inline Expected<OvTensorPtr> OvWrapHostMemory(ov_element_type_e type,
                                              std::vector<int64_t>& dims,
                                              void* memory) {
  ov_tensor_t* tensor = nullptr;
  const ov_status_e status =
      ov_tensor_create_from_host_ptr(type, OvShapeView(dims), memory, &tensor);
  if (status != OK) {
    return OvError(status, "Failed to wrap host memory as an OpenVINO tensor");
  }
  return AdoptOvTensor(tensor);
}

// An NPU remote tensor over a dma-buf, the C form of
// ov::intel_npu::level_zero::ZeroContext::create_tensor(type, shape, fd).
inline Expected<OvTensorPtr> OvCreateNpuDmaBufTensor(
    const OvCorePtr& core, ov_element_type_e type, std::vector<int64_t>& dims,
    int fd) {
  ov_remote_context_t* raw_context = nullptr;
  ov_status_e status =
      ov_core_get_default_context(core.get(), "NPU", &raw_context);
  if (status != OK) {
    return OvError(status, "Failed to get the NPU remote context");
  }
  const OvRemoteContextPtr context = AdoptOvRemoteContext(raw_context);
  // MEM_HANDLE is read as a void* by the C binding, every other key as a
  // string.
  const ov_property_t properties[] = {
      {"MEM_TYPE", "SHARED_BUF"},
      {"MEM_HANDLE", reinterpret_cast<const void*>(static_cast<intptr_t>(fd))},
  };
  ov_tensor_t* tensor = nullptr;
  status = ov_remote_context_create_tensor_props(
      context.get(), type, OvShapeView(dims), 2, properties, &tensor);
  if (status != OK) {
    return OvError(status, "Failed to create an NPU tensor over a dma-buf");
  }
  return AdoptOvTensor(tensor);
}

// DYNAMIC means the type has no OpenVINO tensor equivalent.
inline ov_element_type_e MapLiteTypeToOv(LiteRtElementType element_type) {
  switch (element_type) {
    case kLiteRtElementTypeBool:
      return BOOLEAN;
    case kLiteRtElementTypeInt2:
      // i2 weights are converted to u2 before reaching OpenVINO.
      return U2;
    case kLiteRtElementTypeInt4:
      return I4;
    case kLiteRtElementTypeUInt4:
      return U4;
    case kLiteRtElementTypeInt8:
      return I8;
    case kLiteRtElementTypeInt16:
      return I16;
    case kLiteRtElementTypeInt32:
      return I32;
    case kLiteRtElementTypeInt64:
      return I64;
    case kLiteRtElementTypeUInt8:
      return U8;
    case kLiteRtElementTypeUInt16:
      return U16;
    case kLiteRtElementTypeUInt32:
      return U32;
    case kLiteRtElementTypeUInt64:
      return U64;
    case kLiteRtElementTypeFloat16:
      return F16;
    case kLiteRtElementTypeFloat8E4M3FN:
      return F8E4M3;
    case kLiteRtElementTypeFloat8E5M2:
      // The C enum spells f8e5m2 as F8E5M3.
      return F8E5M3;
    case kLiteRtElementTypeFloat32:
      return F32;
    case kLiteRtElementTypeFloat64:
      return F64;
    case kLiteRtElementTypeBFloat16:
      return BF16;
    default:
      return DYNAMIC;
  }
}

}  // namespace openvino
}  // namespace litert

#endif  // ODML_LITERT_LITERT_VENDORS_OPENVINO_DISPATCH_OV_C_H_
