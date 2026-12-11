// Copyright 2025 Google LLC.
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

#include "litert/vendors/intel_openvino/dispatch/openvino_tensor_buffer.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/intel_openvino/dispatch/openvino_shared_core.h"
#include "litert/vendors/intel_openvino/dispatch/ov_c.h"

namespace {

using litert::openvino::AdoptOvTensor;
using litert::openvino::OvError;
using litert::openvino::OvShapeView;
using litert::openvino::OvTensorByteSize;
using litert::openvino::OvTensorData;
using litert::openvino::OvTensorPtr;

// Converts the tensor type's dimensions to OpenVINO dimensions, rejecting
// ranks that exceed the fixed-size `dimensions` array and negative (dynamic)
// dimensions.
litert::Expected<std::vector<int64_t>> ToOvShape(
    const LiteRtRankedTensorType& tensor_type) {
  if (tensor_type.layout.rank > LITERT_TENSOR_MAX_RANK) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "Tensor rank exceeds LITERT_TENSOR_MAX_RANK.");
  }
  std::vector<int64_t> ov_shape(tensor_type.layout.rank);
  for (size_t i = 0; i < ov_shape.size(); i++) {
    const int32_t dimension = tensor_type.layout.dimensions[i];
    if (dimension < 0) {
      return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                                "Tensor dimensions must be non-negative.");
    }
    ov_shape[i] = dimension;
  }
  return ov_shape;
}

// Maps the tensor type's element type to an OpenVINO element type, rejecting
// types OpenVINO tensors can't be created with.
litert::Expected<ov_element_type_e> ToOvElementType(
    const LiteRtRankedTensorType& tensor_type) {
  const ov_element_type_e ov_element_type =
      litert::openvino::MapLiteTypeToOv(tensor_type.element_type);
  if (ov_element_type == DYNAMIC) {
    return litert::Unexpected(kLiteRtStatusErrorUnsupported,
                              "Unsupported element type for OpenVINO tensor.");
  }
  return ov_element_type;
}

}  // namespace

litert::Expected<void> OpenVinoTensorBuffer::Alloc(
    const LiteRtRankedTensorType& tensor_type, size_t size) {
  absl::MutexLock lock(mutex_);
  if (allocated_) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "The OpenVino tensor has been allocated.");
  }
  const std::string device = OpenVINOSharedCore::GetInstance()->GetDevice();
  if (device != "NPU" && device != "GPU" && device != "CPU") {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "Unsupported OpenVINO device: " + device);
  }
  LITERT_ASSIGN_OR_RETURN(element_type_, ToOvElementType(tensor_type));
  LITERT_ASSIGN_OR_RETURN(shape_, ToOvShape(tensor_type));
  allocated_ = true;
  return {};
}

litert::Expected<void> OpenVinoTensorBuffer::Wrap(
    const LiteRtRankedTensorType& tensor_type, void* host_memory, size_t size) {
  absl::MutexLock lock(mutex_);
  if (allocated_) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "The OpenVino tensor has been allocated.");
  }
  if (host_memory == nullptr) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "Cannot wrap null host memory.");
  }

  LITERT_ASSIGN_OR_RETURN(element_type_, ToOvElementType(tensor_type));
  LITERT_ASSIGN_OR_RETURN(shape_, ToOvShape(tensor_type));

  // A tensor over an external pointer never frees it, so destroying this
  // wrapper leaves the owner's memory intact.
  ov_tensor_t* tensor = nullptr;
  const ov_status_e status = ov_tensor_create_from_host_ptr(
      element_type_, OvShapeView(shape_), host_memory, &tensor);
  if (status != OK) {
    return OvError(status, "Failed to wrap memory as an OpenVINO tensor");
  }
  ov_tensor_ = AdoptOvTensor(tensor);
  if (OvTensorByteSize(ov_tensor_) > size) {
    ov_tensor_.reset();
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "Wrapped memory is smaller than the tensor.");
  }
  allocated_ = true;
  wrapped_ = true;
  AnyWrappedFlag().store(true);
  return {};
}

bool OpenVinoTensorBuffer::AnyWrapped() { return AnyWrappedFlag().load(); }

std::atomic<bool>& OpenVinoTensorBuffer::AnyWrappedFlag() {
  static std::atomic<bool> any_wrapped{false};
  return any_wrapped;
}

litert::Expected<void> OpenVinoTensorBuffer::Materialize(const char* why) {
  if (!allocated_) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "The tensor didn't allocate.");
  }
  if (ov_tensor_) return {};
  // TODO:: Release the shared OpenVINO Core.
  const std::string device = OpenVINOSharedCore::GetInstance()->GetDevice();
  ov_tensor_t* tensor = nullptr;
  ov_status_e status;
  if (device == "NPU" || device == "GPU") {
    LITERT_ASSIGN_OR_RETURN(
        auto context, OpenVINOSharedCore::GetInstance()->GetRemoteContext());
    status = ov_remote_context_create_host_tensor(
        context.get(), element_type_, OvShapeView(shape_), &tensor);
  } else {
    status = ov_tensor_create(element_type_, OvShapeView(shape_), &tensor);
  }
  if (status != OK) {
    return OvError(status, "Failed to allocate OpenVINO tensor");
  }
  ov_tensor_ = AdoptOvTensor(tensor);
  const size_t bytes = OvTensorByteSize(ov_tensor_);
  std::memset(OvTensorData(ov_tensor_), 0, bytes);
  LITERT_LOG(LITERT_VERBOSE, "OV buffer %s created on %s (%zu B)",
             litert::openvino::OvShapeToString(shape_).c_str(), why, bytes);
  return {};
}

litert::Expected<void*> OpenVinoTensorBuffer::GetTensorData() {
  absl::MutexLock lock(mutex_);
  LITERT_RETURN_IF_ERROR(Materialize("lock"));
  return OvTensorData(ov_tensor_);
}

litert::Expected<void> OpenVinoTensorBuffer::Clear() {
  absl::MutexLock lock(mutex_);
  if (!allocated_) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "The tensor didn't allocate.");
  }
  if (ov_tensor_) {
    std::memset(OvTensorData(ov_tensor_), 0, OvTensorByteSize(ov_tensor_));
  }
  return {};
}

litert::Expected<OvTensorPtr> OpenVinoTensorBuffer::GetOVTensor() {
  absl::MutexLock lock(mutex_);
  LITERT_RETURN_IF_ERROR(Materialize("register"));
  return ov_tensor_;
}
