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

// Runs a real OpenVINO blob through the dispatch on this machine's device:
// import, bind host-memory buffers, infer, release and import again.
//
// LITERT_OV_SMOKE_BLOB must name a blob exported from a model with three
// f16 [2,3,4] inputs a, b, c and the two outputs a*b and a*b+c (OpenVINO's
// mul_add test model), compiled for the device the dispatch defaults to (NPU).
// The test is skipped when the variable is not set.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <set>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_layout.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/intel_openvino/dispatch/device_context.h"
#include "litert/vendors/intel_openvino/dispatch/invocation_context.h"

namespace {

constexpr int32_t kDimensions[] = {2, 3, 4};
constexpr LiteRtRankedTensorType kTensorType = {
    /*.element_type=*/kLiteRtElementTypeFloat16,
    ::litert::BuildLayout(kDimensions)};
constexpr size_t kElements = 2 * 3 * 4;

// IEEE half-precision bit patterns.
constexpr uint16_t kTwo = 0x4000;
constexpr uint16_t kThree = 0x4200;
constexpr uint16_t kFour = 0x4400;
constexpr uint16_t kSix = 0x4600;
constexpr uint16_t kNine = 0x4880;
constexpr uint16_t kTwelve = 0x4a00;

struct FakeHostTensorBuffer {
  LiteRtRankedTensorType tensor_type = kTensorType;
  void* host_addr = nullptr;
  size_t size = 0;
};

LiteRtRuntimeContext MakeFakeRuntimeContext() {
  LiteRtRuntimeContext ctx = {};
  ctx.get_tensor_buffer_type = [](LiteRtTensorBuffer,
                                  LiteRtTensorBufferType* type) {
    *type = kLiteRtTensorBufferTypeHostMemory;
    return kLiteRtStatusOk;
  };
  ctx.get_tensor_buffer_size = [](LiteRtTensorBuffer buf, size_t* size) {
    *size = reinterpret_cast<const FakeHostTensorBuffer*>(buf)->size;
    return kLiteRtStatusOk;
  };
  ctx.get_tensor_buffer_offset = [](LiteRtTensorBuffer, size_t* offset) {
    *offset = 0;
    return kLiteRtStatusOk;
  };
  ctx.get_tensor_buffer_tensor_type = [](LiteRtTensorBuffer buf,
                                         LiteRtRankedTensorType* type) {
    *type = reinterpret_cast<const FakeHostTensorBuffer*>(buf)->tensor_type;
    return kLiteRtStatusOk;
  };
  ctx.get_tensor_buffer_host_memory = [](LiteRtTensorBuffer buf, void** addr) {
    *addr = reinterpret_cast<const FakeHostTensorBuffer*>(buf)->host_addr;
    return kLiteRtStatusOk;
  };
  return ctx;
}

// One page-aligned tensor's worth of host memory.
struct HostTensor {
  HostTensor()
      : data(static_cast<uint16_t*>(std::aligned_alloc(4096, 4096))),
        buffer{kTensorType, data, kElements * sizeof(uint16_t)} {}
  ~HostTensor() { std::free(data); }
  void Fill(uint16_t value) {
    for (size_t i = 0; i < kElements; ++i) data[i] = value;
  }
  // The value every element holds, or 0xffff if they differ.
  uint16_t Uniform() const {
    for (size_t i = 1; i < kElements; ++i) {
      if (data[i] != data[0]) return 0xffff;
    }
    return data[0];
  }
  LiteRtTensorBuffer Handle() {
    return reinterpret_cast<LiteRtTensorBuffer>(&buffer);
  }
  uint16_t* data;
  FakeHostTensorBuffer buffer;
};

TEST(OpenVinoDispatchSmokeTest, ImportsInfersReleasesAndImportsAgain) {
  const char* blob_path = std::getenv("LITERT_OV_SMOKE_BLOB");
  if (blob_path == nullptr || blob_path[0] == '\0') {
    GTEST_SKIP() << "LITERT_OV_SMOKE_BLOB is not set";
  }
  std::ifstream file(blob_path, std::ios::binary);
  ASSERT_TRUE(file) << "cannot open " << blob_path;
  // Kept until the contexts are gone: the dispatch imports from this memory.
  const std::vector<char> blob((std::istreambuf_iterator<char>(file)),
                               std::istreambuf_iterator<char>());
  ASSERT_FALSE(blob.empty());

  const LiteRtRuntimeContext runtime_ctx = MakeFakeRuntimeContext();
  auto device_ctx = LiteRtDispatchDeviceContextT::Create(&runtime_ctx, nullptr);
  ASSERT_TRUE(device_ctx);

  const LiteRtMemBuffer bytecode = {/*.fd=*/-1, blob.data(), /*.offset=*/0,
                                    blob.size(),
                                    /*.alloc_base_file_offset=*/0};
  auto invocation = LiteRtDispatchInvocationContextT::Create(
      **device_ctx, kLiteRtDispatchExecutableTypeMlModel, &bytecode,
      /*function_name=*/nullptr, /*num_inputs=*/3, /*num_outputs=*/2,
      /*intel_openvino_opts=*/nullptr);
  ASSERT_TRUE(invocation);
  EXPECT_FALSE((*invocation)->IsImported());

  HostTensor inputs[3];
  HostTensor outputs[2];
  for (int i = 0; i < 3; ++i) {
    auto handle = (*device_ctx)->RegisterTensorBuffer(inputs[i].Handle());
    ASSERT_TRUE(handle);
    auto attached = (*invocation)->AttachInput(i, *handle);
    ASSERT_TRUE(attached) << attached.Error().Message();
  }
  EXPECT_TRUE((*invocation)->IsImported());
  for (int i = 0; i < 2; ++i) {
    auto handle = (*device_ctx)->RegisterTensorBuffer(outputs[i].Handle());
    ASSERT_TRUE(handle);
    auto attached = (*invocation)->AttachOutput(i, *handle);
    ASSERT_TRUE(attached) << attached.Error().Message();
  }

  // a = b = c, so the result does not depend on the order of the inputs.
  auto run = [&](uint16_t value) {
    for (HostTensor& input : inputs) input.Fill(value);
    for (HostTensor& output : outputs) output.Fill(0);
    auto invoked = (*invocation)->Invoke();
    EXPECT_TRUE(invoked) << invoked.Error().Message();
    return std::set<uint16_t>{outputs[0].Uniform(), outputs[1].Uniform()};
  };

  EXPECT_EQ(run(kTwo), (std::set<uint16_t>{kFour, kSix}));
  EXPECT_EQ(run(kThree), (std::set<uint16_t>{kNine, kTwelve}));

  // Releasing drops the compiled model and its request; the next use imports
  // again and binds the same buffers without a new Attach.
  ASSERT_TRUE((*invocation)->TryReleaseImported());
  EXPECT_FALSE((*invocation)->IsImported());
  EXPECT_EQ(run(kTwo), (std::set<uint16_t>{kFour, kSix}));
  EXPECT_TRUE((*invocation)->IsImported());
}

}  // namespace
