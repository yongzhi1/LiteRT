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

#ifndef ODML_LITERT_LITERT_VENDORS_OPENVINO_DISPATCH_OPENVINO_SHARED_CORE_H_
#define ODML_LITERT_LITERT_VENDORS_OPENVINO_DISPATCH_OPENVINO_SHARED_CORE_H_

#include <memory>
#include <mutex>  // NOLINT
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/cc/litert_expected.h"
#include "litert/vendors/intel_openvino/dispatch/ov_c.h"

class OpenVINOSharedCore {
 public:
  OpenVINOSharedCore(const OpenVINOSharedCore&) = delete;
  OpenVINOSharedCore(OpenVINOSharedCore&&) = delete;
  OpenVINOSharedCore& operator=(const OpenVINOSharedCore&) = delete;
  OpenVINOSharedCore& operator=(OpenVINOSharedCore&&) = delete;

  static OpenVINOSharedCore* GetInstance();

  // The shared core, or null if OpenVINO failed to create one.
  litert::openvino::OvCorePtr getCore() const { return core_; }

  void SetDevice(const std::string device) {
    absl::MutexLock lock(&state_mutex_);
    device_ = device;
    remote_context_.reset();
  }
  std::string GetDevice() {
    absl::MutexLock lock(&state_mutex_);
    return device_;
  }

  litert::Expected<litert::openvino::OvRemoteContextPtr> GetRemoteContext() {
    absl::MutexLock lock(&state_mutex_);
    if (!remote_context_) {
      ov_remote_context_t* context = nullptr;
      const ov_status_e status =
          ov_core_get_default_context(core_.get(), device_.c_str(), &context);
      if (status != OK) {
        return litert::openvino::OvError(status,
                                         "Failed to get the remote context");
      }
      remote_context_ = litert::openvino::AdoptOvRemoteContext(context);
    }
    return remote_context_;
  }

  // Returns the list of OpenVINO devices the core reports.  Queried lazily
  // on first call and cached for
  // the lifetime of the process (the set of installed devices does not
  // change at runtime).  Thread-safe.  Returns an empty vector if the
  // underlying query fails.
  const std::vector<std::string>& GetAvailableDevices();

 private:
  OpenVINOSharedCore();
  ~OpenVINOSharedCore() = default;

  litert::openvino::OvCorePtr core_;
  // Guards device_ and remote_context_.
  absl::Mutex state_mutex_;
  std::string device_ ABSL_GUARDED_BY(state_mutex_) = "NPU";  // Default device
  litert::openvino::OvRemoteContextPtr remote_context_
      ABSL_GUARDED_BY(state_mutex_);
  std::once_flag available_devices_once_;
  std::vector<std::string> available_devices_;
};

#endif  // ODML_LITERT_LITERT_VENDORS_OPENVINO_DISPATCH_OPENVINO_SHARED_CORE_H_
