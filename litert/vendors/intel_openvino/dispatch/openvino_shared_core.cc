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

#include "litert/vendors/intel_openvino//dispatch/openvino_shared_core.h"

#include <mutex>  // NOLINT
#include <string>
#include <vector>

#include "litert/vendors/intel_openvino/dispatch/ov_c.h"

OpenVINOSharedCore::OpenVINOSharedCore() {
  ov_core_t* core = nullptr;
  if (ov_core_create(&core) == OK) {
    core_ = litert::openvino::AdoptOvCore(core);
  }
}

// static
OpenVINOSharedCore* OpenVINOSharedCore::GetInstance() {
  static OpenVINOSharedCore* instance = new OpenVINOSharedCore();
  return instance;
}

const std::vector<std::string>& OpenVINOSharedCore::GetAvailableDevices() {
  std::call_once(available_devices_once_, [this]() {
    ov_available_devices_t devices = {nullptr, 0};
    if (!core_ || ov_core_get_available_devices(core_.get(), &devices) != OK) {
      return;
    }
    available_devices_.assign(devices.devices, devices.devices + devices.size);
    ov_available_devices_free(&devices);
  });
  return available_devices_;
}
