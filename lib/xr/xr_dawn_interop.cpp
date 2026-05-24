#ifdef AURORA_ENABLE_OPENXR
#include "xr_dawn_interop.hpp"

// This TU is the ONLY place that includes Dawn's *superset* C header (which has the
// SharedTextureMemory API). It must never see the portable <webgpu/webgpu_cpp.h> that
// the rest of Aurora uses, hence the void* interface in the header.
#include <dawn/webgpu.h>

namespace aurora::xr {

bool dawn_import_shared_handle(void* wgpuDevice, void* sharedHandle, uint32_t width, uint32_t height,
                               uint32_t wgpuTextureFormat, void** outSharedMem, void** outTexture) {
  auto* device = static_cast<WGPUDevice>(wgpuDevice);

  WGPUSharedTextureMemoryDXGISharedHandleDescriptor handleDesc{};
  handleDesc.chain.sType = WGPUSType_SharedTextureMemoryDXGISharedHandleDescriptor;
  handleDesc.handle = sharedHandle;
  handleDesc.useKeyedMutex = false;

  WGPUSharedTextureMemoryDescriptor memDesc{};
  memDesc.nextInChain = &handleDesc.chain;
  WGPUSharedTextureMemory mem = wgpuDeviceImportSharedTextureMemory(device, &memDesc);
  if (mem == nullptr) {
    return false;
  }

  WGPUTextureDescriptor td{};
  td.usage = WGPUTextureUsage_RenderAttachment;
  td.dimension = WGPUTextureDimension_2D;
  td.size = WGPUExtent3D{width, height, 1};
  td.format = static_cast<WGPUTextureFormat>(wgpuTextureFormat);
  td.mipLevelCount = 1;
  td.sampleCount = 1;
  WGPUTexture tex = wgpuSharedTextureMemoryCreateTexture(mem, &td);
  if (tex == nullptr) {
    wgpuSharedTextureMemoryRelease(mem);
    return false;
  }

  *outSharedMem = mem;
  *outTexture = tex;
  return true;
}

bool dawn_begin_access(void* sharedMem, void* texture) {
  // Tell Dawn this is a swapchain image; the OpenXR runtime owns cross-frame
  // synchronization (xrWaitSwapchainImage / xrReleaseSwapchainImage on the shared queue),
  // so we provide no explicit fences.
  WGPUSharedTextureMemoryD3DSwapchainBeginState swapState{};
  swapState.chain.sType = WGPUSType_SharedTextureMemoryD3DSwapchainBeginState;
  swapState.isSwapchain = true;

  WGPUSharedTextureMemoryBeginAccessDescriptor desc{};
  desc.nextInChain = &swapState.chain;
  desc.initialized = true;
  desc.concurrentRead = false;
  desc.fenceCount = 0;
  const WGPUStatus status = wgpuSharedTextureMemoryBeginAccess(
      static_cast<WGPUSharedTextureMemory>(sharedMem), static_cast<WGPUTexture>(texture), &desc);
  return status == WGPUStatus_Success;
}

bool dawn_end_access(void* sharedMem, void* texture) {
  WGPUSharedTextureMemoryEndAccessState state{};
  const WGPUStatus status = wgpuSharedTextureMemoryEndAccess(
      static_cast<WGPUSharedTextureMemory>(sharedMem), static_cast<WGPUTexture>(texture), &state);
  wgpuSharedTextureMemoryEndAccessStateFreeMembers(state);
  return status == WGPUStatus_Success;
}

void dawn_release(void* sharedMem, void* texture) {
  if (texture != nullptr) {
    wgpuTextureRelease(static_cast<WGPUTexture>(texture));
  }
  if (sharedMem != nullptr) {
    wgpuSharedTextureMemoryRelease(static_cast<WGPUSharedTextureMemory>(sharedMem));
  }
}

} // namespace aurora::xr
#endif
