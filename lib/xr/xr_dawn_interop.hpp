#pragma once

#ifdef AURORA_ENABLE_OPENXR
#include <cstdint>

// This is a deliberate header firewall. SharedTextureMemory lives only in Dawn's
// *superset* webgpu header (`dawn/webgpu.h`), which conflicts with the *portable*
// `webgpu/webgpu_cpp.h` that the rest of Aurora (and the Dawn native headers)
// include. So all WGPU/D3D12 handles cross this boundary as opaque void*; the
// implementation TU includes only the superset C header. WGPU handles share one
// C ABI across both headers, so a WGPUTexture produced here is usable as a
// portable wgpu::Texture in the caller.

namespace aurora::xr {

// Import a DXGI shared NT handle (created from an OpenXR D3D12 swapchain image via
// ID3D12Device::CreateSharedHandle) as Dawn shared texture memory and a texture aliasing
// it. wgpuTextureFormat is the WGPUTextureFormat enum value (shared ABI). Returns true and
// fills outSharedMem (WGPUSharedTextureMemory) and outTexture (WGPUTexture) on success.
bool dawn_import_shared_handle(void* wgpuDevice, void* sharedHandle, uint32_t width, uint32_t height,
                               uint32_t wgpuTextureFormat, void** outSharedMem, void** outTexture);

// Bracket GPU access to a shared-memory texture. begin before recording commands that
// write the texture; end after submitting them.
bool dawn_begin_access(void* sharedMem, void* texture);
bool dawn_end_access(void* sharedMem, void* texture);

// Release the handles returned by dawn_import_d3d12.
void dawn_release(void* sharedMem, void* texture);

} // namespace aurora::xr

#endif
