#ifdef AURORA_ENABLE_OPENXR
#include "xr.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d12.h>

#define XR_USE_GRAPHICS_API_D3D12
#define XR_USE_PLATFORM_WIN32
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

#include "../internal.hpp"
#include "../webgpu/gpu.hpp"
#include "xr_dawn_interop.hpp"
#include <dawn/native/D3D12Backend.h>

namespace aurora::xr {
static Module Log("aurora::xr");

namespace {
struct EyeSwapchain {
  XrSwapchain handle = XR_NULL_HANDLE;
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<ID3D12Resource*> xrImages;        // runtime-owned swapchain images; copy destinations
  Microsoft::WRL::ComPtr<ID3D12Resource> ownRT; // our shared RT: Dawn renders here, copy source
  void* ownRTMem = nullptr;                     // WGPUSharedTextureMemory aliasing ownRT
  wgpu::Texture ownRTTex;
  wgpu::TextureView ownRTView;
};

struct XrState {
  bool triedInit = false;
  bool active = false;
  XrInstance instance = XR_NULL_HANDLE;
  XrSystemId systemId = XR_NULL_SYSTEM_ID;
  XrGraphicsRequirementsD3D12KHR gfxRequirements{XR_TYPE_GRAPHICS_REQUIREMENTS_D3D12_KHR};
  PFN_xrGetD3D12GraphicsRequirementsKHR pfnGetD3D12Requirements = nullptr;
  Microsoft::WRL::ComPtr<ID3D12Device> d3d12Device;
  Microsoft::WRL::ComPtr<ID3D12CommandQueue> d3d12Queue;
  XrSession session = XR_NULL_HANDLE;
  XrSpace appSpace = XR_NULL_HANDLE;
  std::vector<XrViewConfigurationView> viewConfigs;
  std::array<EyeSwapchain, 2> eyes;
  int64_t swapchainFormat = 0;
  XrSessionState sessionState = XR_SESSION_STATE_UNKNOWN;
  bool sessionRunning = false;
  bool firstFrameLogged = false;
  // Native D3D12 command infra for the RT -> XR-image copy (runs on Dawn's shared queue).
  Microsoft::WRL::ComPtr<ID3D12CommandAllocator> copyAlloc;
  Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> copyList;
  Microsoft::WRL::ComPtr<ID3D12Fence> copyFence;
  uint64_t copyFenceValue = 0;
  HANDLE copyFenceEvent = nullptr;
};
XrState g;

bool xr_check(XrResult r, const char* what) {
  if (XR_SUCCEEDED(r)) {
    return true;
  }
  char buf[XR_MAX_RESULT_STRING_SIZE] = {};
  if (g.instance != XR_NULL_HANDLE) {
    xrResultToString(g.instance, r, buf);
  } else {
    std::snprintf(buf, sizeof(buf), "%d", static_cast<int>(r));
  }
  Log.error("OpenXR call failed ({}): {}", what, buf);
  return false;
}

bool create_swapchains() {
  constexpr int64_t kDxgiBGRA8Unorm = 87; // DXGI_FORMAT_B8G8R8A8_UNORM, matches Aurora's present source
  uint32_t fmtCount = 0;
  if (!xr_check(xrEnumerateSwapchainFormats(g.session, 0, &fmtCount, nullptr), "xrEnumerateSwapchainFormats(count)")) {
    return false;
  }
  std::vector<int64_t> formats(fmtCount);
  if (!xr_check(xrEnumerateSwapchainFormats(g.session, fmtCount, &fmtCount, formats.data()),
                "xrEnumerateSwapchainFormats")) {
    return false;
  }
  g.swapchainFormat = formats.empty() ? kDxgiBGRA8Unorm : formats.front();
  for (int64_t f : formats) {
    if (f == kDxgiBGRA8Unorm) {
      g.swapchainFormat = f;
      break;
    }
  }
  if (g.swapchainFormat != kDxgiBGRA8Unorm) {
    Log.warn("OpenXR: BGRA8Unorm swapchain format unavailable; using {} (blit may need a format fix later)",
             g.swapchainFormat);
  }

  const uint32_t eyeCount = g.viewConfigs.size() >= 2 ? 2u : static_cast<uint32_t>(g.viewConfigs.size());
  for (uint32_t eye = 0; eye < eyeCount; ++eye) {
    auto& sc = g.eyes[eye];
    sc.width = g.viewConfigs[eye].recommendedImageRectWidth;
    sc.height = g.viewConfigs[eye].recommendedImageRectHeight;

    XrSwapchainCreateInfo ci{XR_TYPE_SWAPCHAIN_CREATE_INFO};
    ci.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT;
    ci.format = g.swapchainFormat;
    ci.sampleCount = 1;
    ci.width = sc.width;
    ci.height = sc.height;
    ci.faceCount = 1;
    ci.arraySize = 1;
    ci.mipCount = 1;
    if (!xr_check(xrCreateSwapchain(g.session, &ci, &sc.handle), "xrCreateSwapchain")) {
      return false;
    }

    uint32_t imgCount = 0;
    if (!xr_check(xrEnumerateSwapchainImages(sc.handle, 0, &imgCount, nullptr), "xrEnumerateSwapchainImages(count)")) {
      return false;
    }
    std::vector<XrSwapchainImageD3D12KHR> images(imgCount, {XR_TYPE_SWAPCHAIN_IMAGE_D3D12_KHR});
    if (!xr_check(xrEnumerateSwapchainImages(sc.handle, imgCount, &imgCount,
                                             reinterpret_cast<XrSwapchainImageBaseHeader*>(images.data())),
                  "xrEnumerateSwapchainImages")) {
      return false;
    }

    sc.xrImages.reserve(imgCount);
    for (uint32_t i = 0; i < imgCount; ++i) {
      sc.xrImages.push_back(images[i].texture); // runtime-owned; native CopyResource destination
    }

    // VDXR's XR swapchain images are not shareable (CreateSharedHandle -> E_INVALIDARG), so we
    // render into our OWN shared RT (importable into Dawn) and CopyResource it into the XR image
    // each frame.
    D3D12_HEAP_PROPERTIES heapProps{};
    heapProps.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = sc.width;
    rd.Height = sc.height;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
    HRESULT hr = g.d3d12Device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_SHARED, &rd,
                                                        D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&sc.ownRT));
    if (FAILED(hr)) {
      Log.error("OpenXR: CreateCommittedResource (eye {} RT) failed (hr {:#010x})", eye, static_cast<uint32_t>(hr));
      return false;
    }
    HANDLE sharedHandle = nullptr;
    hr = g.d3d12Device->CreateSharedHandle(sc.ownRT.Get(), nullptr, GENERIC_ALL, nullptr, &sharedHandle);
    if (FAILED(hr) || sharedHandle == nullptr) {
      Log.error("OpenXR: CreateSharedHandle (eye {} RT) failed (hr {:#010x})", eye, static_cast<uint32_t>(hr));
      return false;
    }
    void* mem = nullptr;
    void* tex = nullptr;
    const bool ok = dawn_import_shared_handle(webgpu::g_device.Get(), sharedHandle, sc.width, sc.height,
                                              static_cast<uint32_t>(wgpu::TextureFormat::BGRA8Unorm), &mem, &tex);
    CloseHandle(sharedHandle); // Dawn holds its own reference after import
    if (!ok) {
      Log.error("OpenXR: failed to import eye {} shared RT into Dawn", eye);
      return false;
    }
    sc.ownRTMem = mem;
    sc.ownRTTex = wgpu::Texture::Acquire(static_cast<WGPUTexture>(tex));
    sc.ownRTView = sc.ownRTTex.CreateView();
    Log.info("OpenXR eye {} ready: {}x{}, {} XR images, own shared RT imported into Dawn", eye, sc.width, sc.height,
             imgCount);
  }
  return true;
}

void poll_events() {
  XrEventDataBuffer ev{XR_TYPE_EVENT_DATA_BUFFER};
  while (xrPollEvent(g.instance, &ev) == XR_SUCCESS) {
    if (ev.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
      const auto* ssc = reinterpret_cast<const XrEventDataSessionStateChanged*>(&ev);
      g.sessionState = ssc->state;
      if (ssc->state == XR_SESSION_STATE_READY) {
        XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
        bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
        if (xr_check(xrBeginSession(g.session, &bi), "xrBeginSession")) {
          g.sessionRunning = true;
          Log.info("OpenXR session READY -> began session");
        }
      } else if (ssc->state == XR_SESSION_STATE_STOPPING) {
        xrEndSession(g.session);
        g.sessionRunning = false;
        Log.info("OpenXR session STOPPING -> ended session");
      }
    }
    ev = {XR_TYPE_EVENT_DATA_BUFFER};
  }
}

// Dawn copies the current game frame (present_source) into each eye's own shared RT,
// reusing Aurora's fullscreen-triangle copy pipeline. Mono: same source into both eyes.
void render_eyes() {
  const webgpu::TextureWithSampler& src = webgpu::present_source();
  const wgpu::BindGroup bindGroup = webgpu::create_copy_bind_group(src);
  for (auto& sc : g.eyes) {
    dawn_begin_access(sc.ownRTMem, sc.ownRTTex.Get());
  }
  wgpu::CommandEncoderDescriptor encDesc{};
  wgpu::CommandEncoder encoder = webgpu::g_device.CreateCommandEncoder(&encDesc);
  for (auto& sc : g.eyes) {
    wgpu::RenderPassColorAttachment att{};
    att.view = sc.ownRTView;
    att.loadOp = wgpu::LoadOp::Clear;
    att.storeOp = wgpu::StoreOp::Store;
    att.clearValue = wgpu::Color{0.0, 0.0, 0.0, 1.0};
    wgpu::RenderPassDescriptor rp{};
    rp.colorAttachmentCount = 1;
    rp.colorAttachments = &att;
    wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rp);
    pass.SetPipeline(webgpu::g_CopyPipeline);
    pass.SetBindGroup(0, bindGroup, 0, nullptr);
    pass.SetViewport(0.f, 0.f, static_cast<float>(sc.width), static_cast<float>(sc.height), 0.f, 1.f);
    pass.Draw(3);
    pass.End();
  }
  wgpu::CommandBuffer cb = encoder.Finish();
  webgpu::g_queue.Submit(1, &cb);
  for (auto& sc : g.eyes) {
    dawn_end_access(sc.ownRTMem, sc.ownRTTex.Get());
  }
}

// Acquire the eye's XR image, native-copy our RT into it on the shared queue, release.
bool copy_eye(uint32_t eye) {
  auto& sc = g.eyes[eye];
  uint32_t imgIdx = 0;
  XrSwapchainImageAcquireInfo acq{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
  if (!xr_check(xrAcquireSwapchainImage(sc.handle, &acq, &imgIdx), "xrAcquireSwapchainImage")) {
    return false;
  }
  XrSwapchainImageWaitInfo waitInfo{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
  waitInfo.timeout = XR_INFINITE_DURATION;
  if (!xr_check(xrWaitSwapchainImage(sc.handle, &waitInfo), "xrWaitSwapchainImage")) {
    return false;
  }

  ID3D12Resource* dst = sc.xrImages[imgIdx];
  g.copyAlloc->Reset();
  g.copyList->Reset(g.copyAlloc.Get(), nullptr);
  D3D12_RESOURCE_BARRIER toCopy{};
  toCopy.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  toCopy.Transition.pResource = dst;
  toCopy.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  toCopy.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
  toCopy.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
  g.copyList->ResourceBarrier(1, &toCopy);
  g.copyList->CopyResource(dst, sc.ownRT.Get());
  D3D12_RESOURCE_BARRIER toRt = toCopy;
  toRt.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
  toRt.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
  g.copyList->ResourceBarrier(1, &toRt);
  g.copyList->Close();
  ID3D12CommandList* lists[] = {g.copyList.Get()};
  g.d3d12Queue->ExecuteCommandLists(1, lists);

  // Wait for the copy so we can safely reuse the single allocator/list next eye/frame.
  const uint64_t fenceVal = ++g.copyFenceValue;
  g.d3d12Queue->Signal(g.copyFence.Get(), fenceVal);
  if (g.copyFence->GetCompletedValue() < fenceVal) {
    g.copyFence->SetEventOnCompletion(fenceVal, g.copyFenceEvent);
    WaitForSingleObject(g.copyFenceEvent, INFINITE);
  }

  XrSwapchainImageReleaseInfo rel{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
  return xr_check(xrReleaseSwapchainImage(sc.handle, &rel), "xrReleaseSwapchainImage");
}
} // namespace

bool is_enabled() noexcept {
  // Gated behind an env var for the spike so normal launches are unaffected.
  static const bool enabled = [] {
    const char* v = std::getenv("AURORA_OPENXR");
    return v != nullptr && v[0] == '1';
  }();
  return enabled;
}

bool initialize() noexcept {
  if (g.triedInit) {
    return g.active;
  }
  g.triedInit = true;
  if (!is_enabled()) {
    return false;
  }

  // 1. Require the D3D12 graphics-binding extension.
  uint32_t extCount = 0;
  if (!xr_check(xrEnumerateInstanceExtensionProperties(nullptr, 0, &extCount, nullptr),
                "xrEnumerateInstanceExtensionProperties(count)")) {
    return false;
  }
  std::vector<XrExtensionProperties> exts(extCount, {XR_TYPE_EXTENSION_PROPERTIES});
  if (!xr_check(xrEnumerateInstanceExtensionProperties(nullptr, extCount, &extCount, exts.data()),
                "xrEnumerateInstanceExtensionProperties")) {
    return false;
  }
  bool haveD3D12 = false;
  for (const auto& e : exts) {
    if (std::string_view(e.extensionName) == XR_KHR_D3D12_ENABLE_EXTENSION_NAME) {
      haveD3D12 = true;
      break;
    }
  }
  if (!haveD3D12) {
    Log.error("Active OpenXR runtime does not advertise {}", XR_KHR_D3D12_ENABLE_EXTENSION_NAME);
    return false;
  }

  // 2. Create the instance with the D3D12 extension enabled.
  const char* enabledExts[] = {XR_KHR_D3D12_ENABLE_EXTENSION_NAME};
  XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
  std::strncpy(ci.applicationInfo.applicationName, "Dusklight VR", XR_MAX_APPLICATION_NAME_SIZE - 1);
  ci.applicationInfo.apiVersion = XR_API_VERSION_1_0;
  ci.enabledExtensionCount = 1;
  ci.enabledExtensionNames = enabledExts;
  if (!xr_check(xrCreateInstance(&ci, &g.instance), "xrCreateInstance")) {
    return false;
  }

  XrInstanceProperties props{XR_TYPE_INSTANCE_PROPERTIES};
  if (XR_SUCCEEDED(xrGetInstanceProperties(g.instance, &props))) {
    Log.info("OpenXR runtime: {} (runtime version {}.{}.{})", props.runtimeName,
             XR_VERSION_MAJOR(props.runtimeVersion), XR_VERSION_MINOR(props.runtimeVersion),
             XR_VERSION_PATCH(props.runtimeVersion));
  }

  // 3. Acquire the HMD system.
  XrSystemGetInfo sysInfo{XR_TYPE_SYSTEM_GET_INFO};
  sysInfo.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
  if (!xr_check(xrGetSystem(g.instance, &sysInfo, &g.systemId), "xrGetSystem")) {
    shutdown();
    return false;
  }
  XrSystemProperties sysProps{XR_TYPE_SYSTEM_PROPERTIES};
  if (XR_SUCCEEDED(xrGetSystemProperties(g.instance, g.systemId, &sysProps))) {
    Log.info("OpenXR system: {} (max swapchain {}x{}, {} views)", sysProps.systemName,
             sysProps.graphicsProperties.maxSwapchainImageWidth,
             sysProps.graphicsProperties.maxSwapchainImageHeight,
             sysProps.graphicsProperties.maxLayerCount);
  }

  // 4. Query D3D12 graphics requirements: the adapter LUID Dawn must match, plus
  //    the minimum feature level.
  if (!xr_check(xrGetInstanceProcAddr(g.instance, "xrGetD3D12GraphicsRequirementsKHR",
                                      reinterpret_cast<PFN_xrVoidFunction*>(&g.pfnGetD3D12Requirements)),
                "xrGetInstanceProcAddr(xrGetD3D12GraphicsRequirementsKHR)")) {
    shutdown();
    return false;
  }
  if (!xr_check(g.pfnGetD3D12Requirements(g.instance, g.systemId, &g.gfxRequirements),
                "xrGetD3D12GraphicsRequirementsKHR")) {
    shutdown();
    return false;
  }
  Log.info("OpenXR D3D12 requirement: adapter LUID {:#010x}:{:#010x}, min feature level {:#x}",
           static_cast<uint32_t>(g.gfxRequirements.adapterLuid.HighPart),
           static_cast<uint32_t>(g.gfxRequirements.adapterLuid.LowPart),
           static_cast<uint32_t>(g.gfxRequirements.minFeatureLevel));

  // 5. Share Dawn's native D3D12 device + queue with OpenXR.
  if (!webgpu::g_device) {
    Log.error("OpenXR: Dawn device unavailable");
    shutdown();
    return false;
  }
  g.d3d12Device = dawn::native::d3d12::GetD3D12Device(webgpu::g_device.Get());
  g.d3d12Queue = dawn::native::d3d12::GetD3D12CommandQueue(webgpu::g_device.Get());
  if (!g.d3d12Device || !g.d3d12Queue) {
    Log.error("OpenXR: failed to obtain native D3D12 device/queue from Dawn");
    shutdown();
    return false;
  }
  const LUID devLuid = g.d3d12Device->GetAdapterLuid();
  if (devLuid.HighPart != g.gfxRequirements.adapterLuid.HighPart ||
      devLuid.LowPart != g.gfxRequirements.adapterLuid.LowPart) {
    Log.warn("Dawn device LUID {:#010x}:{:#010x} does NOT match OpenXR requirement; multi-GPU may need adapter forcing",
             static_cast<uint32_t>(devLuid.HighPart), static_cast<uint32_t>(devLuid.LowPart));
  } else {
    Log.info("Dawn device adapter matches OpenXR-required LUID");
  }

  // 6. Enumerate the primary stereo view configuration (recommended per-eye size).
  uint32_t viewCount = 0;
  if (!xr_check(xrEnumerateViewConfigurationViews(g.instance, g.systemId,
                                                  XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0, &viewCount, nullptr),
                "xrEnumerateViewConfigurationViews(count)")) {
    shutdown();
    return false;
  }
  g.viewConfigs.assign(viewCount, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
  if (!xr_check(xrEnumerateViewConfigurationViews(g.instance, g.systemId,
                                                  XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, viewCount, &viewCount,
                                                  g.viewConfigs.data()),
                "xrEnumerateViewConfigurationViews")) {
    shutdown();
    return false;
  }
  if (!g.viewConfigs.empty()) {
    Log.info("OpenXR stereo: {} views, recommended per-eye {}x{} (max {}x{}), {} sample(s)", viewCount,
             g.viewConfigs[0].recommendedImageRectWidth, g.viewConfigs[0].recommendedImageRectHeight,
             g.viewConfigs[0].maxImageRectWidth, g.viewConfigs[0].maxImageRectHeight,
             g.viewConfigs[0].recommendedSwapchainSampleCount);
  }

  // 7. Create the session, sharing Dawn's D3D12 device + queue.
  XrGraphicsBindingD3D12KHR binding{XR_TYPE_GRAPHICS_BINDING_D3D12_KHR};
  binding.device = g.d3d12Device.Get();
  binding.queue = g.d3d12Queue.Get();
  XrSessionCreateInfo sessionInfo{XR_TYPE_SESSION_CREATE_INFO};
  sessionInfo.next = &binding;
  sessionInfo.systemId = g.systemId;
  if (!xr_check(xrCreateSession(g.instance, &sessionInfo, &g.session), "xrCreateSession")) {
    shutdown();
    return false;
  }

  // 8. Reference space (LOCAL: origin recentered at app start, +Y up, -Z forward).
  XrReferenceSpaceCreateInfo spaceInfo{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
  spaceInfo.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
  spaceInfo.poseInReferenceSpace.orientation.w = 1.0f;
  if (!xr_check(xrCreateReferenceSpace(g.session, &spaceInfo, &g.appSpace), "xrCreateReferenceSpace")) {
    shutdown();
    return false;
  }

  // 9. Create per-eye swapchains, our shared RTs, and wrap them into Dawn.
  if (!create_swapchains()) {
    shutdown();
    return false;
  }

  // 10. Native D3D12 command infra for the RT -> XR-image copy (runs on Dawn's shared queue).
  if (FAILED(g.d3d12Device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.copyAlloc))) ||
      FAILED(g.d3d12Device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.copyAlloc.Get(), nullptr,
                                              IID_PPV_ARGS(&g.copyList))) ||
      FAILED(g.d3d12Device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.copyFence)))) {
    Log.error("OpenXR: failed to create D3D12 copy command infrastructure");
    shutdown();
    return false;
  }
  g.copyList->Close();
  g.copyFenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);

  g.active = true;
  Log.info("OpenXR session + reference space + swapchains created (sharing Dawn D3D12 device/queue).");
  return true;
}

void shutdown() noexcept {
  if (g.sessionRunning && g.session != XR_NULL_HANDLE) {
    xrEndSession(g.session);
    g.sessionRunning = false;
  }
  g.copyList.Reset();
  g.copyAlloc.Reset();
  g.copyFence.Reset();
  if (g.copyFenceEvent != nullptr) {
    CloseHandle(g.copyFenceEvent);
    g.copyFenceEvent = nullptr;
  }
  if (g.appSpace != XR_NULL_HANDLE) {
    xrDestroySpace(g.appSpace);
    g.appSpace = XR_NULL_HANDLE;
  }
  for (auto& sc : g.eyes) {
    sc.ownRTView = {};
    sc.ownRTTex = {};
    if (sc.ownRTMem != nullptr) {
      dawn_release(sc.ownRTMem, nullptr);
      sc.ownRTMem = nullptr;
    }
    sc.ownRT.Reset();
    sc.xrImages.clear();
    if (sc.handle != XR_NULL_HANDLE) {
      xrDestroySwapchain(sc.handle);
      sc.handle = XR_NULL_HANDLE;
    }
  }
  if (g.session != XR_NULL_HANDLE) {
    xrDestroySession(g.session);
    g.session = XR_NULL_HANDLE;
  }
  g.d3d12Queue.Reset();
  g.d3d12Device.Reset();
  if (g.instance != XR_NULL_HANDLE) {
    xrDestroyInstance(g.instance);
    g.instance = XR_NULL_HANDLE;
  }
  g.systemId = XR_NULL_SYSTEM_ID;
  g.active = false;
}

void submit_frame() noexcept {
  if (!g.active) {
    return;
  }
  poll_events();
  if (!g.sessionRunning) {
    return;
  }

  XrFrameWaitInfo waitInfo{XR_TYPE_FRAME_WAIT_INFO};
  XrFrameState frameState{XR_TYPE_FRAME_STATE};
  if (!xr_check(xrWaitFrame(g.session, &waitInfo, &frameState), "xrWaitFrame")) {
    return;
  }
  XrFrameBeginInfo beginInfo{XR_TYPE_FRAME_BEGIN_INFO};
  if (!xr_check(xrBeginFrame(g.session, &beginInfo), "xrBeginFrame")) {
    return;
  }

  std::array<XrCompositionLayerProjectionView, 2> projViews{};
  XrCompositionLayerProjection layer{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
  bool rendered = false;

  if (frameState.shouldRender) {
    XrViewState viewState{XR_TYPE_VIEW_STATE};
    std::array<XrView, 2> views{};
    views[0].type = XR_TYPE_VIEW;
    views[1].type = XR_TYPE_VIEW;
    uint32_t viewCountOut = 0;
    XrViewLocateInfo locInfo{XR_TYPE_VIEW_LOCATE_INFO};
    locInfo.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
    locInfo.displayTime = frameState.predictedDisplayTime;
    locInfo.space = g.appSpace;
    if (xr_check(xrLocateViews(g.session, &locInfo, &viewState, 2, &viewCountOut, views.data()), "xrLocateViews")) {
      render_eyes();
      bool copied = true;
      for (uint32_t eye = 0; eye < 2; ++eye) {
        copied = copy_eye(eye) && copied;
        projViews[eye].type = XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW;
        projViews[eye].pose = views[eye].pose;
        projViews[eye].fov = views[eye].fov;
        projViews[eye].subImage.swapchain = g.eyes[eye].handle;
        projViews[eye].subImage.imageRect.offset = {0, 0};
        projViews[eye].subImage.imageRect.extent = {static_cast<int32_t>(g.eyes[eye].width),
                                                    static_cast<int32_t>(g.eyes[eye].height)};
        projViews[eye].subImage.imageArrayIndex = 0;
      }
      rendered = copied;
    }
  }

  XrFrameEndInfo endInfo{XR_TYPE_FRAME_END_INFO};
  endInfo.displayTime = frameState.predictedDisplayTime;
  endInfo.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
  const XrCompositionLayerBaseHeader* layers[1] = {nullptr};
  if (rendered) {
    layer.space = g.appSpace;
    layer.viewCount = 2;
    layer.views = projViews.data();
    layers[0] = reinterpret_cast<const XrCompositionLayerBaseHeader*>(&layer);
    endInfo.layerCount = 1;
    endInfo.layers = layers;
  }
  xr_check(xrEndFrame(g.session, &endInfo), "xrEndFrame");

  if (!g.firstFrameLogged) {
    g.firstFrameLogged = true;
    Log.info("OpenXR: submitted first frame (shouldRender={}, rendered={})",
             static_cast<bool>(frameState.shouldRender), rendered);
  }
}

} // namespace aurora::xr
#endif
