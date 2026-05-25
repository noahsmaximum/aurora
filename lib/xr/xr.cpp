#ifdef AURORA_ENABLE_OPENXR
#include "xr.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

#include "../gfx/common.hpp"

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
  bool instanceReady = false; // XrInstance created (one-time; survives HMD hot-plug retries)
  bool active = false;        // full session ready (system + session + swapchains)
  bool hmdWaitLogged = false; // throttle the "waiting for HMD" log during retry
  int initRetryCountdown = 0; // frames until the next session-setup retry while not active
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
  // Ring-buffered across frames-in-flight so the copy never has to block the CPU: we only
  // wait on a slot's fence before REUSING it (kCopyRing frames later, already complete),
  // which restores CPU/GPU overlap. The OpenXR runtime GPU-syncs the released images on the
  // shared queue, and single-queue ordering keeps ownRT writes/reads serialized.
  static constexpr uint32_t kCopyRing = 3;
  std::array<Microsoft::WRL::ComPtr<ID3D12CommandAllocator>, kCopyRing> copyAlloc;
  std::array<Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList>, kCopyRing> copyList;
  std::array<uint64_t, kCopyRing> copyFenceValueAt{};
  uint32_t copyRing = 0;
  Microsoft::WRL::ComPtr<ID3D12Fence> copyFence;
  uint64_t copyFenceValue = 0;
  HANDLE copyFenceEvent = nullptr;

  // --- Stereo / 6DOF (render-twice) ---
  bool tunablesRead = false;
  bool stereoEnabled = false;     // AURORA_VR_STEREO=1 -> render the scene per-eye
  float gameUnitsPerMeter = 100.f; // AURORA_VR_SCALE (TP world scale is unknown; tune in headset)
  float ipdScale = 1.f;           // AURORA_VR_IPD_SCALE -> scales only the inter-eye separation
  bool skipShadows = true;        // AURORA_VR_SKIP_SHADOWS -> skip eye-independent shadow/prepass for eye 1
  float hudDisparity = 0.025f;    // AURORA_VR_HUD_DISPARITY -> per-eye NDC x shift (HUD depth)
  float hudScale = 1.f;           // AURORA_VR_HUD_SCALE -> uniform shrink of the 2D/HUD layer
  float hudOffsetY = 0.f;         // AURORA_VR_HUD_OFFSET_Y -> NDC vertical shift of the HUD (+ = up)
  float uiScale = 0.6f;           // AURORA_VR_UI_SCALE -> shrink the Dusklight UI overlay panel
  float uiDisparity = 0.04f;      // AURORA_VR_UI_DISPARITY -> per-eye NDC x shift (UI panel depth)
  // Per-frame XR state (between begin_frame and end_frame).
  bool frameBegun = false;        // xrBeginFrame issued; must be matched by xrEndFrame
  bool shouldRender = false;      // frameState.shouldRender
  bool accessOpen = false;        // dawn shared access begun on the eye RTs this frame
  XrTime predictedDisplayTime = 0;
  std::array<XrView, 2> views{};  // located this frame (pose + fov)
  bool stereoReady = false;       // stereoEnabled && views located with valid fov this frame
  int activeEye = -1;             // -1 = mono/center, 0/1 = eye currently being rendered
  // Per-eye transforms computed at begin_frame when stereoReady.
  std::array<Mat4x4<float>, 2> eyeView{}; // game view-space -> physical eye-space (E)
  std::array<float, 2> fovSx{}, fovOx{}, fovSy{}, fovOy{}; // off-axis frustum X/Y terms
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

// Record a fullscreen copy of the current present_source into one eye's shared RT
// on the supplied encoder (shared access must already be open). present_source must
// hold the desired image (mono frame, or the just-rendered eye frame) at call time.
void record_present_to_eye(const wgpu::CommandEncoder& enc, uint32_t eye) {
  auto& sc = g.eyes[eye];
  const webgpu::TextureWithSampler& src = webgpu::present_source();
  const wgpu::BindGroup bindGroup = webgpu::create_copy_bind_group(src);
  wgpu::RenderPassColorAttachment att{};
  att.view = sc.ownRTView;
  att.loadOp = wgpu::LoadOp::Clear;
  att.storeOp = wgpu::StoreOp::Store;
  att.clearValue = wgpu::Color{0.0, 0.0, 0.0, 1.0};
  wgpu::RenderPassDescriptor rp{};
  rp.colorAttachmentCount = 1;
  rp.colorAttachments = &att;
  wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
  pass.SetPipeline(webgpu::g_CopyPipeline);
  pass.SetBindGroup(0, bindGroup, 0, nullptr);
  pass.SetViewport(0.f, 0.f, static_cast<float>(sc.width), static_cast<float>(sc.height), 0.f, 1.f);
  pass.Draw(3);
  pass.End();
}

// Quaternion (XrQuaternionf, Hamilton, normalized) -> 3x3 rotation, row-major,
// acting on a column vector (v_rotated = R * v). r[row][col].
void quat_to_rotation(const XrQuaternionf& q, float r[3][3]) {
  const float x = q.x, y = q.y, z = q.z, w = q.w;
  r[0][0] = 1.f - 2.f * (y * y + z * z);
  r[0][1] = 2.f * (x * y - z * w);
  r[0][2] = 2.f * (x * z + y * w);
  r[1][0] = 2.f * (x * y + z * w);
  r[1][1] = 1.f - 2.f * (x * x + z * z);
  r[1][2] = 2.f * (y * z - x * w);
  r[2][0] = 2.f * (x * z - y * w);
  r[2][1] = 2.f * (y * z + x * w);
  r[2][2] = 1.f - 2.f * (x * x + y * y);
}

// From the per-eye located views, compute E (game view-space -> physical eye-space)
// and the off-axis frustum X/Y terms. Returns false if the fov is degenerate.
bool build_eye_xforms() {
  // Head centre (metres) so AURORA_VR_IPD_SCALE only rescales eye separation.
  const auto& p0 = g.views[0].pose.position;
  const auto& p1 = g.views[1].pose.position;
  const float cx = (p0.x + p1.x) * 0.5f;
  const float cy = (p0.y + p1.y) * 0.5f;
  const float cz = (p0.z + p1.z) * 0.5f;

  for (int eye = 0; eye < 2; ++eye) {
    const auto& fov = g.views[eye].fov;
    const float l = std::tan(fov.angleLeft);
    const float r = std::tan(fov.angleRight);
    const float u = std::tan(fov.angleUp);
    const float d = std::tan(fov.angleDown);
    const float w = r - l;
    const float h = u - d;
    if (std::abs(w) < 1e-6f || std::abs(h) < 1e-6f) {
      return false;
    }
    g.fovSx[eye] = 2.f / w;
    g.fovOx[eye] = (r + l) / w;
    g.fovSy[eye] = 2.f / h;
    g.fovOy[eye] = (u + d) / h;

    // Eye position in game units: scale the whole head, but scale the deviation
    // from the head centre (the half-IPD) additionally by ipdScale.
    const auto& pos = g.views[eye].pose.position;
    const float ax = (cx + (pos.x - cx) * g.ipdScale) * g.gameUnitsPerMeter;
    const float ay = (cy + (pos.y - cy) * g.ipdScale) * g.gameUnitsPerMeter;
    const float az = (cz + (pos.z - cz) * g.ipdScale) * g.gameUnitsPerMeter;

    float R[3][3];
    quat_to_rotation(g.views[eye].pose.orientation, R);
    // E = inverse(T(a) * R) = R^T then translate by -R^T * a.  Rt[i][j] = R[j][i].
    const float t0 = -(R[0][0] * ax + R[1][0] * ay + R[2][0] * az);
    const float t1 = -(R[0][1] * ax + R[1][1] * ay + R[2][1] * az);
    const float t2 = -(R[0][2] * ax + R[1][2] * ay + R[2][2] * az);
    Mat4x4<float>& E = g.eyeView[eye];
    E.m0 = Vec4<float>{R[0][0], R[1][0], R[2][0], t0};
    E.m1 = Vec4<float>{R[0][1], R[1][1], R[2][1], t1};
    E.m2 = Vec4<float>{R[0][2], R[1][2], R[2][2], t2};
    E.m3 = Vec4<float>{0.f, 0.f, 0.f, 1.f};
  }
  return true;
}

// Acquire both eyes' XR images, native-copy our RTs into them on the shared queue in one
// command list, and release. Non-blocking: we only wait on the ring slot being reused
// (kCopyRing frames old, already complete), so the CPU is free to run ahead while the GPU
// works -> restores the pipelining the per-frame fence stall used to kill.
bool copy_eyes() {
  uint32_t imgIdx[2] = {0, 0};
  for (uint32_t eye = 0; eye < 2; ++eye) {
    XrSwapchainImageAcquireInfo acq{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    if (!xr_check(xrAcquireSwapchainImage(g.eyes[eye].handle, &acq, &imgIdx[eye]), "xrAcquireSwapchainImage")) {
      return false;
    }
    XrSwapchainImageWaitInfo waitInfo{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    waitInfo.timeout = XR_INFINITE_DURATION;
    if (!xr_check(xrWaitSwapchainImage(g.eyes[eye].handle, &waitInfo), "xrWaitSwapchainImage")) {
      return false;
    }
  }

  const uint32_t slot = g.copyRing;
  g.copyRing = (slot + 1) % XrState::kCopyRing;
  // Only stalls if this slot's GPU work (kCopyRing frames ago) somehow hasn't finished.
  if (g.copyFence->GetCompletedValue() < g.copyFenceValueAt[slot]) {
    g.copyFence->SetEventOnCompletion(g.copyFenceValueAt[slot], g.copyFenceEvent);
    WaitForSingleObject(g.copyFenceEvent, INFINITE);
  }
  auto* alloc = g.copyAlloc[slot].Get();
  auto* list = g.copyList[slot].Get();
  alloc->Reset();
  list->Reset(alloc, nullptr);
  for (uint32_t eye = 0; eye < 2; ++eye) {
    ID3D12Resource* dst = g.eyes[eye].xrImages[imgIdx[eye]];
    D3D12_RESOURCE_BARRIER toCopy{};
    toCopy.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    toCopy.Transition.pResource = dst;
    toCopy.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    toCopy.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    toCopy.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    list->ResourceBarrier(1, &toCopy);
    list->CopyResource(dst, g.eyes[eye].ownRT.Get());
    D3D12_RESOURCE_BARRIER toRt = toCopy;
    toRt.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    toRt.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
    list->ResourceBarrier(1, &toRt);
  }
  list->Close();
  ID3D12CommandList* lists[] = {list};
  g.d3d12Queue->ExecuteCommandLists(1, lists);
  const uint64_t fenceVal = ++g.copyFenceValue;
  g.d3d12Queue->Signal(g.copyFence.Get(), fenceVal);
  g.copyFenceValueAt[slot] = fenceVal;

  bool ok = true;
  for (uint32_t eye = 0; eye < 2; ++eye) {
    XrSwapchainImageReleaseInfo rel{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    ok = xr_check(xrReleaseSwapchainImage(g.eyes[eye].handle, &rel), "xrReleaseSwapchainImage") && ok;
  }
  return ok;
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

int active_eye() noexcept { return g.activeEye; }
void set_active_eye(int eye) noexcept { g.activeEye = eye; }
bool stereo_active() noexcept { return g.stereoReady; }
bool frame_should_render() noexcept { return g.frameBegun && g.shouldRender; }

Mat4x4<float> eye_proj(int eye, const Mat4x4<float>& gameProj) noexcept {
  // Reuse the game's view->clip Z mapping (row m2) so depth matches the mono path;
  // replace X/Y with the headset's off-axis frustum, then compose the eye view (E).
  const float p4 = gameProj.m2[2];
  const float p5 = gameProj.m2[3];
  Mat4x4<float> P{};
  P.m0 = Vec4<float>{g.fovSx[eye], 0.f, g.fovOx[eye], 0.f};
  P.m1 = Vec4<float>{0.f, g.fovSy[eye], g.fovOy[eye], 0.f};
  P.m2 = Vec4<float>{0.f, 0.f, p4, p5};
  P.m3 = Vec4<float>{0.f, 0.f, -1.f, 0.f};
  // Stored matrix S maps v |-> S*v; aurora operator*(a,b) yields math b*a, so
  // (E * P) maps v |-> P*E*v == apply eye view then projection. clip = vec4(mv,1) * proj.
  return g.eyeView[eye] * P;
}

Mat4x4<float> hud_proj(int eye, const Mat4x4<float>& gameOrtho) noexcept {
  // clip = vec4(v,1) * proj, with clip[j] = dot(v, proj.m_j). For the 2D/HUD ortho layer:
  // scale X/Y by hudScale (shrink toward centre) and add a per-eye horizontal disparity to
  // the X row's w-term (clip.x += +/-d, since ortho clip.w == 1) so the flat layer fuses at
  // a comfortable depth instead of sitting on the near plane.
  const float s = g.hudScale;
  const float d = (eye == 0 ? 1.f : -1.f) * g.hudDisparity; // eye 0 = left -> converge in front
  const float oy = g.hudOffsetY;                            // NDC vertical shift (+ = up)
  Mat4x4<float> P = gameOrtho;
  P.m0 = Vec4<float>{gameOrtho.m0[0] * s, gameOrtho.m0[1] * s, gameOrtho.m0[2] * s, gameOrtho.m0[3] * s + d};
  P.m1 = Vec4<float>{gameOrtho.m1[0] * s, gameOrtho.m1[1] * s, gameOrtho.m1[2] * s, gameOrtho.m1[3] * s + oy};
  return P; // m2 (z), m3 (w) unchanged
}

namespace {
// Create the XrInstance (steps 1-2). One-time: the instance survives HMD hot-plug retries,
// so we only do this once and keep it alive even when no headset is connected yet.
bool ensure_instance() {
  if (g.instanceReady) {
    return true;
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
  g.instanceReady = true;
  return true;
}

// Tear down session-level resources (everything EXCEPT the XrInstance) so a failed or lost
// session can be retried later without recreating the instance.
void teardown_session() {
  if (g.sessionRunning && g.session != XR_NULL_HANDLE) {
    xrEndSession(g.session);
  }
  g.sessionRunning = false;
  for (auto& list : g.copyList) {
    list.Reset();
  }
  for (auto& alloc : g.copyAlloc) {
    alloc.Reset();
  }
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
  g.systemId = XR_NULL_SYSTEM_ID;
  g.sessionState = XR_SESSION_STATE_UNKNOWN;
  g.frameBegun = false;
  g.active = false;
}

// Acquire the HMD system + create session/swapchains/copy infra (steps 3-10). Retryable:
// when no headset is connected yet, xrGetSystem fails -> we return false WITHOUT tearing down
// the instance (and log only once), so begin_frame() can retry when an HMD connects later.
bool ensure_session() {
  if (g.active) {
    return true;
  }
  if (!g.instanceReady) {
    return false;
  }

  // 3. Acquire the HMD system. Unavailable until a headset connects -> quiet retry.
  XrSystemGetInfo sysInfo{XR_TYPE_SYSTEM_GET_INFO};
  sysInfo.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
  const XrResult sysRes = xrGetSystem(g.instance, &sysInfo, &g.systemId);
  if (XR_FAILED(sysRes)) {
    if (!g.hmdWaitLogged) {
      g.hmdWaitLogged = true;
      Log.info("OpenXR: no HMD available yet (xrGetSystem={}); will retry when a headset connects",
               static_cast<int>(sysRes));
    }
    return false;
  }
  g.hmdWaitLogged = false; // reset so a later disconnect/reconnect logs again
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
    teardown_session();
    return false;
  }
  if (!xr_check(g.pfnGetD3D12Requirements(g.instance, g.systemId, &g.gfxRequirements),
                "xrGetD3D12GraphicsRequirementsKHR")) {
    teardown_session();
    return false;
  }
  Log.info("OpenXR D3D12 requirement: adapter LUID {:#010x}:{:#010x}, min feature level {:#x}",
           static_cast<uint32_t>(g.gfxRequirements.adapterLuid.HighPart),
           static_cast<uint32_t>(g.gfxRequirements.adapterLuid.LowPart),
           static_cast<uint32_t>(g.gfxRequirements.minFeatureLevel));

  // 5. Share Dawn's native D3D12 device + queue with OpenXR.
  if (!webgpu::g_device) {
    Log.error("OpenXR: Dawn device unavailable");
    teardown_session();
    return false;
  }
  g.d3d12Device = dawn::native::d3d12::GetD3D12Device(webgpu::g_device.Get());
  g.d3d12Queue = dawn::native::d3d12::GetD3D12CommandQueue(webgpu::g_device.Get());
  if (!g.d3d12Device || !g.d3d12Queue) {
    Log.error("OpenXR: failed to obtain native D3D12 device/queue from Dawn");
    teardown_session();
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
    teardown_session();
    return false;
  }
  g.viewConfigs.assign(viewCount, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
  if (!xr_check(xrEnumerateViewConfigurationViews(g.instance, g.systemId,
                                                  XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, viewCount, &viewCount,
                                                  g.viewConfigs.data()),
                "xrEnumerateViewConfigurationViews")) {
    teardown_session();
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
    teardown_session();
    return false;
  }

  // 8. Reference space (LOCAL: origin recentered at app start, +Y up, -Z forward).
  XrReferenceSpaceCreateInfo spaceInfo{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
  spaceInfo.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
  spaceInfo.poseInReferenceSpace.orientation.w = 1.0f;
  if (!xr_check(xrCreateReferenceSpace(g.session, &spaceInfo, &g.appSpace), "xrCreateReferenceSpace")) {
    teardown_session();
    return false;
  }

  // 9. Create per-eye swapchains, our shared RTs, and wrap them into Dawn.
  if (!create_swapchains()) {
    teardown_session();
    return false;
  }

  // 10. Native D3D12 command infra for the RT -> XR-image copy (runs on Dawn's shared queue).
  //     Ring-buffered (kCopyRing deep) so the per-frame copy never blocks the CPU.
  bool copyInfraOk = SUCCEEDED(g.d3d12Device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.copyFence)));
  for (uint32_t i = 0; i < XrState::kCopyRing && copyInfraOk; ++i) {
    copyInfraOk = SUCCEEDED(g.d3d12Device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                                  IID_PPV_ARGS(&g.copyAlloc[i]))) &&
                  SUCCEEDED(g.d3d12Device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.copyAlloc[i].Get(),
                                                             nullptr, IID_PPV_ARGS(&g.copyList[i])));
    if (copyInfraOk) {
      g.copyList[i]->Close();
    }
  }
  if (!copyInfraOk) {
    Log.error("OpenXR: failed to create D3D12 copy command infrastructure");
    teardown_session();
    return false;
  }
  g.copyFenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  g.copyFenceValue = 0;
  g.copyFenceValueAt = {};
  g.copyRing = 0;

  g.active = true;
  Log.info("OpenXR session + reference space + swapchains created (sharing Dawn D3D12 device/queue).");
  return true;
}
} // namespace

bool initialize() noexcept {
  if (g.active) {
    return true;
  }
  if (!is_enabled()) {
    return false;
  }
  if (!ensure_instance()) {
    return false;
  }
  // No HMD connected yet is fine: begin_frame() retries session setup until one appears.
  return ensure_session();
}

void shutdown() noexcept {
  teardown_session();
  if (g.instance != XR_NULL_HANDLE) {
    xrDestroyInstance(g.instance);
    g.instance = XR_NULL_HANDLE;
  }
  g.instanceReady = false;
}

void begin_frame() noexcept {
  g.frameBegun = false;
  g.shouldRender = false;
  g.stereoReady = false;
  g.activeEye = -1;
  if (!g.active) {
    // The headset may be connected after launch: periodically retry session setup (cheap when
    // no HMD is present -- it bails at xrGetSystem). The instance is created once at startup.
    if (is_enabled() && g.instanceReady && --g.initRetryCountdown <= 0) {
      g.initRetryCountdown = 120; // ~1-2s between attempts
      ensure_session();
    }
    if (!g.active) {
      return;
    }
  }
  if (!g.tunablesRead) {
    g.tunablesRead = true;
    if (const char* v = std::getenv("AURORA_VR_STEREO")) {
      g.stereoEnabled = v[0] == '1';
    }
    if (const char* v = std::getenv("AURORA_VR_SCALE")) {
      const float f = static_cast<float>(std::atof(v));
      if (f > 0.f) {
        g.gameUnitsPerMeter = f;
      }
    }
    if (const char* v = std::getenv("AURORA_VR_IPD_SCALE")) {
      const float f = static_cast<float>(std::atof(v));
      if (f > 0.f) {
        g.ipdScale = f;
      }
    }
    if (const char* v = std::getenv("AURORA_VR_SKIP_SHADOWS")) {
      g.skipShadows = v[0] != '0';
    }
    if (const char* v = std::getenv("AURORA_VR_HUD_DISPARITY")) {
      g.hudDisparity = static_cast<float>(std::atof(v));
    }
    if (const char* v = std::getenv("AURORA_VR_HUD_SCALE")) {
      const float f = static_cast<float>(std::atof(v));
      if (f > 0.f) {
        g.hudScale = f;
      }
    }
    if (const char* v = std::getenv("AURORA_VR_HUD_OFFSET_Y")) {
      g.hudOffsetY = static_cast<float>(std::atof(v));
    }
    if (const char* v = std::getenv("AURORA_VR_UI_SCALE")) {
      const float f = static_cast<float>(std::atof(v));
      if (f > 0.f) {
        g.uiScale = f;
      }
    }
    if (const char* v = std::getenv("AURORA_VR_UI_DISPARITY")) {
      g.uiDisparity = static_cast<float>(std::atof(v));
    }
    Log.info("OpenXR stereo render-twice {} (SCALE={} units/m, IPD_SCALE={}, skipShadows={}, hudDisparity={}, "
             "hudScale={}, hudOffsetY={}, uiScale={}, uiDisparity={})",
             g.stereoEnabled ? "ENABLED" : "disabled (mono copy)", g.gameUnitsPerMeter, g.ipdScale, g.skipShadows,
             g.hudDisparity, g.hudScale, g.hudOffsetY, g.uiScale, g.uiDisparity);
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
  g.frameBegun = true;
  g.shouldRender = frameState.shouldRender != XR_FALSE;
  g.predictedDisplayTime = frameState.predictedDisplayTime;
  g.accessOpen = false;

  if (g.shouldRender) {
    XrViewState viewState{XR_TYPE_VIEW_STATE};
    g.views[0] = {XR_TYPE_VIEW};
    g.views[1] = {XR_TYPE_VIEW};
    uint32_t viewCountOut = 0;
    XrViewLocateInfo locInfo{XR_TYPE_VIEW_LOCATE_INFO};
    locInfo.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
    locInfo.displayTime = frameState.predictedDisplayTime;
    locInfo.space = g.appSpace;
    if (xr_check(xrLocateViews(g.session, &locInfo, &viewState, 2, &viewCountOut, g.views.data()), "xrLocateViews")) {
      const bool poseValid = (viewState.viewStateFlags & XR_VIEW_STATE_POSITION_VALID_BIT) != 0 &&
                             (viewState.viewStateFlags & XR_VIEW_STATE_ORIENTATION_VALID_BIT) != 0;
      if (g.stereoEnabled && poseValid && build_eye_xforms()) {
        g.stereoReady = true;
      }
    } else {
      g.shouldRender = false; // no views -> submit an empty frame at end_frame
    }
  }
}

// Stereo: render the retained gfx pass list once per eye into each eye RT.
void render_frame(wgpu::CommandEncoder& enc) noexcept {
  for (auto& sc : g.eyes) {
    dawn_begin_access(sc.ownRTMem, sc.ownRTTex.Get());
  }
  g.accessOpen = true;
  for (uint32_t eye = 0; eye < 2; ++eye) {
    g.activeEye = static_cast<int>(eye);
    // Eye 0 renders everything. For eye 1 we skip only the eye-INDEPENDENT passes
    // (shadow/prepass that began before the main camera scene); view-dependent offscreen
    // effects (bloom/water/dash, opened during/after the scene) still render per-eye.
    // Gated by AURORA_VR_SKIP_SHADOWS so it can be disabled if anything looks wrong.
    const bool skip = eye == 1 && g.skipShadows;
    gfx::render(enc, /*clearPasses=*/eye == 1, /*skipEyeIndependent=*/skip);
    record_present_to_eye(enc, eye);
  }
  g.activeEye = -1;
}

// Mono fallback: the caller already rendered the (mono) frame into present_source.
void blit_mono(const wgpu::CommandEncoder& enc) noexcept {
  for (auto& sc : g.eyes) {
    dawn_begin_access(sc.ownRTMem, sc.ownRTTex.Get());
  }
  g.accessOpen = true;
  record_present_to_eye(enc, 0);
  record_present_to_eye(enc, 1);
}

namespace {
// Premultiplied-alpha "over" composite (One, OneMinusSrcAlpha) used to draw a finished UI overlay
// texture on top of each eye RT. A per-eye uniform shrinks the panel (uiScale) and shifts it
// horizontally (±uiDisparity) so the flat UI floats at a comfortable depth instead of being
// pasted screen-locked on the face -- the same treatment the GX HUD gets via hud_proj.
wgpu::RenderPipeline g_overlayPipeline;
wgpu::BindGroupLayout g_overlayBgl;
wgpu::Buffer g_overlayParams; // 2 dynamic slots (256B-aligned), one per eye
constexpr uint32_t kOverlayParamStride = 256;

void ensure_overlay_pipeline() {
  if (g_overlayPipeline) {
    return;
  }
  static constexpr char kShader[] = R"(
struct Params { scale: f32, dx: f32, dy: f32, pad: f32 };
@group(0) @binding(0) var s: sampler;
@group(0) @binding(1) var t: texture_2d<f32>;
@group(0) @binding(2) var<uniform> p: Params;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
var<private> verts: array<vec2<f32>, 3> = array<vec2<f32>, 3>(vec2(-1.0, 1.0), vec2(-1.0, -3.0), vec2(3.0, 1.0));
var<private> uvs: array<vec2<f32>, 3> = array<vec2<f32>, 3>(vec2(0.0, 0.0), vec2(0.0, 2.0), vec2(2.0, 0.0));
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
  var o: VsOut;
  let q = verts[i] * p.scale + vec2<f32>(p.dx, p.dy);
  o.pos = vec4<f32>(q, 0.0, 1.0);
  o.uv = uvs[i];
  return o;
}
@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  return textureSample(t, s, in.uv);
}
)";
  wgpu::ShaderSourceWGSL wgsl{};
  wgsl.code = kShader;
  const wgpu::ShaderModuleDescriptor smd{.nextInChain = &wgsl, .label = "XR UI overlay composite"};
  const wgpu::ShaderModule module = webgpu::g_device.CreateShaderModule(&smd);

  const std::array bglEntries{
      wgpu::BindGroupLayoutEntry{
          .binding = 0,
          .visibility = wgpu::ShaderStage::Fragment,
          .sampler = wgpu::SamplerBindingLayout{.type = wgpu::SamplerBindingType::Filtering},
      },
      wgpu::BindGroupLayoutEntry{
          .binding = 1,
          .visibility = wgpu::ShaderStage::Fragment,
          .texture =
              wgpu::TextureBindingLayout{
                  .sampleType = wgpu::TextureSampleType::Float,
                  .viewDimension = wgpu::TextureViewDimension::e2D,
              },
      },
      wgpu::BindGroupLayoutEntry{
          .binding = 2,
          .visibility = wgpu::ShaderStage::Vertex,
          .buffer =
              wgpu::BufferBindingLayout{
                  .type = wgpu::BufferBindingType::Uniform,
                  .hasDynamicOffset = true,
                  .minBindingSize = 16,
              },
      },
  };
  const wgpu::BindGroupLayoutDescriptor bglDesc{.entryCount = bglEntries.size(), .entries = bglEntries.data()};
  g_overlayBgl = webgpu::g_device.CreateBindGroupLayout(&bglDesc);
  const wgpu::PipelineLayoutDescriptor plDesc{.bindGroupLayoutCount = 1, .bindGroupLayouts = &g_overlayBgl};
  const wgpu::PipelineLayout layout = webgpu::g_device.CreatePipelineLayout(&plDesc);

  const wgpu::BufferDescriptor paramDesc{
      .usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst,
      .size = kOverlayParamStride * 2,
  };
  g_overlayParams = webgpu::g_device.CreateBuffer(&paramDesc);

  const wgpu::BlendState blend{
      .color = {wgpu::BlendOperation::Add, wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrcAlpha},
      .alpha = {wgpu::BlendOperation::Add, wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrcAlpha},
  };
  const wgpu::ColorTargetState colorTarget{
      .format = wgpu::TextureFormat::BGRA8Unorm, // eye RTs are imported as BGRA8Unorm
      .blend = &blend,
      .writeMask = wgpu::ColorWriteMask::All,
  };
  const wgpu::FragmentState fragmentState{
      .module = module,
      .entryPoint = "fs_main",
      .targetCount = 1,
      .targets = &colorTarget,
  };
  const wgpu::RenderPipelineDescriptor rpd{
      .label = "XR UI overlay pipeline",
      .layout = layout,
      .vertex = {.module = module, .entryPoint = "vs_main"},
      .primitive = {.topology = wgpu::PrimitiveTopology::TriangleList},
      .multisample = {.count = 1, .mask = UINT32_MAX},
      .fragment = &fragmentState,
  };
  g_overlayPipeline = webgpu::g_device.CreateRenderPipeline(&rpd);
}
} // namespace

void composite_overlay_into_eyes(const wgpu::CommandEncoder& enc, const webgpu::TextureWithSampler& overlay) noexcept {
  if (!g.active || !g.accessOpen || !overlay.view) {
    return;
  }
  ensure_overlay_pipeline();

  // Per-eye {scale, dx, dy, pad}: shrink toward centre + horizontal disparity for depth (eye 0 =
  // left shifts right -> converge in front), matching the HUD's hud_proj convention.
  const float p0[4] = {g.uiScale, +g.uiDisparity, 0.f, 0.f};
  const float p1[4] = {g.uiScale, -g.uiDisparity, 0.f, 0.f};
  webgpu::g_queue.WriteBuffer(g_overlayParams, 0, p0, sizeof(p0));
  webgpu::g_queue.WriteBuffer(g_overlayParams, kOverlayParamStride, p1, sizeof(p1));

  const std::array bgEntries{
      wgpu::BindGroupEntry{.binding = 0, .sampler = overlay.sampler},
      wgpu::BindGroupEntry{.binding = 1, .textureView = overlay.view},
      wgpu::BindGroupEntry{.binding = 2, .buffer = g_overlayParams, .offset = 0, .size = 16},
  };
  const wgpu::BindGroupDescriptor bgDesc{
      .layout = g_overlayBgl,
      .entryCount = bgEntries.size(),
      .entries = bgEntries.data(),
  };
  const wgpu::BindGroup bindGroup = webgpu::g_device.CreateBindGroup(&bgDesc);

  for (uint32_t eye = 0; eye < 2; ++eye) {
    auto& sc = g.eyes[eye];
    wgpu::RenderPassColorAttachment att{};
    att.view = sc.ownRTView;
    att.loadOp = wgpu::LoadOp::Load; // preserve the scene already rendered into the eye RT
    att.storeOp = wgpu::StoreOp::Store;
    wgpu::RenderPassDescriptor rp{};
    rp.colorAttachmentCount = 1;
    rp.colorAttachments = &att;
    wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
    pass.SetPipeline(g_overlayPipeline);
    const uint32_t dynOffset = eye * kOverlayParamStride;
    pass.SetBindGroup(0, bindGroup, 1, &dynOffset);
    pass.SetViewport(0.f, 0.f, static_cast<float>(sc.width), static_cast<float>(sc.height), 0.f, 1.f);
    pass.Draw(3);
    pass.End();
  }
}

void end_frame() noexcept {
  if (!g.active || !g.frameBegun) {
    return;
  }
  std::array<XrCompositionLayerProjectionView, 2> projViews{};
  XrCompositionLayerProjection layer{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
  bool rendered = false;

  if (g.shouldRender && g.accessOpen) {
    for (auto& sc : g.eyes) {
      dawn_end_access(sc.ownRTMem, sc.ownRTTex.Get());
    }
    g.accessOpen = false;
    rendered = copy_eyes();
    for (uint32_t eye = 0; eye < 2; ++eye) {
      projViews[eye].type = XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW;
      projViews[eye].pose = g.views[eye].pose;
      projViews[eye].fov = g.views[eye].fov;
      projViews[eye].subImage.swapchain = g.eyes[eye].handle;
      projViews[eye].subImage.imageRect.offset = {0, 0};
      projViews[eye].subImage.imageRect.extent = {static_cast<int32_t>(g.eyes[eye].width),
                                                  static_cast<int32_t>(g.eyes[eye].height)};
      projViews[eye].subImage.imageArrayIndex = 0;
    }
  }

  XrFrameEndInfo endInfo{XR_TYPE_FRAME_END_INFO};
  endInfo.displayTime = g.predictedDisplayTime;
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
  g.frameBegun = false;

  if (!g.firstFrameLogged) {
    g.firstFrameLogged = true;
    Log.info("OpenXR: submitted first frame (stereo={}, rendered={})", g.stereoReady, rendered);
  }
}

} // namespace aurora::xr
#endif
