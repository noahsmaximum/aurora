#pragma once

#ifdef AURORA_ENABLE_OPENXR

#include <aurora/math.hpp>
#include <webgpu/webgpu_cpp.h>

namespace aurora::webgpu {
struct TextureWithSampler;
} // namespace aurora::webgpu

namespace aurora::xr {

// True if OpenXR output is requested for this run (env AURORA_OPENXR=1).
bool is_enabled() noexcept;

// Create the XrInstance + acquire the HMD system + query D3D12 graphics
// requirements (required adapter LUID, min feature level). Safe to call when
// disabled or when no runtime is available; returns false and no-ops in that
// case. Does NOT need the graphics device yet.
bool initialize() noexcept;

// --- Frame lifecycle (call once per host frame, in order) ---
// Start of frame (before the game issues GX draws): poll session events,
// xrWaitFrame/xrBeginFrame, and locate the per-eye views so the eye
// view/projection transforms are ready while uniforms are baked.
void begin_frame() noexcept;

// True when we are inside a begun XR frame that should render this tick.
bool frame_should_render() noexcept;

// True when stereo render-twice is enabled AND the per-eye views were located
// this frame. When false (but the session is running) the mono fallback path
// (blit_mono) is used instead.
bool stereo_active() noexcept;

// Stereo render-twice path: render the retained gfx pass list once per eye into
// each eye's shared RT, on the supplied (already buffer-uploaded) encoder.
void render_frame(wgpu::CommandEncoder& enc) noexcept;

// Mono fallback: copy the finished present_source into both eye RTs.
void blit_mono(const wgpu::CommandEncoder& enc) noexcept;

// Composite a finished UI overlay texture (premultiplied alpha; e.g. the RmlUi Dusklight menus)
// on top of both eye render targets, on the supplied encoder. Must be called after render_frame
// (eye RTs hold the scene, shared access still open) and before end_frame.
void composite_overlay_into_eyes(const wgpu::CommandEncoder& enc, const webgpu::TextureWithSampler& overlay) noexcept;

// End of frame (after the main encoder is submitted): native-copy each eye RT
// into its XR swapchain image and xrEndFrame.
void end_frame() noexcept;

void shutdown() noexcept;

// --- Per-eye uniform support (consumed by the GX layer) ---
// Which eye is currently being rendered: -1 = mono/center, 0/1 = eye.
int active_eye() noexcept;
void set_active_eye(int eye) noexcept;

// Build the per-eye projection override from the game's current perspective
// projection (reuses the game's Z mapping; replaces X/Y with the headset's
// off-axis frustum and composes the eye view offset). Only valid 0..1.
Mat4x4<float> eye_proj(int eye, const Mat4x4<float>& gameProj) noexcept;

// Build the per-eye override for the game's 2D/HUD orthographic projection: a
// small per-eye horizontal disparity (so the flat HUD floats at a comfortable
// depth instead of pasted on the near plane) plus an optional uniform shrink.
Mat4x4<float> hud_proj(int eye, const Mat4x4<float>& gameOrtho) noexcept;

} // namespace aurora::xr

#endif
