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

// Placement layer for the 2D/HUD draws that follow (AuroraXrHudLayer: 0=HUD, 1=MENU, 2=MESSAGE).
// Reset to HUD (0) at begin_frame; the game tags the menu/message groups. Consumed by hud_proj.
void set_hud_layer(int layer) noexcept;

// World-lock a draw onto the menu panel in tracking space: maps the source projection's clip square
// onto the billboard fixed in OpenXR LOCAL space (menuDistance ahead, menuHeight, menuWidth/aspect),
// then projects per-eye. Used for the 2D menu/speech (ortho input) AND the 3D menu items (the item
// perspective projection -> their framed view is painted onto the panel).
Mat4x4<float> menu_world_proj(int eye, const Mat4x4<float>& srcProj) noexcept;

// World-locked 3D menu items: the game flags the pause-menu 3D-model draws (non-null), so Aurora
// maps their framed view onto the menu panel via menu_world_proj (using the item projection).
// Reset each begin_frame; only active while a menu panel is up. The matrix arg is unused (flag only).
void set_item3d_view(const float* m3x4) noexcept;
bool item3d_locked() noexcept;

// Build the per-eye projection override from the game's current perspective
// projection (reuses the game's Z mapping; replaces X/Y with the headset's
// off-axis frustum and composes the eye view offset). Only valid 0..1.
Mat4x4<float> eye_proj(int eye, const Mat4x4<float>& gameProj) noexcept;

// Build the per-eye override for the game's 2D/HUD orthographic projection: a
// small per-eye horizontal disparity (so the flat HUD floats at a comfortable
// depth instead of pasted on the near plane) plus an optional uniform shrink.
Mat4x4<float> hud_proj(int eye, const Mat4x4<float>& gameOrtho) noexcept;

// How screen-space projective texturing (water reflection/refraction) is handled in stereo
// (env AURORA_VR_WATER). The mono camera projection baked into those texgens makes the EFB-copy
// reflection sample at the same screen UV in both eyes -> zero disparity. Modes:
//   0 = off       : per-eye geometry + mono texgen (the original "portal"/doubled reflection)
//   1 = mono      : game projection in both eyes -> reflection+surface agree but the draw is
//                   screen/head-locked (the projection has no headset pose -> "frozen" patch)
//   2 = reproject : per-eye geometry + a least-squares-rebuilt per-eye texgen (only correct when
//                   the geometry modelview == the texgen's view; otherwise portals)
//   3 = center    : cyclopean projection in both eyes + mono texgen. Head-tracked, but the geometry
//                   projection no longer matches the camera-locked texgen -> screen-space effects
//                   shear/warp. Debug only.
//   4 = skip      : cull these draws in stereo (no reflection/distortion layer; clean but flat)
// Default = mono. (The geometry projection and the texgen must match or a screen-space reprojection
// shears; the texgen can't be rebuilt, so mono [correct, screen-locked] and skip [gone] are the
// only artifact-free choices.)
int water_mode() noexcept;

// Cyclopean (head-centre, zero per-eye-IPD) projection override, built like eye_proj from the
// game's perspective projection. Used by the center water mode to rebuild a screen-space reflection
// texgen that is head-tracked but identical in both eyes.
Mat4x4<float> center_proj(const Mat4x4<float>& gameProj) noexcept;

} // namespace aurora::xr

#endif
