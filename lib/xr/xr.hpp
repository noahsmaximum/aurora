#pragma once

#ifdef AURORA_ENABLE_OPENXR

namespace aurora::xr {

// True if OpenXR output is requested for this run (env AURORA_OPENXR=1).
bool is_enabled() noexcept;

// Create the XrInstance + acquire the HMD system + query D3D12 graphics
// requirements (required adapter LUID, min feature level). Safe to call when
// disabled or when no runtime is available; returns false and no-ops in that
// case. Does NOT need the graphics device yet.
bool initialize() noexcept;

// Run one OpenXR frame: poll session events, wait/begin frame, render + submit both eyes.
// No-op when XR is disabled or the session isn't running. Call once per host frame.
void submit_frame() noexcept;

void shutdown() noexcept;

} // namespace aurora::xr

#endif
