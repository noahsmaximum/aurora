#pragma once

#include "aurora/aurora.h"
#include "webgpu/gpu.hpp"

#include <SDL3/SDL_events.h>
#include <aurora/rmlui.hpp>
#include <dawn/webgpu_cpp.h>

namespace aurora::rmlui {
struct RenderOutput {
  const webgpu::TextureWithSampler* texture = nullptr;
  wgpu::BindGroup copyBindGroup;
};

void initialize(const AuroraWindowSize& size) noexcept;
void handle_event(SDL_Event& event) noexcept;
// Composites the RmlUi context over presentSource into an offscreen target and returns it.
// When transparentBackground is true, the scene seed is skipped and the UI is rendered on a
// transparent (premultiplied-alpha) background instead -- used to composite the UI into the VR
// eye render targets. presentSource is then unused but still required for sizing/signature.
RenderOutput render(const wgpu::CommandEncoder& encoder, const webgpu::Viewport& presentViewport,
                    const webgpu::TextureWithSampler& presentSource, bool transparentBackground = false) noexcept;
void shutdown() noexcept;
} // namespace aurora::rmlui
