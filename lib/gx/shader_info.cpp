#include "shader_info.hpp"

#include <cmath>
#include <cstring>

#include <tracy/Tracy.hpp>

#ifdef AURORA_ENABLE_OPENXR
#include "../xr/xr.hpp"
#endif

namespace aurora::gx {
// TODO: remove, just for testing
bool enableLodBias = true;

namespace {
Module Log("aurora::gx");

bool is_alpha_bump_channel(GXChannelID id) { return id == GX_ALPHA_BUMP || id == GX_ALPHA_BUMPN; }

Vec4<float> texture_size_bias(const gfx::TextureBind& tex) {
  auto width = static_cast<float>(tex.texObj.width());
  auto height = static_cast<float>(tex.texObj.height());
  const auto vpBias =
      enableLodBias && tex.ref && tex.ref->hasArbitraryMips
          ? log2(std::min(g_gxState.renderViewport.width / std::max(g_gxState.logicalViewport.width, 1.f),
                          g_gxState.renderViewport.height / std::max(g_gxState.logicalViewport.height, 1.f)))
          : 0.f;
  return {width, height, tex.texObj.lod_bias() + vpBias, 0.0f};
}

void color_arg_reg_info(GXTevColorArg arg, const TevStage& stage, ShaderInfo& info) {
  switch (arg) {
  case GX_CC_CPREV:
  case GX_CC_APREV:
    if (!info.writesTevReg.test(GX_TEVPREV)) {
      info.loadsTevReg.set(GX_TEVPREV);
    }
    break;
  case GX_CC_C0:
  case GX_CC_A0:
    if (!info.writesTevReg.test(GX_TEVREG0)) {
      info.loadsTevReg.set(GX_TEVREG0);
    }
    break;
  case GX_CC_C1:
  case GX_CC_A1:
    if (!info.writesTevReg.test(GX_TEVREG1)) {
      info.loadsTevReg.set(GX_TEVREG1);
    }
    break;
  case GX_CC_C2:
  case GX_CC_A2:
    if (!info.writesTevReg.test(GX_TEVREG2)) {
      info.loadsTevReg.set(GX_TEVREG2);
    }
    break;
  case GX_CC_TEXC:
  case GX_CC_TEXA:
    CHECK(stage.texCoordId != GX_TEXCOORD_NULL, "tex coord not bound");
    CHECK(stage.texMapId != GX_TEXMAP_NULL, "tex map not bound");
    info.sampledTexCoords.set(stage.texCoordId);
    info.sampledTextures.set(stage.texMapId);
    break;
  case GX_CC_RASC:
  case GX_CC_RASA:
    if (stage.channelId != GX_COLOR_NULL && stage.channelId != GX_COLOR_ZERO &&
        !is_alpha_bump_channel(stage.channelId)) {
      info.sampledColorChannels.set(color_channel(stage.channelId));
    }
    break;
  case GX_CC_KONST:
    switch (stage.kcSel) {
    case GX_TEV_KCSEL_K0:
    case GX_TEV_KCSEL_K0_R:
    case GX_TEV_KCSEL_K0_G:
    case GX_TEV_KCSEL_K0_B:
    case GX_TEV_KCSEL_K0_A:
      info.sampledKColors.set(0);
      break;
    case GX_TEV_KCSEL_K1:
    case GX_TEV_KCSEL_K1_R:
    case GX_TEV_KCSEL_K1_G:
    case GX_TEV_KCSEL_K1_B:
    case GX_TEV_KCSEL_K1_A:
      info.sampledKColors.set(1);
      break;
    case GX_TEV_KCSEL_K2:
    case GX_TEV_KCSEL_K2_R:
    case GX_TEV_KCSEL_K2_G:
    case GX_TEV_KCSEL_K2_B:
    case GX_TEV_KCSEL_K2_A:
      info.sampledKColors.set(2);
      break;
    case GX_TEV_KCSEL_K3:
    case GX_TEV_KCSEL_K3_R:
    case GX_TEV_KCSEL_K3_G:
    case GX_TEV_KCSEL_K3_B:
    case GX_TEV_KCSEL_K3_A:
      info.sampledKColors.set(3);
      break;
    default:
      break;
    }
    break;
  default:
    break;
  }
}

void alpha_arg_reg_info(GXTevAlphaArg arg, const TevStage& stage, ShaderInfo& info) {
  switch (arg) {
  case GX_CA_APREV:
    if (!info.writesTevReg.test(GX_TEVPREV)) {
      info.loadsTevReg.set(GX_TEVPREV);
    }
    break;
  case GX_CA_A0:
    if (!info.writesTevReg.test(GX_TEVREG0)) {
      info.loadsTevReg.set(GX_TEVREG0);
    }
    break;
  case GX_CA_A1:
    if (!info.writesTevReg.test(GX_TEVREG1)) {
      info.loadsTevReg.set(GX_TEVREG1);
    }
    break;
  case GX_CA_A2:
    if (!info.writesTevReg.test(GX_TEVREG2)) {
      info.loadsTevReg.set(GX_TEVREG2);
    }
    break;
  case GX_CA_TEXA:
    CHECK(stage.texCoordId != GX_TEXCOORD_NULL, "tex coord not bound");
    CHECK(stage.texMapId != GX_TEXMAP_NULL, "tex map not bound");
    info.sampledTexCoords.set(stage.texCoordId);
    info.sampledTextures.set(stage.texMapId);
    break;
  case GX_CA_RASA:
    if (stage.channelId != GX_COLOR_NULL && stage.channelId != GX_COLOR_ZERO &&
        !is_alpha_bump_channel(stage.channelId)) {
      info.sampledColorChannels.set(color_channel(stage.channelId));
    }
    break;
  case GX_CA_KONST:
    switch (stage.kaSel) {
    case GX_TEV_KASEL_K0_R:
    case GX_TEV_KASEL_K0_G:
    case GX_TEV_KASEL_K0_B:
    case GX_TEV_KASEL_K0_A:
      info.sampledKColors.set(0);
      break;
    case GX_TEV_KASEL_K1_R:
    case GX_TEV_KASEL_K1_G:
    case GX_TEV_KASEL_K1_B:
    case GX_TEV_KASEL_K1_A:
      info.sampledKColors.set(1);
      break;
    case GX_TEV_KASEL_K2_R:
    case GX_TEV_KASEL_K2_G:
    case GX_TEV_KASEL_K2_B:
    case GX_TEV_KASEL_K2_A:
      info.sampledKColors.set(2);
      break;
    case GX_TEV_KASEL_K3_R:
    case GX_TEV_KASEL_K3_G:
    case GX_TEV_KASEL_K3_B:
    case GX_TEV_KASEL_K3_A:
      info.sampledKColors.set(3);
      break;
    default:
      break;
    }
    break;
  default:
    break;
  }
}
} // namespace

ShaderInfo build_shader_info(const ShaderConfig& config) noexcept {
  ZoneScoped;

  ShaderInfo info{
      // vtx_start, current_pnmtx, render/logical viewport size, array_start, pad, proj
      .uniformSize = 4 + 4 + 8 + 8 + 8 + 48 + 64,
  };

  if (config.lineMode != 0) {
    info.uniformSize += 4 + 4 + 4 + 4; // line_width, line_aspect_y, line_tex_offset, line_texcoord_mask
    info.lineMode = config.lineMode;
  }

  for (int attr = 0; attr < config.attrs.size(); attr++) {
    const auto attrType = config.attrs[attr].attrType;
    if ((attr == GX_VA_PNMTXIDX || (attr >= GX_VA_TEX0MTXIDX && attr <= GX_VA_TEX7MTXIDX)) && attrType == GX_DIRECT) {
      info.indexAttr.set(attr);
    } else if (attrType == GX_INDEX8 || attrType == GX_INDEX16) {
      info.indexAttr.set(attr);
    }
  }

  // 10 position matrices, 10 texture matrices, 10 normal matrices.
  info.uniformSize += sizeof(Mat3x4<float>) * 30;
  info.uniformSize += 16; // active PN matrix index + padding

  for (int i = 0; i < config.tevStageCount; ++i) {
    const auto& stage = config.tevStages[i];
    // Color pass
    color_arg_reg_info(stage.colorPass.a, stage, info);
    color_arg_reg_info(stage.colorPass.b, stage, info);
    color_arg_reg_info(stage.colorPass.c, stage, info);
    color_arg_reg_info(stage.colorPass.d, stage, info);
    info.writesTevReg.set(stage.colorOp.outReg);

    // Alpha pass
    alpha_arg_reg_info(stage.alphaPass.a, stage, info);
    alpha_arg_reg_info(stage.alphaPass.b, stage, info);
    alpha_arg_reg_info(stage.alphaPass.c, stage, info);
    alpha_arg_reg_info(stage.alphaPass.d, stage, info);
    if (!info.writesTevReg.test(stage.alphaOp.outReg)) {
      // If we're writing alpha to a register that's not been
      // written to in the shader, load from uniform buffer
      info.loadsTevReg.set(stage.alphaOp.outReg);
      info.writesTevReg.set(stage.alphaOp.outReg);
    }
  }
  for (int i = 0; i < config.tevStageCount; ++i) {
    const auto& stage = config.tevStages[i];
    // Skip if not enabled
    if (stage.indTexStage >= config.numIndStages) {
      continue;
    }
    const bool usesIndStage = stage.indTexMtxId != GX_ITM_OFF || is_alpha_bump_channel(stage.channelId);
    const bool usesTevTexCoord = stage.indTexMtxId != GX_ITM_OFF || stage.indTexWrapS != GX_ITW_OFF ||
                                 stage.indTexWrapT != GX_ITW_OFF || stage.indTexAddPrev;
    if (usesTevTexCoord && stage.texCoordId != GX_TEXCOORD_NULL) {
      info.sampledTexCoords.set(stage.texCoordId);
    }
    if (usesTevTexCoord && stage.texMapId != GX_TEXMAP_NULL &&
        (stage.indTexMtxId != GX_ITM_OFF || stage.indTexAddPrev)) {
      info.sampledTextures.set(stage.texMapId);
    }
    if (!usesIndStage) {
      continue;
    }
    info.usedIndStages.set(stage.indTexStage);
    const auto& indStage = config.indStages[stage.indTexStage];
    info.sampledTextures.set(indStage.texMapId);
    info.sampledTexCoords.set(indStage.texCoordId);
    info.sampledIndTextures.set(indStage.texMapId);
    // Track which indirect matrix is used
    if (stage.indTexMtxId >= GX_ITM_0 && stage.indTexMtxId <= GX_ITM_2) {
      info.usedIndTexMtxs.set(stage.indTexMtxId - GX_ITM_0);
    } else if (stage.indTexMtxId >= GX_ITM_S0 && stage.indTexMtxId <= GX_ITM_S2) {
      info.usedIndTexMtxs.set(stage.indTexMtxId - GX_ITM_S0);
    } else if (stage.indTexMtxId >= GX_ITM_T0 && stage.indTexMtxId <= GX_ITM_T2) {
      info.usedIndTexMtxs.set(stage.indTexMtxId - GX_ITM_T0);
    }
  }

  info.uniformSize += info.loadsTevReg.count() * sizeof(Vec4<float>);
  for (int i = 0; i < info.sampledColorChannels.size(); ++i) {
    if (info.sampledColorChannels.test(i)) {
      const auto& cc = config.colorChannels[i];
      const auto& cca = config.colorChannels[i + GX_ALPHA0];
      if (cc.lightingEnabled || cca.lightingEnabled) {
        info.lightingEnabled = true;
      }
    }
  }
  if (info.lightingEnabled) {
    // Lights + light state for all channels
    info.uniformSize += 16 + sizeof(Light) * GX::MaxLights;
  }
  for (int i = 0; i < info.sampledColorChannels.size(); ++i) {
    if (info.sampledColorChannels.test(i)) {
      const auto& cc = config.colorChannels[i];
      if (cc.lightingEnabled && cc.ambSrc == GX_SRC_REG) {
        info.uniformSize += sizeof(Vec4<float>);
      }
      if (cc.matSrc == GX_SRC_REG) {
        info.uniformSize += sizeof(Vec4<float>);
      }
      const auto& cca = config.colorChannels[i + GX_ALPHA0];
      if (cca.lightingEnabled && cca.ambSrc == GX_SRC_REG) {
        info.uniformSize += sizeof(Vec4<float>);
      }
      if (cca.matSrc == GX_SRC_REG) {
        info.uniformSize += sizeof(Vec4<float>);
      }
    }
  }
  info.uniformSize += info.sampledKColors.count() * sizeof(Vec4<float>);
  for (int i = 0; i < info.sampledTexCoords.size(); ++i) {
    if (!info.sampledTexCoords.test(i)) {
      continue;
    }
    const auto& tcg = config.tcgs[i];
    if (tcg.postMtx != GX_PTIDENTITY) {
      u32 postMtxIdx = (tcg.postMtx - GX_PTTEXMTX0) / 3;
      info.usesPTTexMtx.set(postMtxIdx);
    }
  }
  if (info.usesPTTexMtx.any())
    info.uniformSize += sizeof(Mat3x4<float>) * MaxPTTexMtx;
  if (config.fogType != GX_FOG_NONE) {
    info.usesFog = true;
    info.uniformSize += sizeof(Fog);
  }
  if (info.usedIndTexMtxs.any()) {
    info.uniformSize += MaxIndTexMtxs * sizeof(Mat2x4<float>);
  }
  info.uniformSize += info.sampledTextures.count() * sizeof(Vec4<float>);
  info.uniformSize = gfx::align_uniform(info.uniformSize);
  if (info.uniformSize > MaxUniformSize) {
    Log.fatal("Uniform size exceeds maximum: {} > {}", info.uniformSize, MaxUniformSize);
  }
  return info;
}

static f32 tex_offset(GXTexOffset offs) noexcept {
  switch (offs) {
    DEFAULT_FATAL("invalid tex offset {}", underlying(offs));
  case GX_TO_ZERO:
    return 0.f;
  case GX_TO_SIXTEENTH:
    return 1.f / 16.f;
  case GX_TO_EIGHTH:
    return 1.f / 8.f;
  case GX_TO_FOURTH:
    return 1.f / 4.f;
  case GX_TO_HALF:
    return 1.f / 2.f;
  case GX_TO_ONE:
    return 1.f;
  }
}

static u32 point_texcoord_mask() noexcept {
  u32 mask = 0;
  for (int i = 0; i < MaxTexCoord; ++i) {
    if (g_gxState.texCoordScales[i].pointOffset) {
      mask |= 1 << i;
    }
  }
  return mask;
}

static u32 line_texcoord_mask() noexcept {
  u32 mask = 0;
  for (int i = 0; i < MaxTexCoord; ++i) {
    if (g_gxState.texCoordScales[i].lineOffset) {
      mask |= 1 << i;
    }
  }
  return mask;
}

#ifdef AURORA_ENABLE_OPENXR
// True if this draw samples a texture copied from the main EFB THIS frame -- the source of
// screen-space reflection/refraction (water). Shadow maps and bloom intermediates resolve from
// offscreen passes, so they are excluded and keep their own projection.
static bool xr_samples_efb_copy_this_frame(const ShaderInfo& info) {
  for (size_t i = 0; i < info.sampledTextures.size(); ++i) {
    if (!info.sampledTextures.test(i)) {
      continue;
    }
    const auto& tex = get_texture(static_cast<GXTexMapID>(i));
    if (tex.ref && tex.ref->lastResolveFrame == gfx::current_frame() && tex.ref->lastResolveFromEfb) {
      return true;
    }
  }
  return false;
}

static float xr_dot4(const Vec4<float>& a, const Vec4<float>& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}
static Vec4<float> xr_scale4(float s, const Vec4<float>& v) {
  return Vec4<float>{s * v[0], s * v[1], s * v[2], s * v[3]};
}

// Least-squares decompose a stored projective-texgen row S into S ~= u*A + v*B, where A and B are
// rows of the clip-space transform proj*modelview. This recovers the game's exact screen-space
// texture scale-bias (TP uses 0.49/0.5 etc.) WITHOUT assuming its constants, and the relative
// residual it returns measures how well S is actually "scale-bias of the camera clip position":
// a large residual means this is NOT a screen-space-with-camera-proj texgen (e.g. a shadow's light
// projection, or our modelview guess is wrong), so the caller leaves it untouched.
struct XrRowFit {
  float u = 0.f;
  float v = 0.f;
  float residual = 1e30f;
};
static XrRowFit xr_fit_row(const Vec4<float>& S, const Vec4<float>& A, const Vec4<float>& B) {
  const float aa = xr_dot4(A, A), ab = xr_dot4(A, B), bb = xr_dot4(B, B);
  const float det = aa * bb - ab * ab;
  XrRowFit f;
  if (std::fabs(det) < 1e-20f) {
    return f;
  }
  const float as = xr_dot4(A, S), bs = xr_dot4(B, S);
  f.u = (bb * as - ab * bs) / det;
  f.v = (aa * bs - ab * as) / det;
  float r2 = 0.f, s2 = 0.f;
  for (int c = 0; c < 4; ++c) {
    const float e = f.u * A[c] + f.v * B[c] - S[c];
    r2 += e * e;
    s2 += S[c] * S[c];
  }
  f.residual = s2 > 1e-20f ? std::sqrt(r2 / s2) : std::sqrt(r2);
  return f;
}
#endif

gfx::Range build_uniform(const ShaderInfo& info, u32 vtxStart, const BindGroupRanges& ranges,
                         uint32_t eyeUniformOffset[2]) noexcept {
  ZoneScoped;

  auto [buf, range] = gfx::map_uniform(info.uniformSize);
  buf.append(vtxStart);
  buf.append(g_gxState.currentPnMtx);
  buf.append<f32>(g_gxState.renderViewport.width);
  buf.append<f32>(g_gxState.renderViewport.height);
  buf.append<f32>(g_gxState.logicalViewport.width);
  buf.append<f32>(g_gxState.logicalViewport.height);
  buf.append_zeroes(8); // pad
  for (const auto& vaRange : ranges.vaRanges) {
    buf.append<u32>(vaRange.offset);
  }
  if (info.lineMode != 0) {
    if (info.lineMode == 3) { // GX_POINTS
      buf.append<f32>(static_cast<f32>(g_gxState.pointSize) / 6.f);
      buf.append<f32>(1.0f);
      buf.append<f32>(tex_offset(g_gxState.pointTexOffset));
      buf.append<u32>(point_texcoord_mask());
    } else { // GX_LINES / GX_LINESTRIP
      buf.append<f32>(static_cast<f32>(g_gxState.lineWidth) / 6.f);
      buf.append<f32>(g_gxState.lineHalfAspect ? 0.5f : 1.f);
      buf.append<f32>(tex_offset(g_gxState.lineTexOffset));
      buf.append<u32>(line_texcoord_mask());
    }
  }
  const uint32_t projByteOffset = static_cast<uint32_t>(buf.size()); // for per-eye proj override
  buf.append(g_gxState.proj);

  for (int i = 0; i < MaxPnMtx; i++) {
    buf.append(g_gxState.pnMtx[i].pos);
  }

  for (int i = 0; i < MaxTexMtx; i++) {
    buf.append(g_gxState.texMtxs[i]);
  }

  for (int i = 0; i < MaxPnMtx; i++) {
    buf.append(g_gxState.pnMtx[i].nrm);
  }

  for (int i = 0; i < info.loadsTevReg.size(); ++i) {
    if (info.loadsTevReg.test(i)) {
      buf.append(g_gxState.colorRegs[i]);
    }
  }
  if (info.lightingEnabled) {
    // Lights
    static_assert(sizeof(g_gxState.lights) == 80 * GX::MaxLights);
    buf.append(g_gxState.lights);
    // Light state for all channels
    for (int i = 0; i < 4; ++i) {
      buf.append<u32>(g_gxState.colorChannelState[i].lightMask.to_ulong());
    }
  }
  for (int i = 0; i < info.sampledColorChannels.size(); ++i) {
    if (!info.sampledColorChannels.test(i)) {
      continue;
    }
    const auto& ccc = g_gxState.colorChannelConfig[i];
    const auto& ccs = g_gxState.colorChannelState[i];
    if (ccc.lightingEnabled && ccc.ambSrc == GX_SRC_REG) {
      buf.append(ccs.ambColor);
    }
    if (ccc.matSrc == GX_SRC_REG) {
      buf.append(ccs.matColor);
    }
    const auto& ccca = g_gxState.colorChannelConfig[i + GX_ALPHA0];
    const auto& ccsa = g_gxState.colorChannelState[i + GX_ALPHA0];
    if (ccca.lightingEnabled && ccca.ambSrc == GX_SRC_REG) {
      buf.append(ccsa.ambColor);
    }
    if (ccca.matSrc == GX_SRC_REG) {
      buf.append(ccsa.matColor);
    }
  }
  for (int i = 0; i < info.sampledKColors.size(); ++i) {
    if (info.sampledKColors.test(i)) {
      buf.append(g_gxState.kcolors[i]);
    }
  }
  if (info.usesPTTexMtx.any()) {
    for (int i = 0; i < info.usesPTTexMtx.size(); ++i) {
      buf.append(g_gxState.ptTexMtxs[i]);
    }
  }
  if (info.usesFog) {
    const auto& state = g_gxState.fog;
    Fog fog{.color = state.color, .a = state.a, .b = state.b, .c = state.c};
    buf.append(fog);
  }
  if (info.usedIndTexMtxs.any()) {
    for (int i = 0; i < MaxIndTexMtxs; ++i) {
      const auto& mtx = g_gxState.indTexMtxs[i];
      buf.append(Vec4{mtx.mtx.m0.x, mtx.mtx.m0.y, mtx.mtx.m1.x, mtx.mtx.m1.y});
      buf.append(Vec4{mtx.mtx.m2.x, mtx.mtx.m2.y, std::exp2f(mtx.scaleExp), 0.0f});
    }
  }
  for (int i = 0; i < info.sampledTextures.size(); ++i) {
    if (!info.sampledTextures.test(i)) {
      continue;
    }
    const auto& tex = get_texture(static_cast<GXTexMapID>(i));
    // CHECK(tex, "unbound texture {}", i);
    buf.append(texture_size_bias(tex));
  }
  g_gxState.stateDirty = false;

  // Default: per-eye uniforms alias the mono uniform (unused unless stereo renders).
  eyeUniformOffset[0] = range.offset;
  eyeUniformOffset[1] = range.offset;
#ifdef AURORA_ENABLE_OPENXR
  // OpenXR render-twice: bake a per-eye copy of this uniform with the projection replaced.
  // Perspective (main scene) gets the eye's off-axis frustum + view offset; orthographic
  // (HUD/2D) gets a per-eye disparity so it floats at a comfortable depth. Offscreen passes
  // (shadow/aux, light-relative) keep the game's projection and are excluded here.
  const bool isPerspective = g_gxState.projType == GX_PERSPECTIVE;
  bool isOrtho = g_gxState.projType == GX_ORTHOGRAPHIC;
  // Two kinds of orthographic draw must NOT get the HUD shrink/disparity, or they break in VR:
  //  - Untextured solid fills: fade-to-black (J2DFader), letterbox bars, vignettes. With a HUD
  //    shrink a full-screen black fade collapses into a small floating band instead of blacking
  //    out the whole view.
  //  - Full-screen scene composites (bloom/glow/atmosphere): orthographic but sample a texture
  //    the engine rendered this frame; they must stay full-screen & locked to the scene.
  // Leaving these on the game's projection (mono uniform) makes them cover the whole eye.
  if (isOrtho) {
    bool anyTexture = false;
    bool samplesResolved = false;
    for (size_t i = 0; i < info.sampledTextures.size(); ++i) {
      if (!info.sampledTextures.test(i)) {
        continue;
      }
      anyTexture = true;
      const auto& tex = get_texture(static_cast<GXTexMapID>(i));
      if (tex.ref && tex.ref->lastResolveFrame == gfx::current_frame()) {
        samplesResolved = true;
        break;
      }
    }
    if (!anyTexture || samplesResolved) {
      isOrtho = false;
    }
  }
  if (xr::stereo_active() && (isPerspective || isOrtho) && !gfx::is_offscreen()) {
    // A main camera (on-screen perspective) draw -> the scene has begun. Offscreen passes
    // opened after this point are view-dependent (bloom/water/dash), not shadows.
    if (isPerspective) {
      gfx::note_main_scene_draw();
    }
    // Screen-space projective texturing (water reflection/refraction) bakes the camera projection
    // into its texgen via the VIEW matrix (texMtx = scalebias*LightPerspective(cam fov)*viewMtx),
    // which Aurora can't reconstruct per-eye (it has the geometry's modelview, not the bare view,
    // and the texgen has already dropped per-vertex depth). Detected as a perspective draw that
    // samples a THIS-FRAME EFB copy (shadow maps resolve from offscreen, so their light-space
    // projection is left alone). AURORA_VR_WATER chooses how the draw is rendered in stereo:
    //   off       -> per-eye geometry + mono texgen = the original "portal" (per-eye surface, zero-
    //                disparity reflection); for A/B only.
    //   mono      -> game projection in both eyes: no portal, but screen/head-LOCKED ("frozen"
    //                patch -- the game proj has no headset pose).
    //   reproject -> per-eye geometry + a least-squares-rebuilt per-eye texgen. Only correct when
    //                the geometry's modelview == the texgen's view (often false here) -> can portal.
    //   center    -> cyclopean projection in BOTH eyes + mono texgen. Head-tracked but the geometry
    //                projection no longer matches the (camera-locked) texgen, so a screen-space
    //                reprojection effect SHEARS/warps. Not recommended; debug only.
    //   skip      -> cull the draw entirely in stereo (no reflection/distortion; clean but flat).
    // The geometry projection and the texgen MUST match or the sampled framebuffer shears across the
    // mesh; the texgen can't be rebuilt (it bakes the camera VIEW, which Aurora lacks), so the only
    // matched options are mono (correct, screen-locked) and skip (gone).
    const int waterMode = isPerspective ? xr::water_mode() : 0; // 0=off 1=mono 2=reproject 3=center 4=skip
    const bool waterCandidate = waterMode != 0 && xr_samples_efb_copy_this_frame(info);
    const bool freezeGeometry = waterCandidate && waterMode == 1; // mono
    const bool centerGeometry = waterCandidate && waterMode == 3; // cyclopean position, mono texgen
    const bool reprojectTexgen = waterCandidate && waterMode == 2; // fit-based per-eye texgen
    const bool skipDraw = waterCandidate && waterMode == 4;        // cull in stereo
    u32 reprojMtx[MaxTexCoord];
    float reprojA[MaxTexCoord], reprojB[MaxTexCoord], reprojC[MaxTexCoord], reprojD[MaxTexCoord],
        reprojE[MaxTexCoord];
    int reprojCount = 0;
    Mat4x4<float> texgenMv4{};
    if (reprojectTexgen) {
      const Mat3x4<float>& mv3 = g_gxState.pnMtx[g_gxState.currentPnMtx].pos;
      texgenMv4 = Mat4x4<float>{mv3.m0, mv3.m1, mv3.m2, Vec4<float>{0.f, 0.f, 0.f, 1.f}};
      const Mat4x4<float> KP = texgenMv4 * g_gxState.proj; // math proj*MV; rows m0=x, m1=y, m3=w
      const float ww = xr_dot4(KP.m3, KP.m3);
      constexpr float kEps = 5e-3f; // relative residual threshold
      for (size_t tc = 0; tc < info.sampledTexCoords.size(); ++tc) {
        if (!info.sampledTexCoords.test(tc)) {
          continue;
        }
        const auto& tcg = g_gxState.tcgs[tc];
        if (tcg.type != GX_TG_MTX3x4 || tcg.src != GX_TG_POS || tcg.mtx == GX_IDENTITY) {
          continue;
        }
        if (info.indexAttr.test(GX_VA_TEX0MTXIDX + tc)) {
          continue; // per-vertex texmtx index -> matrix isn't static, skip
        }
        const u32 texMtxIdx = static_cast<u32>(tcg.mtx) / 3u; // index into postex_mtx (pos mtxs first)
        if (texMtxIdx < MaxPnMtx || texMtxIdx - MaxPnMtx >= MaxTexMtx) {
          continue;
        }
        const u32 m = texMtxIdx - MaxPnMtx;
        const Mat3x4<float>& tm = g_gxState.texMtxs[m];
        // s ~= a*clip.x + b*clip.w ; t ~= c*clip.y + d*clip.w ; q ~= e*clip.w
        const XrRowFit fs = xr_fit_row(tm.m0, KP.m0, KP.m3);
        const XrRowFit ft = xr_fit_row(tm.m1, KP.m1, KP.m3);
        const float e = ww > 1e-20f ? xr_dot4(KP.m3, tm.m2) / ww : 0.f;
        float qr2 = 0.f, qs2 = 0.f;
        for (int c = 0; c < 4; ++c) {
          const float er = e * KP.m3[c] - tm.m2[c];
          qr2 += er * er;
          qs2 += tm.m2[c] * tm.m2[c];
        }
        const float qres = qs2 > 1e-20f ? std::sqrt(qr2 / qs2) : std::sqrt(qr2);
        if (fs.residual < kEps && ft.residual < kEps && qres < kEps) {
          reprojMtx[reprojCount] = m;
          reprojA[reprojCount] = fs.u;
          reprojB[reprojCount] = fs.v;
          reprojC[reprojCount] = ft.u;
          reprojD[reprojCount] = ft.v;
          reprojE[reprojCount] = e;
          ++reprojCount;
        }
      }
    }

    if (freezeGeometry) {
      // Leave eyeUniformOffset aliased to the mono uniform (set above): identical in both eyes,
      // but with the game projection (no headset pose) -> screen/head-locked ("frozen").
    } else if (centerGeometry) {
      // Cyclopean projection in BOTH eyes + the original (mono) texgen. Head-tracked, but the
      // geometry projection no longer matches the camera-locked texgen -> screen-space effects
      // shear. Debug only.
      auto [cBuf, cRange] = gfx::map_uniform(info.uniformSize);
      std::memcpy(cBuf.data(), buf.data(), range.size);
      const Mat4x4<float> centerP = xr::center_proj(g_gxState.proj);
      std::memcpy(cBuf.data() + projByteOffset, &centerP, sizeof(centerP));
      eyeUniformOffset[0] = cRange.offset;
      eyeUniformOffset[1] = cRange.offset;
    } else if (skipDraw) {
      // Cull the draw in stereo: replace the projection with one that sends every vertex behind the
      // near plane (clip.w < 0) so the triangles are clipped away. Removes the reflection/distortion
      // layer entirely (clean, but the water loses its reflection). Only affects the eye RTs.
      auto [sBuf, sRange] = gfx::map_uniform(info.uniformSize);
      std::memcpy(sBuf.data(), buf.data(), range.size);
      const Mat4x4<float> cull{Vec4<float>{0.f, 0.f, 0.f, 0.f}, Vec4<float>{0.f, 0.f, 0.f, 0.f},
                               Vec4<float>{0.f, 0.f, 0.f, 0.f}, Vec4<float>{0.f, 0.f, 0.f, -1.f}};
      std::memcpy(sBuf.data() + projByteOffset, &cull, sizeof(cull));
      eyeUniformOffset[0] = sRange.offset;
      eyeUniformOffset[1] = sRange.offset;
    } else {
      // Per-eye geometry (off, reproject, and every non-water draw). reproject also overwrites the
      // matched screen-space texgen(s) with the per-eye rebuild.
      for (int eye = 0; eye < 2; ++eye) {
        auto [eyeBuf, eyeRange] = gfx::map_uniform(info.uniformSize);
        std::memcpy(eyeBuf.data(), buf.data(), range.size);
        // Perspective: world-locked 3D menu items map their framed view onto the same world panel
        // as the 2D menu (menu_world_proj with the item's own projection); everything else = eye_proj.
        // Orthographic: hud_proj routes by layer (HUD float / MENU+MESSAGE world-lock).
        const Mat4x4<float> projEye =
            isPerspective ? (xr::item3d_locked() ? xr::menu_world_proj(eye, g_gxState.proj)
                                                 : xr::eye_proj(eye, g_gxState.proj))
                          : xr::hud_proj(eye, g_gxState.proj);
        std::memcpy(eyeBuf.data() + projByteOffset, &projEye, sizeof(projEye));
        if (reprojCount > 0) {
          const Mat4x4<float> KE = texgenMv4 * projEye; // math eyeClip*MV; rows m0=x, m1=y, m3=w
          for (int k = 0; k < reprojCount; ++k) {
            const Mat3x4<float> eyeTexgen{
                xr_scale4(reprojA[k], KE.m0) + xr_scale4(reprojB[k], KE.m3),
                xr_scale4(reprojC[k], KE.m1) + xr_scale4(reprojD[k], KE.m3),
                xr_scale4(reprojE[k], KE.m3),
            };
            const uint32_t texMtxByteOffset =
                projByteOffset + static_cast<uint32_t>(sizeof(Mat4x4<float>)) +
                MaxPnMtx * static_cast<uint32_t>(sizeof(Mat3x4<float>)) +
                reprojMtx[k] * static_cast<uint32_t>(sizeof(Mat3x4<float>));
            std::memcpy(eyeBuf.data() + texMtxByteOffset, &eyeTexgen, sizeof(eyeTexgen));
          }
        }
        eyeUniformOffset[eye] = eyeRange.offset;
      }
    }
  }
#endif
  return range;
}
} // namespace aurora::gx
