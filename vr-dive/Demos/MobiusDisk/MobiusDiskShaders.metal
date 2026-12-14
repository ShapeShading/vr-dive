#include <metal_stdlib>
using namespace metal;

struct MeshVertex {
  float3 position;
  float3 normal;
};

struct MobiusDiskUniforms {
  float time;
  float flowPhase;
  float mobiusPhase;
  float baseScale;

  uint layerCount;
  uint ringCount;
  uint innerRingParticles;
  uint ringParticleStep;

  float innerRadius;
  float radialStep;
  float conformalScale;
  float accentScaleMultiplier;

  float sceneOffsetX;
  float sceneOffsetY;
  float sceneOffsetZ;
  float diskTilt;
};

struct MobiusDiskVertexOut {
  float4 position [[position]];
  float3 normal [[flat]];
  float3 worldPos;
  float3 eyePos [[flat]];
  float ringNorm [[flat]];
  float conformalStretch;
  float angleNorm;
  float accentFlag [[flat]];
};

static inline uint mobiusPcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

static inline float mobiusHash01(uint seed) {
  return float(mobiusPcgHash(seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// Applies a true 3D conformal Möbius transformation M_t in SO+(4, 1) to a point on the concentric disk.
// At `mobiusPhase == 0` (and whenever envelope `w == 0`), M_t reduces identically to the flat concentric disk!
static inline float3 evaluateMobiusDiskPoint(
    float radius,
    float angle,
    constant MobiusDiskUniforms &u) {
  // Base concentric circular disk tilted toward the viewer
  float3 diskLocal = float3(radius * cos(angle), 0.0f, radius * sin(angle));
  float ct = cos(u.diskTilt);
  float st = sin(u.diskTilt);
  float3 p = float3(diskLocal.x, diskLocal.y * ct - diskLocal.z * st, diskLocal.y * st + diskLocal.z * ct);

  float tau = u.mobiusPhase;
  // Smooth conformal envelope `w` in [0, 1]: starts at 0 (pure flat concentric disk),
  // periodically untwists back through the flat disk, and blossoms into deep 3D Möbius circle foliations.
  float sEnv = sin(0.22f * tau);
  float w = smoothstep(0.0f, 1.0f, min(tau * 0.45f, 1.0f)) * (sEnv * sEnv);

  // Radially-dispersed 4D conformal phases: for each fixed `radius`, tauA/tauB/tauG are constant around
  // the entire ring so every ring remains a 100% exact 3D conformal circle by Liouville's theorem, while
  // inner, middle, and outer circles twist ~140 deg out of phase into sweeping 3D canal wings & horns!
  float tauA = tau - 0.88f * radius;
  float tauB = tau - 0.68f * radius;
  float tauG = tau - 0.54f * radius;

  float a = max(u.conformalScale, 0.25f);
  float r2 = dot(p, p);
  float invLift = 1.0f / (r2 + a * a);
  float4 q = float4((2.0f * a * invLift) * p, (r2 - a * a) * invLift);

  // Quadrature 4D SO(4) conformal rotations mixing (x, y, z) with inversion coordinate q.w
  float alpha = w * 1.36f * sin(0.57f * tauA);
  float ca = cos(alpha), sa = sin(alpha);
  q = float4(q.x, q.y * ca - q.w * sa, q.z, q.y * sa + q.w * ca);

  float beta = w * 1.22f * cos(0.41f * tauB);
  float cb = cos(beta), sb = sin(beta);
  q = float4(q.x * cb - q.w * sb, q.y, q.z, q.x * sb + q.w * cb);

  float gamma = w * 1.35f * sin(0.33f * tauG);
  float cg = cos(gamma), sg = sin(gamma);
  q = float4(q.x * cg - q.z * sg, q.y, q.x * sg + q.z * cg, q.w);

  // Hyperbolic Lorentz boost in SO+(4, 1) along a drifting 4D unit axis on S^3,
  // driving eccentric circle bunching on one side and wide fly-through conformal arches on the other.
  float eta = w * 0.68f * sin(0.49f * tauB + 0.60f);
  float4 rawAxis = float4(
      cos(0.31f * tauA),
      0.80f * sin(0.41f * tauB),
      sin(0.31f * tauG),
      0.38f * cos(0.35f * tauA));
  float axisLen = sqrt(max(dot(rawAxis, rawAxis), 1e-8f));
  float4 boostAxis = rawAxis / axisLen;

  // Compute cosh(eta) & sinh(eta) via exp for broad MSL compatibility
  float ep = exp(eta);
  float em = 1.0f / ep;
  float ch = 0.5f * (ep + em);
  float sh = 0.5f * (ep - em);
  float qDotU = dot(q, boostAxis);
  float4 qBoosted = (q + boostAxis * ((ch - 1.0f) * qDotU + sh)) / max(ch + qDotU * sh, 1e-4f);

  // Project back from S^3 to R^3; at w == 0 poleDamp == 1.0 recovers `p` identically,
  // while at w > 0 soft pole damping bounds sweeping outer circles within ~14m VR fly-through scale.
  float poleDamp = 1.0f - 0.08f * w;
  float denom = max(1.0f - poleDamp * qBoosted.w, 0.22f);
  float3 warped = (a / denom) * qBoosted.xyz;

  return warped + float3(u.sceneOffsetX, u.sceneOffsetY, u.sceneOffsetZ);
}

vertex MobiusDiskVertexOut mobiusDiskVertex(
    ushort amplificationID [[amplification_id]],
    const device MeshVertex *vertices [[buffer(0)]],
    constant MobiusDiskUniforms &u [[buffer(1)]],
    constant float4x4 *viewProjectionMatrices [[buffer(2)]],
    constant float4 *eyeWorldPositions [[buffer(3)]],
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]]) {
  MobiusDiskVertexOut out;
  uint views = max(u.layerCount, 1u);
  uint viewIndex = min(uint(amplificationID), views - 1u);

  // Exact O(1) closed-form ring lookup for N_k = 64 + 16 * k => prefix S(k) = 8 * k * (k + 7)
  float fID = float(instanceID);
  int kEst = int(floor(sqrt((fID + 98.0f) * 0.125f) - 3.5f));
  kEst = clamp(kEst, 0, int(u.ringCount) - 1);
  while (kEst + 1 < int(u.ringCount) && uint(8 * (kEst + 1) * (kEst + 8)) <= instanceID) {
    kEst += 1;
  }
  while (kEst > 0 && uint(8 * kEst * (kEst + 7)) > instanceID) {
    kEst -= 1;
  }

  uint ringIdx = uint(kEst);
  uint ringStart = 8u * ringIdx * (ringIdx + 7u);
  uint localIdx = instanceID - ringStart;
  uint particlesOnRing = u.innerRingParticles + u.ringParticleStep * ringIdx;

  float ringFrac = float(ringIdx) / float(max(u.ringCount - 1u, 1u));
  float radius = u.innerRadius + u.radialStep * float(ringIdx);

  // Differential Kepler-like orbital swirl across concentric rings
  float angularRate = 1.38f / sqrt(1.0f + 0.22f * float(ringIdx));
  float ringPhaseOffset = float(ringIdx) * 0.61803399f;
  float invN = 1.0f / float(max(particlesOnRing, 1u));
  float sCenter = fract(float(localIdx) * invN + u.flowPhase * angularRate + ringPhaseOffset);
  float dsHalf = 0.5f * invN;

  float angMinus = (sCenter - dsHalf) * 6.2831853f;
  float angCenter = sCenter * 6.2831853f;
  float angPlus = (sCenter + dsHalf) * 6.2831853f;

  float3 pMinus = evaluateMobiusDiskPoint(radius, angMinus, u);
  float3 centerPos = evaluateMobiusDiskPoint(radius, angCenter, u);
  float3 pPlus = evaluateMobiusDiskPoint(radius, angPlus, u);

  float3 delta = pPlus - pMinus;
  float localSpacing = max(length(delta), 1e-4f);
  float restingSpacing = (6.2831853f * radius) * invN;
  float conformalRatio = clamp(localSpacing / max(restingSpacing, 1e-4f), 0.15f, 4.0f);
  float3 forwardT = normalize(delta);

  // Smooth conformal normal from circle curvature vector (3D Möbius maps circles to exact 3D circles!)
  float3 curv = (pPlus - centerPos) - (centerPos - pMinus);
  curv -= forwardT * dot(curv, forwardT);
  float curvLen2 = dot(curv, curv);
  float3 fallbackRef = (abs(forwardT.y) < 0.9f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
  float3 baseUp = (curvLen2 > 1e-12f)
      ? (curv * rsqrt(curvLen2))
      : normalize(fallbackRef - forwardT * dot(fallbackRef, forwardT));
  float3 baseRight = cross(baseUp, forwardT);

  float rollAngle = mobiusHash01(instanceID * 3u + 13u) * 6.2831853f;
  float cr = cos(rollAngle);
  float sr = sin(rollAngle);
  float3 rightAxis = baseRight * cr + baseUp * sr;
  float3 upAxis = -baseRight * sr + baseUp * cr;

  bool isAccent = mobiusHash01(instanceID * 5u + 29u) < 0.032f;
  float rJitter = mobiusHash01(instanceID * 7u + 59u);
  float sizeJitter = isAccent
      ? (u.accentScaleMultiplier * mix(0.92f, 1.10f, rJitter))
      : mix(0.86f, 1.14f, rJitter);

  // Scale gently with conformal Jacobian while strictly preventing overlap in compressed Möbius throats
  float conformalScaleMod = clamp(pow(conformalRatio, 0.55f), 0.30f, 1.85f);
  float nominalLateral = u.baseScale * sizeJitter * conformalScaleMod;
  float nominalForward = nominalLateral * 1.24f;

  float maxAllowedForward = localSpacing * (isAccent ? 0.94f : 0.74f);
  float forwardScale = min(nominalForward, maxAllowedForward);
  float compression = (nominalForward > 1e-6f) ? (forwardScale / nominalForward) : 1.0f;
  float lateralScale = nominalLateral * mix(1.0f, compression, 0.85f);
  float effectiveStretch = max(forwardScale / max(lateralScale, 1e-6f), 0.25f);

  MeshVertex vtx = vertices[vertexID];
  float3 scaledLocal = float3(
      vtx.position.x * lateralScale,
      vtx.position.y * lateralScale,
      vtx.position.z * forwardScale);
  float3 worldPosition =
      centerPos + rightAxis * scaledLocal.x + upAxis * scaledLocal.y + forwardT * scaledLocal.z;

  float3 localAdjustedN =
      normalize(float3(vtx.normal.x, vtx.normal.y, vtx.normal.z / effectiveStretch));
  float3 worldNormal =
      normalize(rightAxis * localAdjustedN.x + upAxis * localAdjustedN.y + forwardT * localAdjustedN.z);

  out.position = viewProjectionMatrices[viewIndex] * float4(worldPosition, 1.0f);
  out.normal = worldNormal;
  out.worldPos = worldPosition;
  out.eyePos = eyeWorldPositions[viewIndex].xyz;
  out.ringNorm = ringFrac;
  out.conformalStretch = saturate((conformalRatio - 0.35f) / 2.2f);
  out.angleNorm = sCenter;
  out.accentFlag = isAccent ? 1.0f : 0.0f;
  return out;
}

fragment float4 mobiusDiskFragment(
    MobiusDiskVertexOut in [[stage_in]],
    constant MobiusDiskUniforms &u [[buffer(0)]]) {
  float3 normal = normalize(in.normal);
  float3 viewVec = in.eyePos - in.worldPos;
  float3 viewDir = (dot(viewVec, viewVec) > 1e-8f) ? normalize(viewVec) : float3(0.0f, 0.0f, 1.0f);

  float3 keyLight = normalize(float3(-0.24f, 0.90f, 0.36f));
  float3 fillLight = normalize(float3(0.60f, -0.44f, -0.66f));
  float ndotlKey = max(dot(normal, keyLight), 0.0f);
  float ndotlFill = max(dot(normal, fillLight), 0.0f);
  float3 halfVec = normalize(keyLight + viewDir);
  float spec = pow(max(dot(normal, halfVec), 0.0f), 56.0f);
  float fresnel = pow(1.0f - max(dot(normal, viewDir), 0.0f), 4.0f);

  // Concentric disk radial gradient: incandescent pearl-gold inner core -> turquoise-azure -> deep indigo rim,
  // modulated by conformal expansion/compression so Möbius distortion regions glow distinctly!
  float3 innerCore = float3(1.00f, 0.82f, 0.42f);
  float3 midDisk = float3(0.10f, 0.74f, 0.88f);
  float3 outerRim = float3(0.42f, 0.26f, 0.92f);

  float r = in.ringNorm;
  float3 radialColor = (r < 0.48f)
      ? mix(innerCore, midDisk, r / 0.48f)
      : mix(midDisk, outerRim, (r - 0.48f) / 0.52f);

  // Subtle concentric ring alternation so individual rings stand out crisply
  float ringBand = 0.5f + 0.5f * sin(in.ringNorm * 52.0f * 3.14159265f);
  radialColor = mix(radialColor * 0.86f, radialColor * 1.14f, ringBand);

  float3 stretchHighlight = float3(0.96f, 0.72f, 0.98f);
  float3 baseColor = mix(radialColor, stretchHighlight, in.conformalStretch * 0.30f) + abs(normal) * 0.18f;
  baseColor = mix(baseColor, float3(1.00f, 0.97f, 0.92f), in.accentFlag * 0.25f);

  float diffuse = 0.26f + 0.72f * ndotlKey + 0.22f * ndotlFill;
  float emissive = 0.08f + 0.14f * (1.0f - r) + 0.12f * in.conformalStretch + 0.14f * in.accentFlag;

  float3 color = baseColor * (diffuse + emissive)
      + spec * float3(0.98f, 0.98f, 1.00f) * (0.78f + 0.34f * in.accentFlag)
      + fresnel * mix(midDisk, stretchHighlight, in.conformalStretch) * 0.75f;
  return float4(color, 1.0f);
}
