#include <metal_stdlib>
using namespace metal;

struct MeshVertex {
  float3 position;
  float3 normal;
};

struct BreatherSurfaceUniforms {
  float time;
  float flowPhase;
  float morphPhase;
  float baseScale;

  uint layerCount;
  uint ribCurveCount;
  uint meridianCurveCount;
  uint particlesPerCurve;

  float worldScale;
  float accentScaleMultiplier;
  float sceneOffsetX;
  float sceneOffsetY;

  float sceneOffsetZ;
  float yawAngle;
  float pitchAngle;
  float reserved0;
};

struct BreatherVertexOut {
  float4 position [[position]];
  float3 normal [[flat]];
  float3 worldPos;
  float3 eyePos [[flat]];
  float familyFlag [[flat]];
  float curveNorm [[flat]];
  float paramS;
  float accentFlag [[flat]];
};

static inline uint breatherPcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

static inline float breatherHash01(uint seed) {
  return float(breatherPcgHash(seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// Exact rational w = 5/6 (b = sqrt(11)/6) Sine-Gordon Bäcklund Breather Pseudospherical Surface (K = -1).
// Every transverse v-curve closes seamlessly over v in [0, 12*pi) into a 6-fluted cathedral star vault!
static inline float3 evaluateBreatherSurface(
    float uCoord,
    float vCoord,
    constant BreatherSurfaceUniforms &u) {
  const float w = 5.0f / 6.0f;
  const float b = 0.55277080f;  // sqrt(1 - (5/6)^2) = sqrt(11)/6
  const float w2 = 25.0f / 36.0f;
  const float b2 = 11.0f / 36.0f;

  float bu = clamp(b * uCoord, -6.0f, 6.0f);
  float ebu = exp(bu);
  float invEbu = 1.0f / ebu;
  float ch = 0.5f * (ebu + invEbu);
  float sh = 0.5f * (ebu - invEbu);

  float wv = w * vCoord;
  float sinV = sin(vCoord);
  float cosV = cos(vCoord);
  float sinWV = sin(wv);
  float cosWV = cos(wv);

  float denom = max(b * (w2 * ch * ch + b2 * sinWV * sinWV), 0.10f);
  float axial = -uCoord + (2.0f * w2 * ch * sh) / denom;
  float radX = (2.0f * w * ch * (-w * cosV * cosWV - sinV * sinWV)) / denom;
  float radY = (2.0f * w * ch * (-w * sinV * cosWV + cosV * sinWV)) / denom;

  // Gentle breathing helical torsion along the spindle axis (preserves exact 12*pi v-closure!)
  float twist = 0.14f * sin(u.morphPhase * 0.45f) * axial;
  float ct = cos(twist);
  float st = sin(twist);
  float3 p = float3(
      radX * ct - radY * st,
      radX * st + radY * ct,
      axial) * u.worldScale;

  // Frame orientation for comfortable VR viewing & fly-through down the vaulted gallery
  float cp = cos(u.pitchAngle);
  float sp = sin(u.pitchAngle);
  float3 pitched = float3(p.x, p.y * cp - p.z * sp, p.y * sp + p.z * cp);

  float cy = cos(u.yawAngle + 0.16f * sin(u.morphPhase * 0.25f));
  float sy = sin(u.yawAngle + 0.16f * sin(u.morphPhase * 0.25f));
  float3 rotated = float3(pitched.x * cy + pitched.z * sy, pitched.y, -pitched.x * sy + pitched.z * cy);

  return rotated + float3(u.sceneOffsetX, u.sceneOffsetY, u.sceneOffsetZ);
}

vertex BreatherVertexOut breatherSurfaceVertex(
    ushort amplificationID [[amplification_id]],
    const device MeshVertex *vertices [[buffer(0)]],
    constant BreatherSurfaceUniforms &u [[buffer(1)]],
    constant float4x4 *viewProjectionMatrices [[buffer(2)]],
    constant float4 *eyeWorldPositions [[buffer(3)]],
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]]) {
  BreatherVertexOut out;
  uint views = max(u.layerCount, 1u);
  uint viewIndex = min(uint(amplificationID), views - 1u);

  uint perCurve = max(u.particlesPerCurve, 1u);
  uint curveGlobal = instanceID / perCurve;
  uint particleIdx = instanceID - curveGlobal * perCurve;
  float invN = 1.0f / float(perCurve);
  float dsHalf = 0.5f * invN;

  bool isMeridian = (curveGlobal >= u.ribCurveCount);
  float phaseOffset = breatherHash01(curveGlobal * 17u + 5u);

  float3 pMinus;
  float3 centerPos;
  float3 pPlus;
  float curveFrac;
  float sCenter;
  float endTaper = 1.0f;

  const float kTwelvePi = 37.69911184f;
  float waveShift = u.morphPhase * 0.90f;

  if (!isMeridian) {
    // Family 0: 36 closed 6-petal fluted rose-window rib loops (particles circulate endlessly around v in [0, 12*pi))
    uint ribIdx = curveGlobal;
    curveFrac = float(ribIdx) / float(max(u.ribCurveCount - 1u, 1u));
    float uBase = mix(-3.35f, 3.35f, curveFrac) + 0.14f * sin(u.morphPhase * 0.7f + curveFrac * 6.2831853f);

    float dir = ((ribIdx & 1u) == 0u) ? 1.0f : -1.0f;
    sCenter = fract(float(particleIdx) * invN + dir * u.flowPhase * 0.75f + phaseOffset);

    float vMinus = (sCenter - dsHalf) * kTwelvePi + waveShift;
    float vCenter = sCenter * kTwelvePi + waveShift;
    float vPlus = (sCenter + dsHalf) * kTwelvePi + waveShift;

    pMinus = evaluateBreatherSurface(uBase, vMinus, u);
    centerPos = evaluateBreatherSurface(uBase, vCenter, u);
    pPlus = evaluateBreatherSurface(uBase, vPlus, u);
  } else {
    // Family 1: 24 orthogonal longitudinal helical meridian streams flowing down the 15m cathedral spindle
    uint merIdx = min(curveGlobal - u.ribCurveCount, max(u.meridianCurveCount, 1u) - 1u);
    curveFrac = float(merIdx) / float(max(u.meridianCurveCount, 1u));
    float vBase = curveFrac * kTwelvePi + waveShift;

    sCenter = fract(float(particleIdx) * invN + u.flowPhase * 1.15f + phaseOffset);
    endTaper = smoothstep(0.0f, 0.07f, sCenter) * smoothstep(1.0f, 0.93f, sCenter);

    float uMinus = mix(-3.65f, 3.65f, clamp(sCenter - dsHalf, 0.0f, 1.0f));
    float uCenter = mix(-3.65f, 3.65f, sCenter);
    float uPlus = mix(-3.65f, 3.65f, clamp(sCenter + dsHalf, 0.0f, 1.0f));

    pMinus = evaluateBreatherSurface(uMinus, vBase, u);
    centerPos = evaluateBreatherSurface(uCenter, vBase, u);
    pPlus = evaluateBreatherSurface(uPlus, vBase, u);
  }

  float3 delta = pPlus - pMinus;
  float localSpacing = max(length(delta), 1e-4f);
  float3 forwardT = (dot(delta, delta) > 1e-12f) ? normalize(delta) : float3(0.0f, 0.0f, 1.0f);

  float3 curv = (pPlus - centerPos) - (centerPos - pMinus);
  curv -= forwardT * dot(curv, forwardT);
  float curvLen2 = dot(curv, curv);
  float3 fallbackRef = (abs(forwardT.y) < 0.9f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
  float3 baseUp = (curvLen2 > 1e-12f)
      ? (curv * rsqrt(curvLen2))
      : normalize(fallbackRef - forwardT * dot(fallbackRef, forwardT));
  float3 baseRight = cross(baseUp, forwardT);

  float rollAngle = breatherHash01(instanceID * 3u + 23u) * 6.2831853f;
  float cr = cos(rollAngle);
  float sr = sin(rollAngle);
  float3 rightAxis = baseRight * cr + baseUp * sr;
  float3 upAxis = -baseRight * sr + baseUp * cr;

  bool isAccent = breatherHash01(instanceID * 5u + 41u) < 0.032f;
  float rJitter = breatherHash01(instanceID * 7u + 67u);
  float sizeJitter = isAccent
      ? (u.accentScaleMultiplier * mix(0.92f, 1.10f, rJitter))
      : mix(0.86f, 1.14f, rJitter);

  float nominalLateral = u.baseScale * sizeJitter * endTaper;
  float nominalForward = nominalLateral * 1.26f;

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
  out.familyFlag = isMeridian ? 1.0f : 0.0f;
  out.curveNorm = curveFrac;
  out.paramS = sCenter;
  out.accentFlag = isAccent ? 1.0f : 0.0f;
  return out;
}

fragment float4 breatherSurfaceFragment(
    BreatherVertexOut in [[stage_in]],
    constant BreatherSurfaceUniforms &u [[buffer(0)]]) {
  float3 normal = normalize(in.normal);
  float3 viewVec = in.eyePos - in.worldPos;
  float3 viewDir = (dot(viewVec, viewVec) > 1e-8f) ? normalize(viewVec) : float3(0.0f, 0.0f, 1.0f);

  float3 keyLight = normalize(float3(-0.24f, 0.90f, 0.36f));
  float3 fillLight = normalize(float3(0.60f, -0.42f, -0.68f));
  float ndotlKey = max(dot(normal, keyLight), 0.0f);
  float ndotlFill = max(dot(normal, fillLight), 0.0f);
  float3 halfVec = normalize(keyLight + viewDir);
  float spec = pow(max(dot(normal, halfVec), 0.0f), 56.0f);
  float fresnel = pow(1.0f - max(dot(normal, viewDir), 0.0f), 4.0f);

  // Two-tone orthogonal weave: emerald-teal -> sapphire fluted transverse ribs vs. warm amber-champagne meridians
  float centerWeight = 1.0f - abs(in.curveNorm * 2.0f - 1.0f);
  float3 ribColor = mix(float3(0.12f, 0.56f, 0.88f), float3(0.10f, 0.82f, 0.66f), centerWeight);
  float3 meridianColor = mix(float3(0.98f, 0.58f, 0.32f), float3(1.00f, 0.88f, 0.52f),
                             0.5f + 0.5f * sin(in.curveNorm * 6.2831853f));

  float3 streamColor = (in.familyFlag < 0.5f) ? ribColor : meridianColor;
  float3 baseColor = streamColor + abs(normal) * 0.18f;
  baseColor = mix(baseColor, float3(0.98f, 0.98f, 0.95f), in.accentFlag * 0.25f);

  float diffuse = 0.26f + 0.72f * ndotlKey + 0.22f * ndotlFill;
  float emissive = 0.08f + 0.12f * centerWeight + 0.14f * in.accentFlag;

  float3 color = baseColor * (diffuse + emissive)
      + spec * float3(0.98f, 0.97f, 0.92f) * (0.78f + 0.34f * in.accentFlag)
      + fresnel * streamColor * 0.75f;
  return float4(color, 1.0f);
}
