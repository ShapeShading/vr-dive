#include <metal_stdlib>
using namespace metal;

struct MeshVertex {
  float3 position;
  float3 normal;
};

struct BoysSurfaceUniforms {
  float time;
  float flowPhase;
  float morphPhase;
  float baseScale;

  uint layerCount;
  uint ribbonRingCount;
  uint projectiveLineCount;
  uint particlesPerCurve;

  float worldScale;
  float accentScaleMultiplier;
  float sceneOffsetX;
  float sceneOffsetY;

  float sceneOffsetZ;
  float tiltAngle;
  float yawPhase;
  float reserved0;
};

struct BoysSurfaceVertexOut {
  float4 position [[position]];
  float3 normal [[flat]];
  float3 worldPos;
  float3 eyePos [[flat]];
  float familyFlag [[flat]];
  float curveNorm [[flat]];
  float lobeSector;
  float accentFlag [[flat]];
};

static inline uint boysPcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

static inline float boysHash01(uint seed) {
  return float(boysPcgHash(seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static inline float2 boysCmul(float2 a, float2 b) {
  return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Singularity-free |D(w)|-factored Bryant-Kusner Willmore immersion of RP^2 in R^3 (|w| <= 1).
// At the 3 roots of D(w) = w^6 + sqrt(5) w^3 - 1 = 0, (x, y, z) -> (0, 0, 0) (the triple point)
// analytically with g1^2 + g2^2 + g3^2 >= 1.93 everywhere on the unit disk!
// On the boundary |w| == 1, P(-w) == P(w) identically (real projective antipodal identification).
static inline float3 evaluateBryantKusnerBoys(
    float2 wIn,
    constant BoysSurfaceUniforms &u) {
  float tau = u.morphPhase;

  // Slow internal projective wave glide w -> w * exp(i * 0.45 * tau) shifting ribbons through the 3 hoods
  float cRot = cos(0.45f * tau), sRot = sin(0.45f * tau);
  float2 w = boysCmul(wIn, float2(cRot, sRot));

  float2 w2 = boysCmul(w, w);
  float2 w3 = boysCmul(w2, w);
  float2 w4 = boysCmul(w2, w2);
  float2 w6 = boysCmul(w3, w3);

  float2 D = float2(w6.x + 2.23606798f * w3.x - 1.0f, w6.y + 2.23606798f * w3.y);
  float absD = sqrt(D.x * D.x + D.y * D.y);
  float2 dHatConj = (absD > 1e-6f) ? float2(D.x / absD, -D.y / absD) : float2(1.0f, 0.0f);

  float2 oneMinusW4 = float2(1.0f - w4.x, -w4.y);
  float2 onePlusW4 = float2(1.0f + w4.x, w4.y);
  float2 onePlusW6 = float2(1.0f + w6.x, w6.y);

  float2 u1 = boysCmul(boysCmul(w, oneMinusW4), dHatConj);
  float2 u2 = boysCmul(boysCmul(w, onePlusW4), dHatConj);
  float2 u3 = boysCmul(onePlusW6, dHatConj);

  // Smoothly breathing Kusner inversion shift around the canonical Willmore optimum d = 0.50
  float dShift = 0.50f + 0.11f * sin(0.62f * tau);

  float g1 = -1.5f * u1.y;
  float g2 = -1.5f * u2.x;
  float g3 = u3.y - dShift * absD;

  float denom = max(g1 * g1 + g2 * g2 + g3 * g3, 1e-5f);
  float invScale = absD / denom;

  // Center vertical z-centroid (+0.62) and map z -> vertical Y so the 3 Oberwolfach hoods soar upright
  float3 p = float3(g1 * invScale, g3 * invScale + 0.62f, g2 * invScale) * u.worldScale;

  float cy = cos(u.yawPhase), sy = sin(u.yawPhase);
  float3 yawed = float3(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy);

  float ct = cos(u.tiltAngle);
  float st = sin(u.tiltAngle);
  float3 tilted = float3(yawed.x, yawed.y * ct - yawed.z * st, yawed.y * st + yawed.z * ct);

  return tilted + float3(u.sceneOffsetX, u.sceneOffsetY, u.sceneOffsetZ);
}

static inline float3 sampleBoysCurve(
    bool isProjectiveLine,
    float curveFrac,
    float sParam,
    thread float &outSector,
    constant BoysSurfaceUniforms &u) {
  if (!isProjectiveLine) {
    // Family 0: 34 closed non-orientable Möbius/projective rings (rho in [0.18, 1.00], theta in [0, 2*pi))
    float rho = mix(0.18f, 1.00f, curveFrac);
    float theta = sParam * 6.2831853f;
    outSector = fract(sParam * 3.0f);
    return evaluateBryantKusnerBoys(float2(rho * cos(theta), rho * sin(theta)), u);
  } else {
    // Family 1: 24 closed antipodal RP^2 geodesic lines!
    // Because P(-e^{i*alpha}) == P(+e^{i*alpha}) seamlessly on RP^2, t = 2*s - 1 in [-1, +1]
    // traces a single C^infty closed projective loop passing right through all 3 hoods!
    float alpha = curveFrac * 3.14159265f;
    float sWrapped = fract(sParam);
    float t = 2.0f * sWrapped - 1.0f;
    outSector = fract(curveFrac * 3.0f);
    return evaluateBryantKusnerBoys(float2(t * cos(alpha), t * sin(alpha)), u);
  }
}

vertex BoysSurfaceVertexOut boysSurfaceVertex(
    ushort amplificationID [[amplification_id]],
    const device MeshVertex *vertices [[buffer(0)]],
    constant BoysSurfaceUniforms &u [[buffer(1)]],
    constant float4x4 *viewProjectionMatrices [[buffer(2)]],
    constant float4 *eyeWorldPositions [[buffer(3)]],
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]]) {
  BoysSurfaceVertexOut out;
  uint views = max(u.layerCount, 1u);
  uint viewIndex = min(uint(amplificationID), views - 1u);

  uint perCurve = max(u.particlesPerCurve, 1u);
  uint curveIdx = instanceID / perCurve;
  uint particleIdx = instanceID - curveIdx * perCurve;

  bool isProjectiveLine = (curveIdx >= u.ribbonRingCount);
  uint localCurve = isProjectiveLine ? (curveIdx - u.ribbonRingCount) : curveIdx;
  uint familyTotal = isProjectiveLine
      ? max(u.projectiveLineCount, 1u)
      : max(u.ribbonRingCount - 1u, 1u);
  float curveFrac = float(localCurve) / float(familyTotal);

  float invN = 1.0f / float(perCurve);
  float phaseOffset = boysHash01(curveIdx * 23u + 13u);
  float flowSpeed = isProjectiveLine ? 0.88f : (1.12f - 0.26f * curveFrac);
  float sCenter = fract(float(particleIdx) * invN + u.flowPhase * flowSpeed + phaseOffset);
  float dsHalf = 0.5f * invN;

  float sec0 = 0.0f, secCenter = 0.0f, sec1 = 0.0f;
  float3 pMinus = sampleBoysCurve(isProjectiveLine, curveFrac, sCenter - dsHalf, sec0, u);
  float3 centerPos = sampleBoysCurve(isProjectiveLine, curveFrac, sCenter, secCenter, u);
  float3 pPlus = sampleBoysCurve(isProjectiveLine, curveFrac, sCenter + dsHalf, sec1, u);

  float3 delta = pPlus - pMinus;
  float localSpacing = max(length(delta), 1e-4f);
  float3 forwardT = normalize(delta);

  float3 curv = (pPlus - centerPos) - (centerPos - pMinus);
  curv -= forwardT * dot(curv, forwardT);
  float curvLen2 = dot(curv, curv);
  float3 fallbackRef = (abs(forwardT.y) < 0.9f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
  float3 baseUp = (curvLen2 > 1e-12f)
      ? (curv * rsqrt(curvLen2))
      : normalize(fallbackRef - forwardT * dot(fallbackRef, forwardT));
  float3 baseRight = cross(baseUp, forwardT);

  float rollAngle = boysHash01(instanceID * 3u + 19u) * 6.2831853f;
  float cr = cos(rollAngle);
  float sr = sin(rollAngle);
  float3 rightAxis = baseRight * cr + baseUp * sr;
  float3 upAxis = -baseRight * sr + baseUp * cr;

  bool isAccent = boysHash01(instanceID * 5u + 43u) < 0.032f;
  float rJitter = boysHash01(instanceID * 7u + 67u);
  float sizeJitter = isAccent
      ? (u.accentScaleMultiplier * mix(0.92f, 1.10f, rJitter))
      : mix(0.86f, 1.14f, rJitter);

  float nominalLateral = u.baseScale * sizeJitter * (isProjectiveLine ? 0.95f : 1.0f);
  float nominalForward = nominalLateral * 1.26f;

  // Strict non-overlap cap keeps crystals crisp even as three sheets pass near the central triple point!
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
  out.familyFlag = isProjectiveLine ? 1.0f : 0.0f;
  out.curveNorm = curveFrac;
  out.lobeSector = secCenter;
  out.accentFlag = isAccent ? 1.0f : 0.0f;
  return out;
}

fragment float4 boysSurfaceFragment(
    BoysSurfaceVertexOut in [[stage_in]],
    constant BoysSurfaceUniforms &u [[buffer(0)]]) {
  float3 normal = normalize(in.normal);
  float3 viewVec = in.eyePos - in.worldPos;
  float3 viewDir = (dot(viewVec, viewVec) > 1e-8f) ? normalize(viewVec) : float3(0.0f, 0.0f, 1.0f);

  float3 keyLight = normalize(float3(-0.26f, 0.89f, 0.37f));
  float3 fillLight = normalize(float3(0.61f, -0.44f, -0.66f));
  float ndotlKey = max(dot(normal, keyLight), 0.0f);
  float ndotlFill = max(dot(normal, fillLight), 0.0f);
  float3 halfVec = normalize(keyLight + viewDir);
  float spec = pow(max(dot(normal, halfVec), 0.0f), 56.0f);
  float fresnel = pow(1.0f - max(dot(normal, viewDir), 0.0f), 4.0f);

  // Vivid 3-fold Oberwolfach sculpture palette: sapphire-cyan hood, rose-magenta hood, and royal-violet hood,
  // with the central non-orientable Möbius core ribbon glowing in warm amber-gold!
  float ang = in.lobeSector * 6.2831853f;
  float3 c0 = float3(0.08f, 0.80f, 0.98f);
  float3 c1 = float3(0.98f, 0.34f, 0.70f);
  float3 c2 = float3(0.54f, 0.32f, 0.98f);

  float s0 = max(cos(ang), 0.0f);
  float s1 = max(cos(ang - 2.0943951f), 0.0f);
  float s2 = max(cos(ang - 4.1887902f), 0.0f);
  float wSum = max(s0 + s1 + s2, 1e-4f);
  float3 ribbonColor = (c0 * s0 + c1 * s1 + c2 * s2) / wSum;
  ribbonColor = mix(ribbonColor, float3(1.00f, 0.82f, 0.36f), pow(in.curveNorm, 3.0f) * 0.65f);

  float3 lineColor = mix(float3(1.00f, 0.78f, 0.38f), float3(0.32f, 0.88f, 1.00f), in.curveNorm);
  float3 baseHue = mix(ribbonColor, lineColor, in.familyFlag * 0.78f);

  float3 baseColor = baseHue + abs(normal) * 0.18f;
  baseColor = mix(baseColor, float3(1.00f, 0.98f, 0.94f), in.accentFlag * 0.25f);

  float diffuse = 0.26f + 0.72f * ndotlKey + 0.22f * ndotlFill;
  float emissive = 0.08f + 0.10f * pow(in.curveNorm, 3.0f) + 0.14f * in.accentFlag;

  float3 color = baseColor * (diffuse + emissive)
      + spec * float3(0.98f, 0.98f, 1.00f) * (0.78f + 0.34f * in.accentFlag)
      + fresnel * baseHue * 0.76f;
  return float4(color, 1.0f);
}
