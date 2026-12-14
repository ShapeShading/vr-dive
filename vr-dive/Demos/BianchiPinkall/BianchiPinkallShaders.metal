#include <metal_stdlib>
using namespace metal;

struct MeshVertex {
  float3 position;
  float3 normal;
};

struct BianchiPinkallUniforms {
  float time;
  float flowPhase;
  float morphPhase;
  float baseScale;

  uint layerCount;
  uint fiberCount;
  uint petalRingCount;
  uint particlesPerCurve;

  float worldScale;
  float accentScaleMultiplier;
  float sceneOffsetX;
  float sceneOffsetY;

  float sceneOffsetZ;
  float tiltAngle;
  float petalCount;
  float reserved0;
};

struct BianchiPinkallVertexOut {
  float4 position [[position]];
  float3 normal [[flat]];
  float3 worldPos;
  float3 eyePos [[flat]];
  float familyFlag [[flat]];
  float curveNorm [[flat]];
  float paramPhase;
  float accentFlag [[flat]];
};

static inline uint bpPcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

static inline float bpHash01(uint seed) {
  return float(bpPcgHash(seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// Evaluates a point on Ulrich Pinkall's intrinsically flat (K == 0) corrugated Hopf torus in S^3,
// lifted from a closed n-petal sinusoidal wave curve on the base 2-sphere S^2.
static inline float3 evaluateBianchiPinkallPoint(
    float alpha,
    float psi,
    constant BianchiPinkallUniforms &u) {
  float tau = u.morphPhase;
  float n = max(u.petalCount, 2.0f);

  // Closed n-petal flower curve in the northern-mid hemisphere of S^2 (theta in [0.68, 1.48]),
  // opening a crystal-clear central fly-through eye surrounded by 5 corrugated Villarceau petals!
  float petalAmp = 0.34f + 0.08f * sin(0.62f * tau);
  float theta = 1.08f + petalAmp * cos(n * alpha + tau);
  float phi = alpha + 0.14f * sin(n * alpha + tau);

  float halfTheta = 0.5f * theta;
  float c = cos(halfTheta);
  float s = sin(halfTheta);

  // Exact 2*pi-periodic Hopf lift into S^3 subset R^4
  float sumAng = psi + 0.5f * phi;
  float diffAng = psi - 0.5f * phi;
  float4 q = float4(c * cos(sumAng), c * sin(sumAng), s * cos(diffAng), s * sin(diffAng));

  // Gentle 4D SO(4) breathing keeping the central lotus atrium wide open
  float rot4D = 0.24f * sin(0.55f * tau);
  float cr = cos(rot4D), sr = sin(rot4D);
  float4 qRot = float4(q.x, q.y * cr - q.w * sr, q.z, q.y * sr + q.w * cr);

  // Soft-pole stereographic projection into R^3
  float invDenom = u.worldScale / max(1.16f - 0.72f * qRot.w, 0.28f);
  float3 p = qRot.xyz * invDenom;

  float ct = cos(u.tiltAngle);
  float st = sin(u.tiltAngle);
  float3 tilted = float3(p.x, p.y * ct - p.z * st, p.y * st + p.z * ct);

  return tilted + float3(u.sceneOffsetX, u.sceneOffsetY, u.sceneOffsetZ);
}

static inline float3 sampleBianchiPinkallCurve(
    bool isPetalRing,
    float curveFrac,
    float sParam,
    constant BianchiPinkallUniforms &u) {
  if (!isPetalRing) {
    // Family 0: 48 pairwise-disjoint Villarceau Hopf fiber circles (fixed alpha on S^2, psi in [0, 2*pi))
    float alpha = curveFrac * 6.2831853f;
    float psi = sParam * 6.2831853f;
    return evaluateBianchiPinkallPoint(alpha, psi, u);
  } else {
    // Family 1: 18 closed 4-lobed lotus cross-section rings with exact +0.5*alpha Berry-holonomy closure!
    float alpha = sParam * 6.2831853f;
    float psi = curveFrac * 6.2831853f + 0.5f * alpha;
    return evaluateBianchiPinkallPoint(alpha, psi, u);
  }
}

vertex BianchiPinkallVertexOut bianchiPinkallVertex(
    ushort amplificationID [[amplification_id]],
    const device MeshVertex *vertices [[buffer(0)]],
    constant BianchiPinkallUniforms &u [[buffer(1)]],
    constant float4x4 *viewProjectionMatrices [[buffer(2)]],
    constant float4 *eyeWorldPositions [[buffer(3)]],
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]]) {
  BianchiPinkallVertexOut out;
  uint views = max(u.layerCount, 1u);
  uint viewIndex = min(uint(amplificationID), views - 1u);

  uint perCurve = max(u.particlesPerCurve, 1u);
  uint curveIdx = instanceID / perCurve;
  uint particleIdx = instanceID - curveIdx * perCurve;

  bool isPetalRing = (curveIdx >= u.fiberCount);
  uint localCurveIdx = isPetalRing ? (curveIdx - u.fiberCount) : curveIdx;
  uint familyCount = isPetalRing ? max(u.petalRingCount, 1u) : max(u.fiberCount, 1u);
  float curveFrac = float(localCurveIdx) / float(familyCount);

  float invN = 1.0f / float(perCurve);
  float phaseOffset = bpHash01(curveIdx * 19u + 7u);
  float flowDir = isPetalRing ? -0.78f : 1.0f;
  float sCenter = fract(float(particleIdx) * invN + u.flowPhase * flowDir + phaseOffset);
  float dsHalf = 0.5f * invN;

  float3 pMinus = sampleBianchiPinkallCurve(isPetalRing, curveFrac, sCenter - dsHalf, u);
  float3 centerPos = sampleBianchiPinkallCurve(isPetalRing, curveFrac, sCenter, u);
  float3 pPlus = sampleBianchiPinkallCurve(isPetalRing, curveFrac, sCenter + dsHalf, u);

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

  float rollAngle = bpHash01(instanceID * 3u + 13u) * 6.2831853f;
  float cr = cos(rollAngle);
  float sr = sin(rollAngle);
  float3 rightAxis = baseRight * cr + baseUp * sr;
  float3 upAxis = -baseRight * sr + baseUp * cr;

  bool isAccent = bpHash01(instanceID * 5u + 31u) < 0.032f;
  float rJitter = bpHash01(instanceID * 7u + 53u);
  float sizeJitter = isAccent
      ? (u.accentScaleMultiplier * mix(0.92f, 1.10f, rJitter))
      : mix(0.86f, 1.14f, rJitter);

  float nominalLateral = u.baseScale * sizeJitter * (isPetalRing ? 0.96f : 1.0f);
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
  out.familyFlag = isPetalRing ? 1.0f : 0.0f;
  out.curveNorm = curveFrac;
  out.paramPhase = sCenter;
  out.accentFlag = isAccent ? 1.0f : 0.0f;
  return out;
}

fragment float4 bianchiPinkallFragment(
    BianchiPinkallVertexOut in [[stage_in]],
    constant BianchiPinkallUniforms &u [[buffer(0)]]) {
  float3 normal = normalize(in.normal);
  float3 viewVec = in.eyePos - in.worldPos;
  float3 viewDir = (dot(viewVec, viewVec) > 1e-8f) ? normalize(viewVec) : float3(0.0f, 0.0f, 1.0f);

  float3 keyLight = normalize(float3(-0.28f, 0.88f, 0.38f));
  float3 fillLight = normalize(float3(0.62f, -0.44f, -0.65f));
  float ndotlKey = max(dot(normal, keyLight), 0.0f);
  float ndotlFill = max(dot(normal, fillLight), 0.0f);
  float3 halfVec = normalize(keyLight + viewDir);
  float spec = pow(max(dot(normal, halfVec), 0.0f), 56.0f);
  float fresnel = pow(1.0f - max(dot(normal, viewDir), 0.0f), 4.0f);

  // n-petal corrugated lotus palette: jade-cyan -> sapphire-azure -> orchid-violet along the petals,
  // crossed by warm champagne-gold flower cross-section rings!
  float nPetals = max(u.petalCount, 2.0f);
  float petalWave = 0.5f + 0.5f * cos(in.curveNorm * 6.2831853f * nPetals);
  float3 fiberJade = float3(0.08f, 0.86f, 0.80f);
  float3 fiberOrchid = float3(0.78f, 0.30f, 0.96f);
  float3 fiberColor = mix(fiberJade, fiberOrchid, petalWave);

  float3 petalGold = mix(float3(1.00f, 0.80f, 0.34f), float3(1.00f, 0.50f, 0.68f),
                         0.5f + 0.5f * sin(in.paramPhase * 6.2831853f * nPetals));
  float3 baseHue = mix(fiberColor, petalGold, in.familyFlag);

  float3 baseColor = baseHue + abs(normal) * 0.18f;
  baseColor = mix(baseColor, float3(1.00f, 0.98f, 0.94f), in.accentFlag * 0.25f);

  float diffuse = 0.26f + 0.72f * ndotlKey + 0.22f * ndotlFill;
  float emissive = 0.09f + 0.10f * in.familyFlag + 0.14f * in.accentFlag;

  float3 color = baseColor * (diffuse + emissive)
      + spec * float3(0.98f, 0.98f, 1.00f) * (0.78f + 0.34f * in.accentFlag)
      + fresnel * baseHue * 0.75f;
  return float4(color, 1.0f);
}
