#include <metal_stdlib>
using namespace metal;

struct MeshVertex {
  float3 position;
  float3 normal;
};

struct EnneperMinimalUniforms {
  float time;
  float flowPhase;
  float bonnetPhase;
  float baseScale;

  uint layerCount;
  uint seamLoopCount;
  uint radialLoopCount;
  uint particlesPerCurve;

  float worldScale;
  float accentScaleMultiplier;
  float sceneOffsetX;
  float sceneOffsetY;

  float sceneOffsetZ;
  float tiltAngle;
  float yawRatePhase;
  float reserved0;
};

struct EnneperMinimalVertexOut {
  float4 position [[position]];
  float3 normal [[flat]];
  float3 worldPos;
  float3 eyePos [[flat]];
  float familyFlag [[flat]];
  float radialNorm;
  float saddleHeight;
  float accentFlag [[flat]];
};

static inline uint enneperPcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

static inline float enneperHash01(uint seed) {
  return float(enneperPcgHash(seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// Exact Weierstrass-Bonnet Associate Family of the Order-2 Enneper Minimal Surface (f(z)=1, g(z)=z^2).
// For EVERY Bonnet angle `beta`, mean curvature H == 0 identically AND the first fundamental form
// ds^2 = 0.25 * (1 + r^4)^2 * (dr^2 + r^2 dphi^2) is invariant (pure isometric bending without stretching!).
static inline float3 evaluateBonnetEnneperSurface(
    float r,
    float phi,
    constant EnneperMinimalUniforms &u) {
  float beta = u.bonnetPhase;
  float r2 = r * r;
  float r3 = r2 * r;
  float r5 = r3 * r2;

  float x = 0.5f * (r * cos(phi + beta) - 0.2f * r5 * cos(5.0f * phi + beta));
  float y = 0.5f * (-r * sin(phi + beta) - 0.2f * r5 * sin(5.0f * phi + beta));
  float z = (r3 / 3.0f) * cos(3.0f * phi + beta);

  // Map minimal-surface z to vertical Y in Vision Pro world space, preserving exact 1:1:1 minimal metric!
  float3 p = float3(x, z, y) * u.worldScale;

  float cy = cos(u.yawRatePhase), sy = sin(u.yawRatePhase);
  float3 yawed = float3(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy);

  float ct = cos(u.tiltAngle);
  float st = sin(u.tiltAngle);
  float3 tilted = float3(yawed.x, yawed.y * ct - yawed.z * st, yawed.y * st + yawed.z * ct);

  return tilted + float3(u.sceneOffsetX, u.sceneOffsetY, u.sceneOffsetZ);
}

static inline float3 sampleEnneperCurve(
    bool isRadialLoop,
    float curveFrac,
    float sParam,
    thread float &outRadialNorm,
    constant EnneperMinimalUniforms &u) {
  if (!isRadialLoop) {
    // Family 0: 32 closed 6-wave minimal seam rings (r fixed in [0.18, 1.04], phi in [0, 2*pi))
    float r = mix(0.18f, 1.04f, pow(curveFrac, 0.88f));
    float phi = sParam * 6.2831853f;
    outRadialNorm = saturate((r - 0.18f) / 0.86f);
    return evaluateBonnetEnneperSurface(r, phi, u);
  } else {
    // Family 1: 30 smooth C^infty closed radial-petal loops gliding from inner throat to outer saddle rim & back
    float ang = sParam * 6.2831853f;
    float r = 0.61f + 0.43f * cos(ang);
    float phi = curveFrac * 6.2831853f + 0.105f * sin(ang);
    outRadialNorm = saturate((r - 0.18f) / 0.86f);
    return evaluateBonnetEnneperSurface(r, phi, u);
  }
}

vertex EnneperMinimalVertexOut enneperMinimalVertex(
    ushort amplificationID [[amplification_id]],
    const device MeshVertex *vertices [[buffer(0)]],
    constant EnneperMinimalUniforms &u [[buffer(1)]],
    constant float4x4 *viewProjectionMatrices [[buffer(2)]],
    constant float4 *eyeWorldPositions [[buffer(3)]],
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]]) {
  EnneperMinimalVertexOut out;
  uint views = max(u.layerCount, 1u);
  uint viewIndex = min(uint(amplificationID), views - 1u);

  uint perCurve = max(u.particlesPerCurve, 1u);
  uint curveIdx = instanceID / perCurve;
  uint particleIdx = instanceID - curveIdx * perCurve;

  bool isRadialLoop = (curveIdx >= u.seamLoopCount);
  uint localCurve = isRadialLoop ? (curveIdx - u.seamLoopCount) : curveIdx;
  uint familyTotal = isRadialLoop ? max(u.radialLoopCount, 1u) : max(u.seamLoopCount - 1u, 1u);
  float curveFrac = float(localCurve) / float(familyTotal);

  float invN = 1.0f / float(perCurve);
  float phaseOffset = enneperHash01(curveIdx * 19u + 9u);
  float flowSpeed = isRadialLoop ? 0.84f : (1.16f - 0.34f * curveFrac);
  float sCenter = fract(float(particleIdx) * invN + u.flowPhase * flowSpeed + phaseOffset);
  float dsHalf = 0.5f * invN;

  float rDummy0 = 0.0f, rCenter = 0.0f, rDummy1 = 0.0f;
  float3 pMinus = sampleEnneperCurve(isRadialLoop, curveFrac, sCenter - dsHalf, rDummy0, u);
  float3 centerPos = sampleEnneperCurve(isRadialLoop, curveFrac, sCenter, rCenter, u);
  float3 pPlus = sampleEnneperCurve(isRadialLoop, curveFrac, sCenter + dsHalf, rDummy1, u);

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

  float rollAngle = enneperHash01(instanceID * 3u + 15u) * 6.2831853f;
  float cr = cos(rollAngle);
  float sr = sin(rollAngle);
  float3 rightAxis = baseRight * cr + baseUp * sr;
  float3 upAxis = -baseRight * sr + baseUp * cr;

  bool isAccent = enneperHash01(instanceID * 5u + 37u) < 0.032f;
  float rJitter = enneperHash01(instanceID * 7u + 61u);
  float sizeJitter = isAccent
      ? (u.accentScaleMultiplier * mix(0.92f, 1.10f, rJitter))
      : mix(0.86f, 1.14f, rJitter);

  float nominalLateral = u.baseScale * sizeJitter * (isRadialLoop ? 0.94f : 1.0f);
  float nominalForward = nominalLateral * 1.26f;

  // Inner rings have smaller circumference; localSpacing cap guarantees crisp zero-overlap inner rings!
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
  out.familyFlag = isRadialLoop ? 1.0f : 0.0f;
  out.radialNorm = rCenter;
  out.saddleHeight = saturate((worldPosition.y - u.sceneOffsetY + 2.4f) / 4.8f);
  out.accentFlag = isAccent ? 1.0f : 0.0f;
  return out;
}

fragment float4 enneperMinimalFragment(
    EnneperMinimalVertexOut in [[stage_in]],
    constant EnneperMinimalUniforms &u [[buffer(0)]]) {
  float3 normal = normalize(in.normal);
  float3 viewVec = in.eyePos - in.worldPos;
  float3 viewDir = (dot(viewVec, viewVec) > 1e-8f) ? normalize(viewVec) : float3(0.0f, 0.0f, 1.0f);

  float3 keyLight = normalize(float3(-0.25f, 0.89f, 0.37f));
  float3 fillLight = normalize(float3(0.61f, -0.44f, -0.66f));
  float ndotlKey = max(dot(normal, keyLight), 0.0f);
  float ndotlFill = max(dot(normal, fillLight), 0.0f);
  float3 halfVec = normalize(keyLight + viewDir);
  float spec = pow(max(dot(normal, halfVec), 0.0f), 56.0f);
  float fresnel = pow(1.0f - max(dot(normal, viewDir), 0.0f), 4.0f);

  // Iridescent soap-film minimal blossom palette:
  // luminous pearl-emerald center -> turquoise-cerulean mid petals -> rose-magenta & golden saddle crests
  float3 coreMint = float3(0.18f, 0.92f, 0.76f);
  float3 midAzure = float3(0.22f, 0.58f, 0.98f);
  float3 rimMagenta = float3(0.96f, 0.36f, 0.72f);

  float r = in.radialNorm;
  float3 seamColor = (r < 0.5f)
      ? mix(coreMint, midAzure, r * 2.0f)
      : mix(midAzure, rimMagenta, (r - 0.5f) * 2.0f);
  seamColor = mix(seamColor, float3(1.00f, 0.84f, 0.44f), in.saddleHeight * 0.28f);

  float3 ribGold = mix(float3(1.00f, 0.86f, 0.54f), float3(0.64f, 0.92f, 1.00f), 1.0f - r);
  float3 baseHue = mix(seamColor, ribGold, in.familyFlag * 0.75f);

  float3 baseColor = baseHue + abs(normal) * 0.18f;
  baseColor = mix(baseColor, float3(1.00f, 0.98f, 0.94f), in.accentFlag * 0.25f);

  float diffuse = 0.26f + 0.72f * ndotlKey + 0.22f * ndotlFill;
  float emissive = 0.09f + 0.10f * (1.0f - r) + 0.14f * in.accentFlag;

  float3 color = baseColor * (diffuse + emissive)
      + spec * float3(0.98f, 0.98f, 1.00f) * (0.78f + 0.34f * in.accentFlag)
      + fresnel * baseHue * 0.78f;
  return float4(color, 1.0f);
}
