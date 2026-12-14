#include <metal_stdlib>
using namespace metal;

struct MeshVertex {
  float3 position;
  float3 normal;
};

struct TrefoilManifoldUniforms {
  float time;
  float flowPhase;
  float rotationPhase;
  float baseScale;

  uint layerCount;
  uint sheetCount;
  uint curvesPerSheet;
  uint particlesPerCurve;

  float worldScale;
  float accentScaleMultiplier;
  float sceneOffsetX;
  float sceneOffsetY;

  float sceneOffsetZ;
  float tiltAngle;
  float reserved0;
  float reserved1;
};

struct TrefoilVertexOut {
  float4 position [[position]];
  float3 normal [[flat]];
  float3 worldPos;
  float3 eyePos [[flat]];
  float sheetNorm [[flat]];
  float shellNorm [[flat]];
  float knotPhase;
  float accentFlag [[flat]];
};

static inline uint trefoilPcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

static inline float trefoilHash01(uint seed) {
  return float(trefoilPcgHash(seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// Evaluates a point on a braided 3-ribbon (2, 3) Trefoil surface manifold in S^3 subset R^4,
// rotates it smoothly in 4D SO(4) so the 3 wide trefoil portals morph and breathe in 3D space,
// and projects stereographically into R^3 with 4 wide-open fly-through portals.
static inline float3 evaluateTrefoilManifoldPoint(
    float sheetFrac,
    float shellFrac,
    float theta,
    constant TrefoilManifoldUniforms &u) {
  // 3 braided ribbon wings twisted 2 full turns along the closed (2, 3) trefoil backbone (exact 2*pi closure!)
  float crossAngle = sheetFrac * 6.2831853f + 2.0f * theta + u.rotationPhase * 0.55f;
  float radialOffset = mix(0.045f, 0.245f, shellFrac);

  float chi = 0.7853982f + radialOffset * cos(crossAngle);
  float twistDelta = radialOffset * 1.18f * sin(crossAngle);

  float cChi = cos(chi);
  float sChi = sin(chi);

  float a1 = 3.0f * theta + twistDelta;
  float a2 = 2.0f * theta - twistDelta;
  float4 q = float4(cChi * cos(a1), cChi * sin(a1), sChi * cos(a2), sChi * sin(a2));

  // Smooth 4D SO(4) Clifford rotation morphing the 3 trefoil lobes in 4D without collapsing the central portal
  float rotA = 0.62f * sin(u.rotationPhase);
  float rotB = u.rotationPhase * 0.45f;
  float ca = cos(rotA), sa = sin(rotA);
  float cb = cos(rotB), sb = sin(rotB);

  float4 qRot1 = float4(
      q.x * ca - q.w * sa,
      q.y * cb - q.z * sb,
      q.y * sb + q.z * cb,
      q.x * sa + q.w * ca);

  // Soft-pole stereographic projection preserving wide-open trefoil arches (~9m span)
  float invDenom = u.worldScale / max(1.18f - 0.66f * qRot1.w, 0.36f);
  float3 p = qRot1.xyz * invDenom;

  float ct = cos(u.tiltAngle);
  float st = sin(u.tiltAngle);
  float3 tilted = float3(p.x, p.y * ct - p.z * st, p.y * st + p.z * ct);

  return tilted + float3(u.sceneOffsetX, u.sceneOffsetY, u.sceneOffsetZ);
}

vertex TrefoilVertexOut trefoilManifoldVertex(
    ushort amplificationID [[amplification_id]],
    const device MeshVertex *vertices [[buffer(0)]],
    constant TrefoilManifoldUniforms &u [[buffer(1)]],
    constant float4x4 *viewProjectionMatrices [[buffer(2)]],
    constant float4 *eyeWorldPositions [[buffer(3)]],
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]]) {
  TrefoilVertexOut out;
  uint views = max(u.layerCount, 1u);
  uint viewIndex = min(uint(amplificationID), views - 1u);

  uint perCurve = max(u.particlesPerCurve, 1u);
  uint perSheet = max(u.curvesPerSheet, 1u);
  uint totalSheets = max(u.sheetCount, 1u);

  uint curveGlobal = instanceID / perCurve;
  uint particleIdx = instanceID - curveGlobal * perCurve;
  uint sheetIdx = min(curveGlobal / perSheet, totalSheets - 1u);
  uint shellIdx = curveGlobal - sheetIdx * perSheet;

  float sheetFrac = float(sheetIdx) / float(max(totalSheets, 1u));
  float shellFrac = float(shellIdx) / float(max(perSheet - 1u, 1u));

  float invN = 1.0f / float(perCurve);
  float phaseOffset = trefoilHash01(curveGlobal * 19u + 11u);
  float speedMod = 0.88f + 0.24f * (1.0f - shellFrac);
  float sCenter = fract(float(particleIdx) * invN + u.flowPhase * speedMod + phaseOffset);
  float dsHalf = 0.5f * invN;

  float thMinus = (sCenter - dsHalf) * 6.2831853f;
  float thCenter = sCenter * 6.2831853f;
  float thPlus = (sCenter + dsHalf) * 6.2831853f;

  float3 pMinus = evaluateTrefoilManifoldPoint(sheetFrac, shellFrac, thMinus, u);
  float3 centerPos = evaluateTrefoilManifoldPoint(sheetFrac, shellFrac, thCenter, u);
  float3 pPlus = evaluateTrefoilManifoldPoint(sheetFrac, shellFrac, thPlus, u);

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

  float rollAngle = trefoilHash01(instanceID * 3u + 17u) * 6.2831853f;
  float cr = cos(rollAngle);
  float sr = sin(rollAngle);
  float3 rightAxis = baseRight * cr + baseUp * sr;
  float3 upAxis = -baseRight * sr + baseUp * cr;

  bool isAccent = trefoilHash01(instanceID * 5u + 37u) < 0.032f;
  float rJitter = trefoilHash01(instanceID * 7u + 53u);
  float sizeJitter = isAccent
      ? (u.accentScaleMultiplier * mix(0.92f, 1.10f, rJitter))
      : mix(0.86f, 1.14f, rJitter);

  float nominalLateral = u.baseScale * sizeJitter;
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
  out.sheetNorm = sheetFrac;
  out.shellNorm = shellFrac;
  out.knotPhase = sCenter;
  out.accentFlag = isAccent ? 1.0f : 0.0f;
  return out;
}

fragment float4 trefoilManifoldFragment(
    TrefoilVertexOut in [[stage_in]],
    constant TrefoilManifoldUniforms &u [[buffer(0)]]) {
  float3 normal = normalize(in.normal);
  float3 viewVec = in.eyePos - in.worldPos;
  float3 viewDir = (dot(viewVec, viewVec) > 1e-8f) ? normalize(viewVec) : float3(0.0f, 0.0f, 1.0f);

  float3 keyLight = normalize(float3(-0.26f, 0.88f, 0.38f));
  float3 fillLight = normalize(float3(0.60f, -0.44f, -0.67f));
  float ndotlKey = max(dot(normal, keyLight), 0.0f);
  float ndotlFill = max(dot(normal, fillLight), 0.0f);
  float3 halfVec = normalize(keyLight + viewDir);
  float spec = pow(max(dot(normal, halfVec), 0.0f), 56.0f);
  float fresnel = pow(1.0f - max(dot(normal, viewDir), 0.0f), 4.0f);

  // 3 distinct Seifert wing palettes: royal orchid-violet / starlight ice-cyan / luminous rose-gold
  float3 s0 = float3(0.56f, 0.28f, 0.96f);
  float3 s1 = float3(0.14f, 0.76f, 0.96f);
  float3 s2 = float3(0.98f, 0.44f, 0.68f);

  float3 sheetColor = (in.sheetNorm < 0.16f)
      ? s0
      : ((in.sheetNorm < 0.50f) ? s1 : s2);

  float edgeHighlight = pow(abs(in.shellNorm * 2.0f - 1.0f), 2.0f);
  sheetColor = mix(sheetColor, float3(1.00f, 0.88f, 0.68f), edgeHighlight * 0.40f);

  float3 baseColor = sheetColor + abs(normal) * 0.18f;
  baseColor = mix(baseColor, float3(0.98f, 0.97f, 1.00f), in.accentFlag * 0.25f);

  float diffuse = 0.26f + 0.72f * ndotlKey + 0.22f * ndotlFill;
  float emissive = 0.08f + 0.14f * edgeHighlight + 0.14f * in.accentFlag;

  float3 color = baseColor * (diffuse + emissive)
      + spec * float3(0.98f, 0.98f, 1.00f) * (0.78f + 0.34f * in.accentFlag)
      + fresnel * sheetColor * 0.75f;
  return float4(color, 1.0f);
}
