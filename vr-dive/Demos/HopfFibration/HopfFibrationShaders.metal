#include <metal_stdlib>
using namespace metal;

struct MeshVertex {
  float3 position;
  float3 normal;
};

struct HopfFibrationUniforms {
  float time;
  float flowPhase;
  float controlPhase;
  float baseScale;

  uint layerCount;
  uint fiberLayers;
  uint fibersPerLayer;
  uint particlesPerFiber;

  float worldScale;
  float accentScaleMultiplier;
  float sceneOffsetX;
  float sceneOffsetY;

  float sceneOffsetZ;
  float tiltAngle;
  float reserved0;
  float reserved1;
};

struct HopfVertexOut {
  float4 position [[position]];
  float3 normal [[flat]];
  float3 worldPos;
  float3 eyePos [[flat]];
  float layerNorm [[flat]];
  float fiberNorm [[flat]];
  float phaseAlongCircle;
  float accentFlag [[flat]];
};

static inline uint hopfPcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

static inline float hopfHash01(uint seed) {
  return float(hopfPcgHash(seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// Evaluates a point on Hopf fiber (theta, phi) at fiber phase `psi` in [0, 2*pi),
// stereographically projected from S^3 \ {(0,0,0,1)} into R^3 and tilted for VR fly-through.
static inline float3 evaluateHopfPoint(
    float theta,
    float phi,
    float psi,
    constant HopfFibrationUniforms &u) {
  float halfTheta = 0.5f * theta;
  float ct = cos(halfTheta);
  float st = sin(halfTheta);
  float halfPhi = 0.5f * phi;
  float sumAng = psi + halfPhi;
  float diffAng = psi - halfPhi;

  float q0 = ct * cos(sumAng);
  float q1 = ct * sin(sumAng);
  float q2 = st * cos(diffAng);
  float q3 = st * sin(diffAng);

  // Since theta <= 1.82 rad, st <= 0.789 => 1.04 - q3 >= 0.251 (strictly bounded, pairwise disjoint circles).
  float invDenom = u.worldScale / max(1.04f - q3, 0.15f);
  float3 p = float3(q0 * invDenom, q2 * invDenom, q1 * invDenom);

  // Gentle X-axis tilt + slow global precession so nested Clifford tori open toward the viewer
  float ca = cos(u.tiltAngle + 0.14f * sin(u.controlPhase * 0.45f));
  float sa = sin(u.tiltAngle + 0.14f * sin(u.controlPhase * 0.45f));
  float3 tilted = float3(p.x, p.y * ca - p.z * sa, p.y * sa + p.z * ca);
  return tilted + float3(u.sceneOffsetX, u.sceneOffsetY, u.sceneOffsetZ);
}

vertex HopfVertexOut hopfFibrationVertex(
    ushort amplificationID [[amplification_id]],
    const device MeshVertex *vertices [[buffer(0)]],
    constant HopfFibrationUniforms &u [[buffer(1)]],
    constant float4x4 *viewProjectionMatrices [[buffer(2)]],
    constant float4 *eyeWorldPositions [[buffer(3)]],
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]]) {
  HopfVertexOut out;
  uint views = max(u.layerCount, 1u);
  uint viewIndex = min(uint(amplificationID), views - 1u);

  uint perFiber = max(u.particlesPerFiber, 1u);
  uint perLayer = max(u.fibersPerLayer, 1u);
  uint totalLayers = max(u.fiberLayers, 1u);

  uint fiberGlobal = instanceID / perFiber;
  uint particleIndex = instanceID - fiberGlobal * perFiber;
  uint layerIdx = min(fiberGlobal / perLayer, totalLayers - 1u);
  uint fiberInLayer = fiberGlobal - layerIdx * perLayer;

  // Base-S^2 control point (theta, phi) organized in 4 strictly separated latitude bands.
  // Control points drift and morph ~17x slower than particle circulation along each circle!
  const float baseThetas[4] = {0.42f, 0.78f, 1.16f, 1.56f};
  float baseTheta = baseThetas[min(layerIdx, 3u)];
  float layerFrac = float(layerIdx) / float(max(totalLayers - 1u, 1u));
  float azBase = (float(fiberInLayer) / float(perLayer)) * 6.2831853f;

  float ctrl = u.controlPhase;
  float phi = azBase
      + ctrl * (0.95f - 0.32f * float(layerIdx))
      + 0.22f * sin(ctrl * 0.7f + float(layerIdx) * 1.3f) * cos(2.0f * azBase);

  // Petal wave amplitude <= 0.10 keeps adjacent latitude bands strictly separated on S^2 (zero fiber intersection!)
  float rosetteAmp = 0.10f * sin(ctrl * 0.55f + float(layerIdx) * 0.8f);
  float theta = baseTheta
      + rosetteAmp * cos(3.0f * azBase + ctrl * 1.1f)
      + 0.04f * cos(ctrl * 0.4f + float(layerIdx) * 1.7f);

  // Fast particle stream along the exact Hopf circle fiber
  float invN = 1.0f / float(perFiber);
  float fiberPhaseOffset = hopfHash01(fiberGlobal * 13u + 7u);
  float layerSpeedRatio = 0.88f + 0.14f * float(layerIdx);
  float sCenter = fract(float(particleIndex) * invN + u.flowPhase * layerSpeedRatio + fiberPhaseOffset);
  float dsHalf = 0.5f * invN;

  float psiMinus = (sCenter - dsHalf) * 6.2831853f;
  float psiCenter = sCenter * 6.2831853f;
  float psiPlus = (sCenter + dsHalf) * 6.2831853f;

  float3 pMinus = evaluateHopfPoint(theta, phi, psiMinus, u);
  float3 centerPos = evaluateHopfPoint(theta, phi, psiCenter, u);
  float3 pPlus = evaluateHopfPoint(theta, phi, psiPlus, u);

  float3 delta = pPlus - pMinus;
  float localSpacing = max(length(delta), 1e-4f);
  float3 forwardT = normalize(delta);

  // Curvature normal of the 3D circle provides a smooth, twist-free frame around every Villarceau ring
  float3 curv = (pPlus - centerPos) - (centerPos - pMinus);
  curv -= forwardT * dot(curv, forwardT);
  float curvLen2 = dot(curv, curv);
  float3 fallbackRef = (abs(forwardT.y) < 0.9f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
  float3 baseUp = (curvLen2 > 1e-12f)
      ? (curv * rsqrt(curvLen2))
      : normalize(fallbackRef - forwardT * dot(fallbackRef, forwardT));
  float3 baseRight = cross(baseUp, forwardT);

  float rollAngle = hopfHash01(instanceID * 3u + 19u) * 6.2831853f;
  float cr = cos(rollAngle);
  float sr = sin(rollAngle);
  float3 rightAxis = baseRight * cr + baseUp * sr;
  float3 upAxis = -baseRight * sr + baseUp * cr;

  bool isAccent = hopfHash01(instanceID * 5u + 31u) < 0.032f;
  float rJitter = hopfHash01(instanceID * 7u + 47u);
  float sizeJitter = isAccent
      ? (u.accentScaleMultiplier * mix(0.92f, 1.10f, rJitter))
      : mix(0.86f, 1.14f, rJitter);

  float nominalLateral = u.baseScale * sizeJitter * (0.85f + 0.30f * layerFrac);
  float nominalForward = nominalLateral * 1.24f;

  // Stereographic Jacobian non-overlap guard: keeps crystals cleanly separated even inside tight inner tori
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
  out.layerNorm = layerFrac;
  out.fiberNorm = float(fiberInLayer) / float(perLayer);
  out.phaseAlongCircle = sCenter;
  out.accentFlag = isAccent ? 1.0f : 0.0f;
  return out;
}

fragment float4 hopfFibrationFragment(
    HopfVertexOut in [[stage_in]],
    constant HopfFibrationUniforms &u [[buffer(0)]]) {
  float3 normal = normalize(in.normal);
  float3 viewVec = in.eyePos - in.worldPos;
  float3 viewDir = (dot(viewVec, viewVec) > 1e-8f) ? normalize(viewVec) : float3(0.0f, 0.0f, 1.0f);

  float3 keyLight = normalize(float3(-0.26f, 0.88f, 0.40f));
  float3 fillLight = normalize(float3(0.62f, -0.40f, -0.67f));
  float ndotlKey = max(dot(normal, keyLight), 0.0f);
  float ndotlFill = max(dot(normal, fillLight), 0.0f);
  float3 halfVec = normalize(keyLight + viewDir);
  float spec = pow(max(dot(normal, halfVec), 0.0f), 56.0f);
  float fresnel = pow(1.0f - max(dot(normal, viewDir), 0.0f), 4.0f);

  // 4 distinct nested torus layer palettes: warm gold core -> coral-rose -> aurora cyan -> royal cobalt-violet
  float3 c0 = float3(1.00f, 0.80f, 0.34f);
  float3 c1 = float3(0.96f, 0.38f, 0.64f);
  float3 c2 = float3(0.14f, 0.78f, 0.88f);
  float3 c3 = float3(0.36f, 0.42f, 0.96f);

  float t = clamp(in.layerNorm * 3.0f, 0.0f, 3.0f);
  float3 layerColor = (t < 1.0f)
      ? mix(c0, c1, t)
      : ((t < 2.0f) ? mix(c1, c2, t - 1.0f) : mix(c2, c3, t - 2.0f));

  // Subtle azimuth & traveling pulse shimmer along each Villarceau circle
  float azTint = 0.5f + 0.5f * sin(in.fiberNorm * 6.2831853f);
  layerColor = mix(layerColor, layerColor.zyx * 0.85f + 0.25f, azTint * 0.18f);
  float pulse = pow(0.5f + 0.5f * cos((in.phaseAlongCircle - in.fiberNorm) * 6.2831853f), 6.0f);

  float3 baseColor = layerColor + abs(normal) * 0.18f;
  baseColor = mix(baseColor, float3(0.98f, 0.96f, 1.00f), pulse * 0.28f + in.accentFlag * 0.24f);

  float diffuse = 0.26f + 0.72f * ndotlKey + 0.22f * ndotlFill;
  float emissive = 0.08f + 0.18f * pulse + 0.14f * in.accentFlag;

  float3 color = baseColor * (diffuse + emissive)
      + spec * float3(0.98f, 0.98f, 1.00f) * (0.78f + 0.32f * in.accentFlag)
      + fresnel * layerColor * 0.72f;
  return float4(color, 1.0f);
}
