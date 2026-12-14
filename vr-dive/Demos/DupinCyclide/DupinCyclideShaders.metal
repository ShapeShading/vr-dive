#include <metal_stdlib>
using namespace metal;

struct MeshVertex {
  float3 position;
  float3 normal;
};

struct DupinCyclideUniforms {
  float time;
  float flowPhase;
  float morphPhase;
  float baseScale;

  uint layerCount;
  uint meridianCount;
  uint parallelCount;
  uint villarceauCount;

  uint particlesPerCircle;
  float worldScale;
  float accentScaleMultiplier;
  float sceneOffsetX;

  float sceneOffsetY;
  float sceneOffsetZ;
  float tiltAngle;
  float yawAngle;
};

struct DupinCyclideVertexOut {
  float4 position [[position]];
  float3 normal [[flat]];
  float3 worldPos;
  float3 eyePos [[flat]];
  float familyIndex [[flat]];
  float circleNorm [[flat]];
  float phaseAlongCircle;
  float accentFlag [[flat]];
};

static inline uint dupinPcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

static inline float dupinHash01(uint seed) {
  return float(dupinPcgHash(seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// Exact construction of Pierre-Charles Dupin's elliptic ring cyclide via 3D spherical inversion of a
// ring torus T_{R, r}, guaranteeing by Liouville's & Dupin's theorems that ALL THREE curve families
// (meridian curvature lines, parallel curvature lines, AND bitangent Villarceau circles!) are 100%
// exact coplanar 3D geometric circles on the same Dupin cyclide!
static inline float3 invertTorusToDupinCyclide(
    float3 torusPt,
    constant DupinCyclideUniforms &u) {
  float tau = u.morphPhase;

  // Off-axis inversion center C outside the torus (R = 1.0, r <= 0.44 => outer rim <= 1.44 < C.x)
  // so ||torusPt - C|| >= 0.44 everywhere — smooth, nonsingular crescent-horned Dupin cyclide!
  float cx = 1.98f + 0.24f * sin(0.68f * tau);
  float3 invCenter = float3(cx, 0.0f, 0.18f * cos(0.47f * tau));
  float invRadius2 = 2.55f;

  float3 diff = torusPt - invCenter;
  float dist2 = max(dot(diff, diff), 0.08f);
  float3 inverted = invCenter + (invRadius2 / dist2) * diff;

  // Re-center the inverted cyclide around the origin (centroid of [cx - K^2/(cx-1.4), cx - K^2/(cx+1.4)])
  float midX = cx - 0.5f * invRadius2 * (1.0f / (cx - 1.0f) + 1.0f / (cx + 1.0f));
  float3 p = float3(inverted.x - midX, inverted.z, inverted.y) * u.worldScale;

  float yaw = u.yawAngle + 0.30f * sin(0.36f * tau);
  float cy = cos(yaw), sy = sin(yaw);
  float3 yawed = float3(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy);

  float ct = cos(u.tiltAngle);
  float st = sin(u.tiltAngle);
  float3 tilted = float3(yawed.x, yawed.y * ct - yawed.z * st, yawed.y * st + yawed.z * ct);

  return tilted + float3(u.sceneOffsetX, u.sceneOffsetY, u.sceneOffsetZ);
}

static inline float3 sampleDupinCircle(
    uint familyID,
    float circleFrac,
    float sParam,
    constant DupinCyclideUniforms &u) {
  float tau = u.morphPhase;
  float R = 1.0f;
  float r = 0.40f + 0.04f * cos(0.53f * tau);
  float ang = sParam * 6.2831853f;
  float fixedAng = circleFrac * 6.2831853f;

  float3 torusPt;
  if (familyID == 0u) {
    // Family 0: Meridian curvature circles on T_{R,r} -> exact meridian curvature circles on Dupin cyclide
    float rad = R + r * cos(ang);
    torusPt = float3(rad * cos(fixedAng), rad * sin(fixedAng), r * sin(ang));
  } else if (familyID == 1u) {
    // Family 1: Parallel curvature circles on T_{R,r} -> exact parallel curvature circles on Dupin cyclide
    float rad = R + r * cos(fixedAng);
    torusPt = float3(rad * cos(ang), rad * sin(ang), r * sin(fixedAng));
  } else {
    // Family 2: Exact Villarceau bitangent circles on T_{R,r} (radius R in plane rho*z - r*x_loc = 0)!
    float rho = sqrt(max(R * R - r * r, 1e-4f));
    float xLoc = rho * cos(ang);
    float yLoc = r + R * sin(ang);
    float zLoc = r * cos(ang);
    float cf = cos(fixedAng), sf = sin(fixedAng);
    torusPt = float3(xLoc * cf - yLoc * sf, xLoc * sf + yLoc * cf, zLoc);
  }
  return invertTorusToDupinCyclide(torusPt, u);
}

vertex DupinCyclideVertexOut dupinCyclideVertex(
    ushort amplificationID [[amplification_id]],
    const device MeshVertex *vertices [[buffer(0)]],
    constant DupinCyclideUniforms &u [[buffer(1)]],
    constant float4x4 *viewProjectionMatrices [[buffer(2)]],
    constant float4 *eyeWorldPositions [[buffer(3)]],
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]]) {
  DupinCyclideVertexOut out;
  uint views = max(u.layerCount, 1u);
  uint viewIndex = min(uint(amplificationID), views - 1u);

  uint perCircle = max(u.particlesPerCircle, 1u);
  uint circleGlobal = instanceID / perCircle;
  uint particleIdx = instanceID - circleGlobal * perCircle;

  uint familyID = 0u;
  uint localCircle = circleGlobal;
  uint familyTotal = max(u.meridianCount, 1u);
  if (circleGlobal >= u.meridianCount + u.parallelCount) {
    familyID = 2u;
    localCircle = circleGlobal - (u.meridianCount + u.parallelCount);
    familyTotal = max(u.villarceauCount, 1u);
  } else if (circleGlobal >= u.meridianCount) {
    familyID = 1u;
    localCircle = circleGlobal - u.meridianCount;
    familyTotal = max(u.parallelCount, 1u);
  }

  float circleFrac = float(localCircle) / float(familyTotal);
  float invN = 1.0f / float(perCircle);
  float phaseOffset = dupinHash01(circleGlobal * 23u + 11u);
  float speedDir = (familyID == 1u) ? -0.86f : ((familyID == 2u) ? 1.12f : 1.0f);
  float sCenter = fract(float(particleIdx) * invN + u.flowPhase * speedDir + phaseOffset);
  float dsHalf = 0.5f * invN;

  float3 pMinus = sampleDupinCircle(familyID, circleFrac, sCenter - dsHalf, u);
  float3 centerPos = sampleDupinCircle(familyID, circleFrac, sCenter, u);
  float3 pPlus = sampleDupinCircle(familyID, circleFrac, sCenter + dsHalf, u);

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

  float rollAngle = dupinHash01(instanceID * 3u + 17u) * 6.2831853f;
  float cr = cos(rollAngle);
  float sr = sin(rollAngle);
  float3 rightAxis = baseRight * cr + baseUp * sr;
  float3 upAxis = -baseRight * sr + baseUp * cr;

  bool isAccent = dupinHash01(instanceID * 5u + 41u) < 0.032f;
  float rJitter = dupinHash01(instanceID * 7u + 59u);
  float sizeJitter = isAccent
      ? (u.accentScaleMultiplier * mix(0.92f, 1.10f, rJitter))
      : mix(0.86f, 1.14f, rJitter);

  float nominalLateral = u.baseScale * sizeJitter;
  float nominalForward = nominalLateral * 1.26f;

  // Strict local-spacing guard prevents overlap inside the slender crescent pinch throat!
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
  out.familyIndex = float(familyID);
  out.circleNorm = circleFrac;
  out.phaseAlongCircle = sCenter;
  out.accentFlag = isAccent ? 1.0f : 0.0f;
  return out;
}

fragment float4 dupinCyclideFragment(
    DupinCyclideVertexOut in [[stage_in]],
    constant DupinCyclideUniforms &u [[buffer(0)]]) {
  float3 normal = normalize(in.normal);
  float3 viewVec = in.eyePos - in.worldPos;
  float3 viewDir = (dot(viewVec, viewVec) > 1e-8f) ? normalize(viewVec) : float3(0.0f, 0.0f, 1.0f);

  float3 keyLight = normalize(float3(-0.26f, 0.89f, 0.36f));
  float3 fillLight = normalize(float3(0.60f, -0.45f, -0.66f));
  float ndotlKey = max(dot(normal, keyLight), 0.0f);
  float ndotlFill = max(dot(normal, fillLight), 0.0f);
  float3 halfVec = normalize(keyLight + viewDir);
  float spec = pow(max(dot(normal, halfVec), 0.0f), 56.0f);
  float fresnel = pow(1.0f - max(dot(normal, viewDir), 0.0f), 4.0f);

  // Triaxial architectural 3-circle palette:
  // Family 0 (meridians): celestial turquoise-cyan
  // Family 1 (parallels): warm amber-bronze
  // Family 2 (Villarceau diagonals): luminous amethyst-rose
  float3 cMeridian = mix(float3(0.08f, 0.78f, 0.92f), float3(0.24f, 0.56f, 0.98f),
                         0.5f + 0.5f * cos(in.circleNorm * 6.2831853f));
  float3 cParallel = mix(float3(1.00f, 0.76f, 0.32f), float3(0.98f, 0.52f, 0.28f),
                         0.5f + 0.5f * sin(in.circleNorm * 6.2831853f));
  float3 cVillarceau = mix(float3(0.86f, 0.36f, 0.94f), float3(1.00f, 0.58f, 0.76f),
                           0.5f + 0.5f * cos(in.phaseAlongCircle * 6.2831853f));

  float3 familyColor = (in.familyIndex < 0.5f)
      ? cMeridian
      : ((in.familyIndex < 1.5f) ? cParallel : cVillarceau);

  float3 baseColor = familyColor + abs(normal) * 0.18f;
  baseColor = mix(baseColor, float3(1.00f, 0.98f, 0.94f), in.accentFlag * 0.25f);

  float diffuse = 0.26f + 0.72f * ndotlKey + 0.22f * ndotlFill;
  float emissive = 0.08f + ((in.familyIndex > 1.5f) ? 0.08f : 0.0f) + 0.14f * in.accentFlag;

  float3 color = baseColor * (diffuse + emissive)
      + spec * float3(0.98f, 0.98f, 1.00f) * (0.78f + 0.34f * in.accentFlag)
      + fresnel * familyColor * 0.75f;
  return float4(color, 1.0f);
}
