#include <metal_stdlib>
using namespace metal;

struct MeshVertex {
  float3 position;
  float3 normal;
};

struct AttractorRingNode {
  float4 positionAndSpeed;
  float4 tangentScaledAndArc;
  float4 normalAndStream;
};

struct AttractorStreamUniforms {
  float time;
  float headFraction;
  float particleNodeStep;
  float baseScale;

  int headNodeIndex;
  uint ringMask;
  uint streamCount;
  uint particlesPerStream;

  uint totalParticles;
  uint layerCount;
  float accentScaleMultiplier;
  float velocityStretch;

  float tailFadeParticles;
  float headFadeParticles;
  float reserved0;
  float reserved1;
};

struct LorenzVertexOut {
  float4 position [[position]];
  float3 normal [[flat]];
  float3 worldPos;
  float3 eyePos [[flat]];
  float speedNorm;
  float streamPhase [[flat]];
  float streamProgress;
  float accentFlag [[flat]];
  float birthGlow;
};

static inline uint lorenzPcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

static inline float lorenzHash01(uint seed) {
  return float(lorenzPcgHash(seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

vertex LorenzVertexOut lorenzVertexShader(
    ushort amplificationID [[amplification_id]],
    const device MeshVertex *vertices [[buffer(0)]],
    const device AttractorRingNode *ringNodes [[buffer(1)]],
    constant AttractorStreamUniforms &uniforms [[buffer(2)]],
    constant float4x4 *viewProjectionMatrices [[buffer(3)]],
    constant float4 *eyeWorldPositions [[buffer(4)]],
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]]) {
  LorenzVertexOut out;
  uint layers = max(uniforms.layerCount, 1u);
  uint viewIndex = min(uint(amplificationID), layers - 1u);

  uint safeTotal = max(uniforms.totalParticles, 1u);
  uint clampedID = min(instanceID, safeTotal - 1u);
  uint perStream = max(uniforms.particlesPerStream, 1u);
  uint streamIndex = min(clampedID / perStream, max(uniforms.streamCount, 1u) - 1u);
  uint localIndex = clampedID - streamIndex * perStream;

  float lag = float(localIndex) * uniforms.particleNodeStep;
  float rel = uniforms.headFraction - lag;
  float qFloor = floor(rel);
  int q = int(qFloor);
  float xi = clamp(rel - qFloor, 0.0f, 1.0f);
  int n0 = uniforms.headNodeIndex + q;
  uint streamBase = streamIndex * (uniforms.ringMask + 1u);

  // Special emission-time handling (`n0 < 0`): particles whose emission time has not arrived yet
  // gather compactly around the origin point `node[0]` and emerge one by one as `n0` crosses 0.
  if (n0 < 0) {
    float waitNodes = float(-n0) - xi;
    float maxReservoirWait = 16.0f * uniforms.particleNodeStep;
    if (waitNodes > maxReservoirWait) {
      out.position = float4(0.0f, 0.0f, -2.0f, 1.0f);
      out.normal = float3(0.0f, 1.0f, 0.0f);
      out.worldPos = float3(0.0f);
      out.eyePos = eyeWorldPositions[viewIndex].xyz;
      out.speedNorm = 0.0f;
      out.streamPhase = 0.0f;
      out.streamProgress = 0.0f;
      out.accentFlag = 0.0f;
      out.birthGlow = 0.0f;
      return out;
    }

    AttractorRingNode originNode = ringNodes[streamBase + 0u];
    float uWait = saturate(waitNodes / max(maxReservoirWait, 1e-4f));
    float smoothU = smoothstep(0.0f, 1.0f, uWait);

    float fibIdx = float(localIndex & 31u) + 0.5f;
    float zFib = 1.0f - 2.0f * (fibIdx / 32.0f);
    float rFib = sqrt(max(0.0f, 1.0f - zFib * zFib));
    float phiFib = fibIdx * 2.39996323f + uniforms.time * 0.85f + float(streamIndex) * 0.785398f;
    float3 shellDir = float3(rFib * cos(phiFib), zFib, rFib * sin(phiFib));
    float shellRadius = uniforms.baseScale * 2.4f * smoothU;

    float3 centerPos = originNode.positionAndSpeed.xyz + shellDir * shellRadius;
    float3 rawTangent = originNode.tangentScaledAndArc.xyz;
    float3 forwardT = (dot(rawTangent, rawTangent) > 1e-12f)
        ? normalize(rawTangent)
        : float3(0.0f, 0.0f, 1.0f);
    float3 fallbackRef = (abs(forwardT.y) < 0.9f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 baseUp = normalize(fallbackRef - forwardT * dot(fallbackRef, forwardT));
    float3 baseRight = cross(baseUp, forwardT);

    float rollAngle = lorenzHash01(clampedID * 3u + 11u) * 6.2831853f;
    float cr = cos(rollAngle);
    float sr = sin(rollAngle);
    float3 rightAxis = baseRight * cr + baseUp * sr;
    float3 upAxis = -baseRight * sr + baseUp * cr;

    float waitScale = uniforms.baseScale * (0.44f + 0.28f * (1.0f - smoothU));
    MeshVertex vtx = vertices[vertexID];
    float3 scaledLocal = vtx.position * waitScale;
    float3 worldPosition =
        centerPos + rightAxis * scaledLocal.x + upAxis * scaledLocal.y + forwardT * scaledLocal.z;
    float3 worldNormal =
        normalize(rightAxis * vtx.normal.x + upAxis * vtx.normal.y + forwardT * vtx.normal.z);

    out.position = viewProjectionMatrices[viewIndex] * float4(worldPosition, 1.0f);
    out.normal = worldNormal;
    out.worldPos = worldPosition;
    out.eyePos = eyeWorldPositions[viewIndex].xyz;
    out.speedNorm = originNode.positionAndSpeed.w;
    out.streamPhase = originNode.normalAndStream.w;
    out.streamProgress = 0.0f;
    out.accentFlag = 1.0f;
    out.birthGlow = 1.0f;
    return out;
  }

  // Emerged trajectory evaluation (`n0 >= 0`): C^1 Cubic Hermite dense output along Float64 RK4 orbit.
  int mask = int(uniforms.ringMask);
  uint slot0 = uint(n0 & mask);
  uint slot1 = uint((n0 + 1) & mask);

  AttractorRingNode node0 = ringNodes[streamBase + slot0];
  AttractorRingNode node1 = ringNodes[streamBase + slot1];

  float xi2 = xi * xi;
  float xi3 = xi2 * xi;
  float h00 = 2.0f * xi3 - 3.0f * xi2 + 1.0f;
  float h10 = xi3 - 2.0f * xi2 + xi;
  float h01 = -2.0f * xi3 + 3.0f * xi2;
  float h11 = xi3 - xi2;

  float3 p0 = node0.positionAndSpeed.xyz;
  float3 p1 = node1.positionAndSpeed.xyz;
  float3 m0 = node0.tangentScaledAndArc.xyz;
  float3 m1 = node1.tangentScaledAndArc.xyz;

  float3 centerPos = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1;

  float dh00 = 6.0f * xi2 - 6.0f * xi;
  float dh10 = 3.0f * xi2 - 4.0f * xi + 1.0f;
  float dh01 = -6.0f * xi2 + 6.0f * xi;
  float dh11 = 3.0f * xi2 - 2.0f * xi;
  float3 hermiteDeriv = dh00 * p0 + dh10 * m0 + dh01 * p1 + dh11 * m1;

  float derivLen2 = dot(hermiteDeriv, hermiteDeriv);
  float derivLen = sqrt(max(derivLen2, 1e-12f));
  float3 chord = p1 - p0;
  float3 rawTangent = (derivLen2 > 1e-12f)
      ? hermiteDeriv
      : ((dot(chord, chord) > 1e-12f) ? chord : float3(0.0f, 0.0f, 1.0f));
  float3 forwardT = normalize(rawTangent);

  float3 blendedN = mix(node0.normalAndStream.xyz, node1.normalAndStream.xyz, xi);
  blendedN -= forwardT * dot(blendedN, forwardT);
  float nLen2 = dot(blendedN, blendedN);
  float3 fallbackRef = (abs(forwardT.y) < 0.9f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
  float3 baseUp = (nLen2 > 1e-10f)
      ? (blendedN * rsqrt(nLen2))
      : normalize(fallbackRef - forwardT * dot(fallbackRef, forwardT));
  float3 baseRight = cross(baseUp, forwardT);

  float rollAngle = lorenzHash01(clampedID * 3u + 11u) * 6.2831853f;
  float cr = cos(rollAngle);
  float sr = sin(rollAngle);
  float3 rightAxis = baseRight * cr + baseUp * sr;
  float3 upAxis = -baseRight * sr + baseUp * cr;

  float speedNorm = saturate(mix(node0.positionAndSpeed.w, node1.positionAndSpeed.w, xi));
  float rAccent = lorenzHash01(clampedID * 5u + 29u);
  float rJitter = lorenzHash01(clampedID * 7u + 53u);
  bool isAccent = rAccent < 0.030f;
  float sizeJitter = isAccent
      ? (uniforms.accentScaleMultiplier * mix(0.92f, 1.10f, rJitter))
      : mix(0.86f, 1.14f, rJitter);

  float nodesSinceBirth = float(min(n0, 1024)) + xi;
  float emergeGrow = mix(0.50f, 1.0f, smoothstep(0.0f, 3.0f, nodesSinceBirth));
  float headTaper = mix(0.50f, 1.0f, smoothstep(0.0f, uniforms.headFadeParticles, float(localIndex)));
  float remaining = float(max(int(perStream) - 1 - int(localIndex), 0));
  float tailTaper = smoothstep(0.0f, uniforms.tailFadeParticles, remaining);

  float nominalLateral = uniforms.baseScale * sizeJitter * emergeGrow * headTaper * tailTaper;
  float nominalStretch = 1.0f + uniforms.velocityStretch * speedNorm;
  float nominalForward = nominalLateral * nominalStretch;

  // Local neighbor spacing guard: ensures consecutive crystals maintain clean breathing room
  // and never pile up into large-area overlaps even in low-velocity saddle turns.
  float localSpacing = max(derivLen * uniforms.particleNodeStep, 1e-4f);
  float maxAllowedForward = localSpacing * (isAccent ? 0.96f : 0.76f);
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
  out.speedNorm = speedNorm;
  out.streamPhase = node0.normalAndStream.w;
  out.streamProgress = float(localIndex) / float(perStream);
  out.accentFlag = isAccent ? 1.0f : 0.0f;
  out.birthGlow = exp(-nodesSinceBirth * 0.12f);
  return out;
}

fragment float4 lorenzFragmentShader(
    LorenzVertexOut in [[stage_in]],
    constant AttractorStreamUniforms &uniforms [[buffer(0)]]) {
  float3 normal = normalize(in.normal);
  float3 viewVec = in.eyePos - in.worldPos;
  float3 viewDir = (dot(viewVec, viewVec) > 1e-8f) ? normalize(viewVec) : float3(0.0f, 0.0f, 1.0f);

  float3 keyLight = normalize(float3(-0.28f, 0.88f, 0.38f));
  float3 fillLight = normalize(float3(0.62f, -0.42f, -0.66f));

  float ndotlKey = max(dot(normal, keyLight), 0.0f);
  float ndotlFill = max(dot(normal, fillLight), 0.0f);
  float3 halfVec = normalize(keyLight + viewDir);
  float spec = pow(max(dot(normal, halfVec), 0.0f), 56.0f);
  float fresnel = pow(1.0f - max(dot(normal, viewDir), 0.0f), 4.0f);

  float hueWave = 0.5f + 0.5f * sin(in.streamPhase * 6.2831853f + 0.4f);
  float3 deepWing = mix(float3(0.12f, 0.34f, 0.86f), float3(0.08f, 0.62f, 0.92f), hueWave);
  float3 fastSwoop = float3(0.72f, 0.92f, 1.00f);
  float3 headGold = float3(1.00f, 0.88f, 0.66f);

  float headGlow = max(exp(-in.streamProgress * 18.0f), in.birthGlow * 0.85f);
  float tailBrightness = mix(1.0f, 0.50f, smoothstep(0.50f, 1.0f, in.streamProgress));

  float3 facetTint = abs(normal) * 0.22f;
  float3 baseColor = mix(deepWing, fastSwoop, smoothstep(0.12f, 0.88f, in.speedNorm)) + facetTint;
  baseColor = mix(baseColor, headGold, saturate(headGlow * 0.58f + in.accentFlag * 0.22f));

  float diffuse = 0.24f + 0.72f * ndotlKey + 0.22f * ndotlFill;
  float emissive = 0.07f + 0.16f * in.speedNorm + 0.26f * headGlow + 0.12f * in.accentFlag;

  float3 color = baseColor * (diffuse + emissive) * tailBrightness
      + spec * float3(0.96f, 0.98f, 1.00f) * (0.78f + 0.35f * in.accentFlag)
      + fresnel * float3(0.28f, 0.66f, 1.00f) * 0.75f;
  return float4(color, 1.0f);
}
