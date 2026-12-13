#include <metal_stdlib>
using namespace metal;

// ─── Shared CPU/GPU Structures (16-byte aligned) ─────────────────────────────

struct StarseaUniforms {
  uint viewCount;
  uint themeIndex;
  float time;
  float boatSignedSpeed;

  float4 cameraScene;
  float4 boatPositionAndYaw;
  float4 boatForwardAndWake;
  float4 boatRightAndTilt;
  float4 moonPositionAndRadius;
  float4x4 sceneToWorld;
};

struct StarseaSceneVertex {
  float4 positionAndTag;
  float4 normalAndParam;
  float4 color;
};

struct StarseaWaterVertex {
  float4 offsetAndRadial;
};

struct StarseaStarVertex {
  float4 positionAndDome;
  float4 normalAndArm;
};

struct StarseaStarInstance {
  float4 positionAndScale;
  float4 colorAndKind;
  float4 animParams;
};

struct StarseaSoftStarInstance {
  float4 positionAndSize;
  float4 colorAndPhase;
};

struct StarseaToyVertex {
  float4 position;
  float4 normal;
  float4 colorAndGlow;
};

struct StarseaToyInstance {
  float4 positionAndScale;
  float4 yawAndPhase;
};

struct StarseaGlowInstance {
  float4 positionAndSize;
  float4 colorAndMode;
};

// ─── Fast Utility, Quintic AA & World-Tile Clarity Sampler ───────────────────

static float ss_hash21(float2 p) {
  float3 p3 = fract(float3(p.xyx) * 0.1031f);
  p3 += dot(p3, p3.yzx + 33.33f);
  return fract((p3.x + p3.y) * p3.z);
}

static float ss_noise2(float2 p) {
  float2 i = floor(p);
  float2 f = fract(p);
  // Quintic C2 Hermite interpolation eliminates Mach-band derivative creases on nebula edges!
  float2 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
  float a = ss_hash21(i);
  float b = ss_hash21(i + float2(1.0f, 0.0f));
  float c = ss_hash21(i + float2(0.0f, 1.0f));
  float d = ss_hash21(i + float2(1.0f, 1.0f));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Fast 2-octave smooth FBM for velvety distant nebula currents (2x faster than 4-octave!)
static float ss_fbm2_fast(float2 p) {
  float v = 0.64f * ss_noise2(p);
  p = float2(1.68f * p.x - 1.14f * p.y, 1.14f * p.x + 1.68f * p.y);
  v += 0.36f * ss_noise2(p);
  return v;
}

static float ss_fbm3(float2 p) {
  float v = 0.54f * ss_noise2(p);
  p = float2(1.68f * p.x - 1.14f * p.y, 1.14f * p.x + 1.68f * p.y);
  v += 0.30f * ss_noise2(p);
  p = float2(1.68f * p.x - 1.14f * p.y, 1.14f * p.x + 1.68f * p.y);
  v += 0.16f * ss_noise2(p);
  return v;
}

static float3 ss_sceneToWorldPos(float3 scenePos, constant StarseaUniforms &u) {
  return (u.sceneToWorld * float4(scenePos, 1.0f)).xyz;
}

// Bilinearly samples the world-locked 32x32 (`16m x 16m` parcel) 5-level Quadtree clarity map.
// Because clarity is anchored to discrete 16m world parcels with hysteresis, there is NEVER
// a circular clarity ring sliding with small camera movements!
static float ss_sampleTileClarity(float2 xz, constant float4 *packedClarity) {
  float gx = clamp((xz.x + 256.0f) * (1.0f / 16.0f) - 0.5f, 0.0f, 31.0f);
  float gz = clamp((xz.y + 256.0f) * (1.0f / 16.0f) - 0.5f, 0.0f, 31.0f);

  uint x0 = uint(gx);
  uint z0 = uint(gz);
  uint x1 = min(x0 + 1u, 31u);
  uint z1 = min(z0 + 1u, 31u);
  float tx = gx - float(x0);
  float tz = gz - float(z0);

  uint i00 = z0 * 32u + x0;
  uint i10 = z0 * 32u + x1;
  uint i01 = z1 * 32u + x0;
  uint i11 = z1 * 32u + x1;

  float c00 = packedClarity[i00 >> 2u][i00 & 3u];
  float c10 = packedClarity[i10 >> 2u][i10 & 3u];
  float c01 = packedClarity[i01 >> 2u][i01 & 3u];
  float c11 = packedClarity[i11 >> 2u][i11 & 3u];

  float sx = tx * tx * (3.0f - 2.0f * tx);
  float sz = tz * tz * (3.0f - 2.0f * tz);
  return mix(mix(c00, c10, sx), mix(c01, c11, sx), sz);
}

// 2D 5-pointed star SDF for embossed Moon decals & analytic anti-aliased soft star sprites
static float ss_sdStar5(float2 p, float r, float rf) {
  const float2 k1 = float2(0.809016994375f, -0.587785252292f);
  const float2 k2 = float2(-k1.x, k1.y);
  p.x = abs(p.x);
  p -= 2.0f * max(dot(k1, p), 0.0f) * k1;
  p -= 2.0f * max(dot(k2, p), 0.0f) * k2;
  p.x = abs(p.x);
  p.y -= r;
  float2 ba = rf * float2(-k1.y, k1.x) - float2(0.0f, 1.0f);
  float h = clamp(dot(p, ba) / dot(ba, ba), 0.0f, r);
  return length(p - ba * h) * sign(p.y * ba.x - p.x * ba.y);
}

// Signed horizontal distance from `xz` to the closest of the 12 Starsea islet beaches (`dist - r * 1.04`).
static float ss_nearestIsletShoreDist(float2 xz) {
  const float3 kIslets[12] = {
    float3(-28.0f, -72.0f, 9.2f),
    float3(36.0f, -66.0f, 9.8f),
    float3(68.0f, -20.0f, 9.2f),
    float3(50.0f, 48.0f, 9.4f),
    float3(-10.0f, 74.0f, 9.0f),
    float3(-56.0f, 54.0f, 9.4f),
    float3(-76.0f, 6.0f, 9.8f),
    float3(-60.0f, -40.0f, 8.8f),
    float3(-66.0f, -124.0f, 11.2f),
    float3(80.0f, -128.0f, 11.4f),
    float3(132.0f, -46.0f, 10.8f),
    float3(98.0f, 108.0f, 10.4f),
  };
  float minD = 999.0f;
  for (int i = 0; i < 12; ++i) {
    float2 diff = xz - float2(kIslets[i].x, kIslets[i].y);
    float boxApprox = abs(diff.x) + abs(diff.y);
    if (boxApprox < 32.0f) {
      float d = length(diff) - kIslets[i].z * 1.05f;
      minD = min(minD, d);
    }
  }
  return minD;
}

// ─── Single-Pass Analytic Wave Height + Exact Normal & Early-Out Boat Wake ───

static float ss_waveHeight(float2 xz, float time, float2 moonXZ) {
  float swellA = 0.34f * sin(xz.x * 0.072f + xz.y * 0.046f + time * 0.78f);
  float swellB = 0.24f * cos(xz.x * 0.041f - xz.y * 0.079f + time * 0.62f);
  float rippleA = 0.12f * sin((xz.x - xz.y) * 0.132f - time * 1.06f);
  float rippleB = 0.06f * cos((xz.x + xz.y * 0.72f) * 0.225f + time * 1.42f);
  float distToMoon = length(xz - moonXZ);
  float calmFactor = mix(0.38f, 1.0f, smoothstep(8.0f, 26.0f, distToMoon));
  return (swellA + swellB + rippleA + rippleB) * calmFactor;
}

// Computes BOTH wave height and exact analytic surface normal in 4 sincos pairs (5x faster!)
static float ss_waveHeightAndNormal(
  float2 xz,
  float time,
  float2 moonXZ,
  thread float3 &outNormal)
{
  float a1 = xz.x * 0.072f + xz.y * 0.046f + time * 0.78f;
  float a2 = xz.x * 0.041f - xz.y * 0.079f + time * 0.62f;
  float a3 = (xz.x - xz.y) * 0.132f - time * 1.06f;
  float a4 = (xz.x + xz.y * 0.72f) * 0.225f + time * 1.42f;

  float s1 = sin(a1), c1 = cos(a1);
  float s2 = sin(a2), c2 = cos(a2);
  float s3 = sin(a3), c3 = cos(a3);
  float s4 = sin(a4), c4 = cos(a4);

  float rawH = 0.34f * s1 + 0.24f * c2 + 0.12f * s3 + 0.06f * c4;
  float dHx = (0.34f * 0.072f) * c1 - (0.24f * 0.041f) * s2 + (0.12f * 0.132f) * c3 - (0.06f * 0.225f) * s4;
  float dHz = (0.34f * 0.046f) * c1 + (0.24f * 0.079f) * s2 - (0.12f * 0.132f) * c3 - (0.06f * 0.162f) * s4;

  float distToMoon = length(xz - moonXZ);
  float calmFactor = mix(0.38f, 1.0f, smoothstep(8.0f, 26.0f, distToMoon));
  outNormal = normalize(float3(-dHx * calmFactor, 1.0f, -dHz * calmFactor));
  return rawH * calmFactor;
}

// Analytic C-infinity 4-wave micro-ripple normal perturbation (zero grid-hash aliasing!)
static float3 ss_analyticMicroRippleGrad(float2 xz, float time) {
  float p1 = xz.x * 1.38f + xz.y * 0.94f - time * 1.95f;
  float p2 = xz.x * 2.18f - xz.y * 1.84f + time * 2.32f;
  float p3 = -xz.x * 0.86f + xz.y * 2.65f - time * 1.68f;
  float p4 = xz.x * 3.10f + xz.y * 2.40f + time * 2.75f;

  float c1 = cos(p1);
  float s2 = sin(p2);
  float c3 = cos(p3);
  float s4 = sin(p4);

  float gx = 0.024f * c1 - 0.022f * s2 - 0.014f * c3 - 0.015f * s4;
  float gz = 0.016f * c1 + 0.019f * s2 + 0.032f * c3 - 0.012f * s4;
  return float3(-gx, 0.0f, -gz);
}

static void ss_boatWakeField(
  float2 pointXZ,
  constant StarseaUniforms &u,
  thread float2 &outPushXZ,
  thread float &outWaveLift,
  thread float &outWakeGlow,
  thread float &outHullRing)
{
  float2 boatXZ = u.boatPositionAndYaw.xz;
  float2 rel = pointXZ - boatXZ;
  // Fast squared-distance early exit skips >95% of ocean & star vertices!
  if (dot(rel, rel) > 625.0f) {
    outPushXZ = float2(0.0f);
    outWaveLift = 0.0f;
    outWakeGlow = 0.0f;
    outHullRing = 0.0f;
    return;
  }

  float2 fwd = u.boatForwardAndWake.xy;
  float2 right = u.boatRightAndTilt.xy;
  float signedSpeed = u.boatForwardAndWake.z;
  float wakeStrength = u.boatForwardAndWake.w;

  float2 travelFwd = (signedSpeed < -0.25f) ? -fwd : fwd;
  float along = dot(rel, travelFwd);
  float across = dot(rel, right);
  float absAcross = abs(across);
  float sideSign = (across >= 0.0f) ? 1.0f : -1.0f;

  float alongNorm = (along + 0.15f) / 2.35f;
  float acrossNorm = across / 1.08f;
  float hullElliptic = sqrt(alongNorm * alongNorm + acrossNorm * acrossNorm);
  float hullPush = smoothstep(1.38f, 0.72f, hullElliptic);
  float targetClearance = max(0.0f, 1.32f - absAcross) * hullPush;
  outPushXZ = right * (sideSign * targetClearance) + travelFwd * (hullPush * 0.25f);

  float ringBand = smoothstep(1.85f, 0.96f, hullElliptic) * smoothstep(0.78f, 1.02f, hullElliptic);
  float ringOsc = 0.5f + 0.5f * sin(hullElliptic * 18.0f - u.time * 3.8f);
  outHullRing = ringBand * (0.45f + 0.55f * ringOsc);

  float bowDist = 2.15f - along;
  float vHalfWidth = 0.78f + max(bowDist, 0.0f) * 0.33f;
  float vArmDist = abs(absAcross - vHalfWidth);
  float inWakeSpan = smoothstep(-1.2f, 0.5f, bowDist) * (1.0f - smoothstep(10.0f, 23.0f, bowDist));
  float vCrest = exp(-pow(vArmDist / (0.52f + max(bowDist, 0.0f) * 0.045f), 2.0f)) * inWakeSpan;
  float secondaryArm = exp(-pow(abs(absAcross - vHalfWidth * 0.62f) / (0.42f + max(bowDist, 0.0f) * 0.04f), 2.0f))
    * inWakeSpan * 0.55f;
  float centerTrail = exp(-pow(absAcross / (0.64f + max(bowDist, 0.0f) * 0.08f), 2.0f))
    * smoothstep(1.4f, 2.8f, bowDist)
    * (1.0f - smoothstep(8.0f, 19.0f, bowDist));

  float activeMotion = clamp(wakeStrength, 0.0f, 1.5f);
  outPushXZ += right * (sideSign * vCrest * 0.92f * activeMotion);
  outWaveLift = ((vCrest + secondaryArm * 0.5f) * 0.20f - centerTrail * 0.07f) * activeMotion + hullPush * 0.06f;
  outWakeGlow = clamp(
    (vCrest + secondaryArm) * (0.45f + 0.80f * activeMotion)
    + centerTrail * 0.65f * activeMotion
    + outHullRing * 0.55f,
    0.0f, 1.45f);
}

// ─── Pass 1: Velvety Cosmic Night Sky & Anti-Aliased Cumulus Cloud Horizon ───

struct StarseaSkyOut {
  float4 clipPos [[position]];
  float3 dir;
};

vertex StarseaSkyOut starseaSkyVertex(
  ushort amplificationID [[amplification_id]],
  const device float4 *vertices [[buffer(0)]],
  constant StarseaUniforms &u [[buffer(1)]],
  constant float4x4 *vpMatrices [[buffer(2)]],
  uint vid [[vertex_id]])
{
  uint viewIdx = min((uint)amplificationID, max(u.viewCount, 1u) - 1u);
  float3 dir = normalize(vertices[vid].xyz);
  float3 skyScene = u.cameraScene.xyz + dir * 3800.0f;
  float3 worldPos = ss_sceneToWorldPos(skyScene, u);

  StarseaSkyOut out;
  out.clipPos = vpMatrices[viewIdx] * float4(worldPos, 1.0f);
  out.dir = dir;
  return out;
}

static float ss_cumulusRidge(float az, float freq, float phase, float baseH, float ampH) {
  float period = freq * 6.0f;
  float uAz = (az + M_PI_F) * (1.0f / (2.0f * M_PI_F));
  float x = uAz * period + phase;
  float maxDome = baseH;
  float baseCell = floor(x);
  for (int k = -1; k <= 2; ++k) {
    float cid = baseCell + float(k);
    float wCid = cid - floor(cid / period) * period;
    float h1 = ss_hash21(float2(wCid, phase * 3.1f));
    float h2 = ss_hash21(float2(wCid + 17.3f, phase * 7.7f));
    float center = cid + 0.25f + 0.50f * h1;
    float width = 0.62f + 0.36f * h2;
    float peak = baseH + ampH * (0.45f + 0.55f * ss_hash21(float2(wCid + 41.9f, phase)));
    float dx = (x - center) / width;
    if (abs(dx) < 1.0f) {
      float dome = baseH * 0.45f + (peak - baseH * 0.45f) * sqrt(max(1.0f - dx * dx, 0.0f));
      maxDome = max(maxDome, dome);
    }
  }
  return maxDome;
}

fragment float4 starseaSkyFragment(
  StarseaSkyOut in [[stage_in]],
  constant StarseaUniforms &u [[buffer(0)]])
{
  float3 d = normalize(in.dir);
  float elev = d.y;
  float az = atan2(d.z, d.x);
  float uAz = (az + M_PI_F) * (1.0f / (2.0f * M_PI_F));

  float3 zenithCol = (u.themeIndex == 0u)
    ? float3(0.012f, 0.022f, 0.092f)
    : float3(0.008f, 0.015f, 0.076f);
  float3 midSkyCol = (u.themeIndex == 0u)
    ? float3(0.028f, 0.058f, 0.185f)
    : float3(0.020f, 0.044f, 0.165f);
  float3 horizonSkyCol = (u.themeIndex == 0u)
    ? float3(0.055f, 0.125f, 0.295f)
    : float3(0.038f, 0.092f, 0.255f);

  float3 sky = mix(horizonSkyCol, midSkyCol, smoothstep(0.02f, 0.38f, elev));
  sky = mix(sky, zenithCol, smoothstep(0.32f, 0.88f, elev));

  // Compute screen derivative in uniform control flow (safe under foveation rate maps!)
  float elevDeriv = fwidth(elev);
  float elevAA = clamp(elevDeriv * 1.5f, 0.0055f, 0.028f);

  float puffFront = ss_cumulusRidge(az, 5.0f, 9.7f, 0.042f, 0.058f);
  // Early skip of sky nebula & starfield behind opaque foreground cloud band!
  if (elev > puffFront - 0.008f) {
    // Integer-harmonic azimuth + 3D spherical FBM coordinates guarantee zero 360-degree seam!
    float nebulaArc = (sin(az + 1.1f) * 0.75f + sin(az * 2.0f - 0.6f) * 0.25f) * 0.22f + 0.36f;
    float nebulaBand = exp(-pow((elev - nebulaArc) / 0.21f, 2.0f)) * smoothstep(0.06f, 0.26f, elev);
    float nebFbm = ss_fbm2_fast(float2(d.x * 2.8f + d.z * 1.9f, elev * 5.2f - d.x * 1.1f + u.time * 0.012f));
    float3 nebCol = mix(float3(0.06f, 0.24f, 0.45f), float3(0.22f, 0.14f, 0.44f), nebFbm);
    sky += nebCol * nebulaBand * smoothstep(0.22f, 0.88f, nebFbm) * 0.44f;

    if (elev > 0.08f) {
      float cosElev = max(sqrt(max(1.0f - elev * elev, 0.0f)), 0.28f);
      for (int layer = 0; layer < 2; ++layer) {
        float azPeriod = (layer == 0) ? 216.0f : 432.0f;
        float elevScale = (layer == 0) ? 49.0f : 98.0f;
        float thresh = (layer == 0) ? 0.925f : 0.885f;
        float aa = clamp(elevDeriv * elevScale * 0.45f, 0.016f, 0.055f);
        float2 starUV = float2(uAz * azPeriod, elev * elevScale + float(layer) * 31.7f);
        float2 cell = floor(starUV);
        cell.x = cell.x - floor(cell.x / azPeriod) * azPeriod;
        float2 f = fract(starUV) - 0.5f;
        float rnd = ss_hash21(cell + float(layer) * 19.0f);
        if (rnd > thresh) {
          float2 jitter = float2(ss_hash21(cell + 7.1f) - 0.5f, ss_hash21(cell + 19.3f) - 0.5f) * 0.52f;
          float2 p = f - jitter;
          p.x *= cosElev;
          float dist = length(p);
          float twinkle = 0.58f + 0.42f * sin(u.time * (1.6f + rnd * 3.8f) + rnd * 45.0f);
          float core = 1.0f - smoothstep(0.015f, ((layer == 0) ? 0.13f : 0.095f) + aa, dist);
          float crossRay = (layer == 0)
            ? (exp(-abs(p.x) * 22.0f) * exp(-abs(p.y) * 5.0f) + exp(-abs(p.y) * 22.0f) * exp(-abs(p.x) * 5.0f)) * 0.32f
            : 0.0f;
          float3 starTint = (rnd > 0.968f)
            ? float3(1.15f, 0.94f, 0.52f)
            : float3(0.80f, 0.92f, 1.12f);
          sky += starTint * (core + crossRay) * twinkle * ((layer == 0) ? 1.12f : 0.52f)
            * smoothstep(0.08f, 0.22f, elev);
        }
      }
    }
  }

  float puffBack = ss_cumulusRidge(az, 3.0f, 1.4f, 0.095f, 0.095f);
  float puffMid = ss_cumulusRidge(az, 4.0f, 5.2f, 0.068f, 0.075f);

  float3 colBack = float3(0.028f, 0.055f, 0.165f);
  float3 colMid = float3(0.019f, 0.038f, 0.122f);
  float3 colFront = float3(0.012f, 0.024f, 0.085f);
  float rimBack = exp(-pow((elev - puffBack) / 0.009f, 2.0f)) * 0.025f;
  float rimMid = exp(-pow((elev - puffMid) / 0.008f, 2.0f)) * 0.020f;

  float maskBack = 1.0f - smoothstep(puffBack - elevAA, puffBack + elevAA, elev);
  float maskMid = 1.0f - smoothstep(puffMid - elevAA, puffMid + elevAA, elev);
  float maskFront = 1.0f - smoothstep(puffFront - elevAA, puffFront + elevAA, elev);

  sky = mix(sky, colBack + float3(0.35f, 0.55f, 0.95f) * rimBack, maskBack);
  sky = mix(sky, colMid + float3(0.30f, 0.50f, 0.88f) * rimMid, maskMid);
  sky = mix(sky, colFront, maskFront);

  return float4(sky, 1.0f);
}

// ─── Pass 2: Culled Landmarks, Dual-LOD Islets & Handcrafted Wooden Boat ─────

struct StarseaSceneOut {
  float4 clipPos [[position]];
  float3 scenePos;
  float3 localPos;
  float3 sceneNormal;
  float4 color;
  float tag;
  float param;
};

static float3 ss_transformBoatLocal(
  float3 localPos,
  constant StarseaUniforms &u,
  bool isNormal)
{
  float2 fwd = u.boatForwardAndWake.xy;
  float2 right = u.boatRightAndTilt.xy;
  float pitch = u.boatRightAndTilt.z;
  float roll = u.boatRightAndTilt.w;

  float cp = cos(pitch), sp = sin(pitch);
  float cr = cos(roll), sr = sin(roll);

  float3 p = localPos;
  p = float3(p.x * cr - p.y * sr, p.x * sr + p.y * cr, p.z);
  p = float3(p.x, p.y * cp + p.z * sp, -p.y * sp + p.z * cp);

  float3 worldVec =
    float3(right.x, 0.0f, right.y) * p.x
    + float3(0.0f, 1.0f, 0.0f) * p.y
    - float3(fwd.x, 0.0f, fwd.y) * p.z;

  if (isNormal) {
    return normalize(worldVec);
  }
  return u.boatPositionAndYaw.xyz + worldVec;
}

vertex StarseaSceneOut starseaSceneVertex(
  ushort amplificationID [[amplification_id]],
  const device StarseaSceneVertex *vertices [[buffer(0)]],
  constant StarseaUniforms &u [[buffer(1)]],
  constant float4x4 *vpMatrices [[buffer(2)]],
  uint vid [[vertex_id]])
{
  StarseaSceneVertex v = vertices[vid];
  uint viewIdx = min((uint)amplificationID, max(u.viewCount, 1u) - 1u);
  float tag = v.positionAndTag.w;

  float3 scenePos = v.positionAndTag.xyz;
  float3 sceneNrm = normalize(v.normalAndParam.xyz);

  if (tag > 0.8f && tag < 1.7f) {
    scenePos = ss_transformBoatLocal(v.positionAndTag.xyz, u, false);
    sceneNrm = ss_transformBoatLocal(v.normalAndParam.xyz, u, true);
  }

  float3 worldPos = ss_sceneToWorldPos(scenePos, u);

  StarseaSceneOut out;
  out.clipPos = vpMatrices[viewIdx] * float4(worldPos, 1.0f);
  out.scenePos = scenePos;
  out.localPos = v.positionAndTag.xyz;
  out.sceneNormal = sceneNrm;
  out.color = v.color;
  out.tag = tag;
  out.param = v.normalAndParam.w;
  return out;
}

fragment float4 starseaSceneFragment(
  StarseaSceneOut in [[stage_in]],
  constant StarseaUniforms &u [[buffer(0)]])
{
  float3 N = normalize(in.sceneNormal);
  float3 toCam = u.cameraScene.xyz - in.scenePos;
  float camDist = length(toCam);
  float3 V = toCam / max(camDist, 1e-4f);
  float3 moonLightPos = u.moonPositionAndRadius.xyz + float3(-2.0f, 12.0f, 2.0f);
  float3 L = normalize(moonLightPos - in.scenePos);
  float3 skyLight = normalize(float3(0.22f, 0.88f, 0.42f));

  float ndv = saturate(dot(N, V));
  float edgeAA = clamp(fwidth(ndv) * 1.5f, 0.0f, 0.35f);

  float3 col = in.color.rgb;

  if (in.tag > 1.8f && in.tag < 2.5f) {
    // ── Giant Glowing Crescent Moon Stop: Luminous Golden Shell (`tag == 2.0`) ──
    float uArc = clamp(in.color.a, 0.0f, 1.0f);
    float fres = pow(1.0f - ndv, 2.2f) * (1.0f - edgeAA * 0.5f);
    float3 incandescentCore = float3(1.68f, 1.46f, 0.78f);
    float3 richAmberGold = float3(1.16f, 0.76f, 0.20f);
    col = mix(richAmberGold, incandescentCore, 0.28f + 0.30f * N.y + 0.42f * ndv);

    float2 decalGrid = float2(in.scenePos.y * 0.28f + in.scenePos.x * 0.14f, in.scenePos.z * 0.28f);
    float2 cell = floor(decalGrid);
    float2 localUV = fract(decalGrid) - 0.5f;
    float seed = ss_hash21(cell);
    if (seed > 0.36f && uArc > 0.12f && uArc < 0.92f) {
      float ang = seed * 6.283f;
      float ca = cos(ang), sa = sin(ang);
      float2 rotUV = float2(localUV.x * ca - localUV.y * sa, localUV.x * sa + localUV.y * ca);
      float starD = ss_sdStar5(rotUV, 0.20f, 0.50f);
      float starAA = clamp(camDist * 0.0009f, 0.022f, 0.14f);
      float starMask = 1.0f - smoothstep(-starAA, starAA, starD);
      col = mix(col, float3(0.98f, 0.64f, 0.18f), starMask * 0.26f);
    }

    col += float3(0.35f, 0.22f, 0.06f) * fres;
    float waterKiss = smoothstep(4.8f, -0.4f, in.scenePos.y);
    col = mix(col, float3(0.32f, 1.12f, 0.94f), waterKiss * 0.38f);

  } else if (in.tag > 2.5f && in.tag < 3.5f) {
    // ── Giant Crescent Moon Stop: Layered Aurora-Cyan Inner Cove (`tag == 3.0`) ──
    float rimT = clamp(in.param, 0.0f, 1.0f);
    float heightT = clamp(in.scenePos.y / 17.5f, 0.0f, 1.0f);

    float3 warmGold = float3(1.52f, 1.32f, 0.72f);
    float3 creamWhite = float3(1.25f, 1.32f, 1.38f);
    float3 electricAqua = float3(0.24f, 0.92f, 1.25f);
    float3 cobaltSky = float3(0.18f, 0.58f, 1.15f);
    float3 sakuraLavender = float3(0.86f, 0.66f, 1.12f);

    float3 outerAurora = mix(electricAqua, cobaltSky, smoothstep(0.35f, 0.92f, rimT));
    outerAurora = mix(outerAurora, sakuraLavender, smoothstep(0.55f, 0.95f, heightT) * 0.52f);
    col = mix(warmGold, creamWhite, smoothstep(0.0f, 0.28f, rimT));
    col = mix(col, outerAurora, smoothstep(0.20f, 0.68f, rimT));

    float2 bandUV = float2(in.scenePos.y * 0.42f, in.scenePos.z * 0.42f + in.scenePos.x * 0.25f);
    float2 bCell = floor(bandUV);
    float bSeed = ss_hash21(bCell);
    if (bSeed > 0.62f && rimT > 0.28f) {
      float starD = ss_sdStar5(fract(bandUV) - 0.5f, 0.16f, 0.50f);
      float motifAA = clamp(camDist * 0.0011f, 0.025f, 0.16f);
      float motif = 1.0f - smoothstep(-motifAA, motifAA, starD);
      col = mix(col, float3(0.85f, 1.35f, 1.45f), motif * 0.45f);
    }

  } else if ((in.tag > 1.3f && in.tag < 1.7f) || (in.tag > 3.5f && in.tag < 4.5f)) {
    // ── 3D Faceted Star-Lanterns, Perched Moon Stars & Sky 3D Stars (Spec-AA filtered!) ──
    float3 keyL = normalize(float3(-0.34f, 0.82f, 0.45f));
    float facetLit = 0.46f + 0.54f * saturate(dot(N, keyL) * 0.72f + 0.28f);
    float rim = pow(1.0f - ndv, 2.3f) * (1.0f - edgeAA * 0.6f);
    float3 H = normalize(keyL + V);
    float specExp = mix(38.0f, 12.0f, edgeAA);
    float spec = pow(saturate(dot(N, H)), specExp) * (0.62f - 0.28f * edgeAA);

    float ridgeCrown = clamp(in.param, 0.0f, 1.0f);
    float3 deepBevel = pow(max(in.color.rgb, float3(0.02f)), float3(1.52f)) * 0.56f;
    float3 brightCore = mix(in.color.rgb * 1.22f, float3(1.72f, 1.50f, 0.88f), 0.45f);
    float pulse = 0.95f + 0.05f * sin(u.time * 2.6f + in.scenePos.x * 0.4f);

    col = mix(deepBevel, brightCore, pow(ridgeCrown, 1.25f) * 0.80f + 0.20f * ndv) * facetLit * pulse;
    col += in.color.rgb * rim * 0.30f + float3(1.25f, 1.18f, 0.92f) * spec;

  } else if (in.tag > 4.5f && in.tag < 5.5f) {
    // ── Faceted Glowing Mineral Crystals (`tag == 5.0`) ──
    float ndl = saturate(dot(N, L)) * 0.55f + 0.45f;
    float3 H = normalize(L + V);
    float spec = pow(saturate(dot(N, H)), mix(40.0f, 14.0f, edgeAA)) * 0.60f;
    float rim = pow(1.0f - ndv, 2.4f) * (1.0f - edgeAA * 0.5f);
    col = in.color.rgb * (0.62f + 0.58f * ndl) + float3(0.55f, 0.98f, 1.12f) * rim * 0.45f + spec;

  } else if (in.tag > 5.5f) {
    // ── Dreamy Horizon Neighbor Mini-Planets (`tag == 6.0`) ──
    float seed = in.color.a * 19.3f;
    float swirl = ss_fbm2_fast(N.xz * 2.2f + float2(N.y * 1.6f + seed, -seed * 0.7f));
    float continent = smoothstep(0.38f, 0.68f, swirl);
    float3 oceanBlue = in.color.rgb;
    float3 meadowTeal = in.color.rgb + float3(0.06f, 0.18f, 0.13f);
    col = mix(oceanBlue, meadowTeal, continent * 0.75f);

    float cloudBand = smoothstep(0.54f, 0.82f, ss_fbm2_fast(float2(N.x * 3.4f + u.time * 0.015f, N.y * 5.5f + seed)));
    col = mix(col, float3(0.32f, 0.52f, 0.78f), cloudBand * 0.26f);

    float moonLit = smoothstep(-0.25f, 0.88f, dot(N, normalize(float3(-0.35f, 0.65f, 0.50f))));
    float limb = pow(1.0f - ndv, 2.4f) * (1.0f - edgeAA * 0.4f);
    col = col * (0.42f + 0.68f * moonLit) + float3(0.18f, 0.46f, 0.78f) * limb * 0.52f;

  } else {
    // ── Handcrafted Wood Plank & Storybook Islet Terrain Shading (`tag == 0 / 1`) ──
    float moonDiff = smoothstep(-0.18f, 0.86f, dot(N, L));
    float skyDiff = 0.5f + 0.5f * dot(N, skyLight);
    float seaBounce = saturate(-N.y * 0.45f + 0.55f) * smoothstep(6.5f, 0.0f, in.scenePos.y);

    if (in.tag > 0.8f && in.tag < 1.2f) {
      float fiber = ss_fbm2_fast(float2(in.localPos.x * 24.0f, in.localPos.z * 6.0f));
      float seamCoord = abs(fract(in.localPos.x * 5.5f) - 0.5f);
      float seamAA = max(fwidth(seamCoord), 0.035f);
      float plankSeam = smoothstep(0.04f, 0.08f + seamAA, seamCoord);
      col *= (0.87f + 0.22f * fiber) * (0.89f + 0.11f * plankSeam);

      float3 lanternLocal = float3(0.0f, 0.94f, -2.31f);
      float lanternDist = length(lanternLocal - in.localPos);
      float lanternAtten = exp(-lanternDist * 1.05f) * 0.62f;
      col += float3(1.08f, 0.80f, 0.32f) * lanternAtten;
    } else if (camDist < 110.0f) {
      // Soft mossy micro-texture + smooth wet-beach & glowing bioluminescent waterline transition!
      float detailFade = 1.0f - smoothstep(55.0f, 110.0f, camDist);
      float microTex = ss_fbm2_fast(in.scenePos.xz * 1.25f + in.scenePos.y * 0.7f);
      col *= mix(1.0f, 0.88f + 0.22f * microTex, detailFade);

      float wetSand = 1.0f - smoothstep(-0.10f, 0.68f, in.scenePos.y);
      col = mix(col, col * float3(0.72f, 0.82f, 0.84f) + float3(0.04f, 0.16f, 0.16f), wetSand * 0.55f * detailFade);
      float shoreKiss = exp(-pow((in.scenePos.y - 0.08f) / 0.26f, 2.0f)) * saturate(1.1f - abs(N.y) * 0.45f);
      col = mix(col, float3(0.36f, 0.96f, 0.84f), shoreKiss * 0.38f * detailFade);
    }

    float3 bounceCol = (u.themeIndex == 0u)
      ? float3(0.10f, 0.66f, 0.54f)
      : float3(0.10f, 0.44f, 0.76f);

    float3 lightSum =
      float3(0.28f, 0.34f, 0.48f) * skyDiff
      + float3(1.06f, 0.90f, 0.56f) * (moonDiff * 0.72f)
      + bounceCol * (seaBounce * 0.36f);
    col *= lightSum;

    float3 H = normalize(L + V);
    col += float3(0.22f, 0.20f, 0.15f) * pow(saturate(dot(N, H)), 20.0f) * 0.25f;
  }

  // Soft distance atmospheric haze softens distant islets & mini-planets naturally
  float fog = smoothstep(105.0f, 285.0f, camDist);
  float3 fogCol = float3(0.014f, 0.028f, 0.095f);
  col = mix(col, fogCol, fog * 0.84f);

  return float4(col, 1.0f);
}

// ─── Pass 3: Quadtree-Clarity-Driven Ocean Surface (Crisp Near, Velvety Far) ─

struct StarseaWaterOut {
  float4 clipPos [[position]];
  float3 scenePos;
  float3 normal;
  float radialT;
  float wakeGlow;
  float hullRing;
};

vertex StarseaWaterOut starseaWaterVertex(
  ushort amplificationID [[amplification_id]],
  const device StarseaWaterVertex *vertices [[buffer(0)]],
  constant StarseaUniforms &u [[buffer(1)]],
  constant float4x4 *vpMatrices [[buffer(2)]],
  uint vid [[vertex_id]])
{
  StarseaWaterVertex v = vertices[vid];
  uint viewIdx = min((uint)amplificationID, max(u.viewCount, 1u) - 1u);

  float2 worldXZ = u.cameraScene.xz + v.offsetAndRadial.xy;
  float2 moonXZ = u.moonPositionAndRadius.xz;

  float2 dummyPush;
  float wakeLift = 0.0f;
  float wakeGlow = 0.0f;
  float hullRing = 0.0f;
  ss_boatWakeField(worldXZ, u, dummyPush, wakeLift, wakeGlow, hullRing);

  float3 nrm;
  float y = ss_waveHeightAndNormal(worldXZ, u.time, moonXZ, nrm) + wakeLift;

  float3 scenePos = float3(worldXZ.x, y, worldXZ.y);
  float3 worldPos = ss_sceneToWorldPos(scenePos, u);

  StarseaWaterOut out;
  out.clipPos = vpMatrices[viewIdx] * float4(worldPos, 1.0f);
  out.scenePos = scenePos;
  out.normal = nrm;
  out.radialT = v.offsetAndRadial.z;
  out.wakeGlow = wakeGlow;
  out.hullRing = hullRing;
  return out;
}

fragment float4 starseaWaterFragment(
  StarseaWaterOut in [[stage_in]],
  constant StarseaUniforms &u [[buffer(0)]],
  constant float4 *packedClarity [[buffer(1)]])
{
  float2 xz = in.scenePos.xz;
  float3 toCam = u.cameraScene.xyz - in.scenePos;
  float camDist = length(toCam);
  float3 V = toCam / max(camDist, 1e-4f);

  // Sample world-locked Quadtree tile clarity (`1.0` in near blocks, `0.42` mid, `0.0` far)
  float tileClarity = ss_sampleTileClarity(xz, packedClarity);

  // Analytic C-infinity micro-ripples ONLY on near/mid Quadtree blocks (zero hash grid, zero far ALU!)
  float3 N = in.normal;
  if (tileClarity > 0.05f) {
    N = normalize(N + ss_analyticMicroRippleGrad(xz, u.time) * (0.85f * tileClarity));
  }

  float fresnel = pow(1.0f - saturate(dot(N, V)), 3.3f);

  float2 moonXZ = u.moonPositionAndRadius.xz;
  float distToMoon = length(xz - moonXZ);
  float distToBoat = length(xz - u.boatPositionAndYaw.xz);

  // Fast 2-octave quintic-smoothed nebula flow (silky anti-aliased galactic stream edges!)
  float flowMacro = ss_fbm2_fast(xz * 0.036f + float2(u.time * 0.026f, -u.time * 0.020f));
  float flowFine = (tileClarity > 0.08f)
    ? ss_fbm3(xz * 0.16f + float2(flowMacro * 1.4f - u.time * 0.05f, -u.time * 0.035f))
    : flowMacro;

  float crestFactor = smoothstep(-0.38f, 0.44f, in.scenePos.y);
  float moonLagoon = exp(-pow(distToMoon / 19.5f, 1.70f));
  float boatAura = (distToBoat < 22.0f) ? exp(-pow(distToBoat / 7.5f, 1.8f)) : 0.0f;

  // Smooth anti-aliased galactic star-river ribbons ("星系/星流光带边缘平滑柔化")
  float polarAng = atan2(xz.y - moonXZ.y * 0.5f, xz.x - moonXZ.x * 0.5f);
  float ribbonWave = 0.5f + 0.5f * sin(polarAng * 6.0f + sin(distToMoon * 0.052f) * 2.3f);
  float ribbonAA = max(fwidth(ribbonWave) * 1.5f, mix(0.26f, 0.10f, tileClarity));
  float streamRibbon = smoothstep(0.46f - ribbonAA, 0.88f + ribbonAA * 0.5f, ribbonWave);

  float3 waterCol;
  if (u.themeIndex == 0u) {
    float3 abyssalMidnight = float3(0.006f, 0.024f, 0.088f);
    float3 deepSapphireTeal = float3(0.012f, 0.095f, 0.165f);
    float3 vividEmeraldStream = float3(0.028f, 0.37f, 0.32f);
    float3 chartreuseLagoon = float3(0.14f, 0.50f, 0.34f);
    float3 goldenAmberSwell = float3(0.40f, 0.23f, 0.055f);

    float3 baseSea = mix(abyssalMidnight, deepSapphireTeal, 0.25f + 0.65f * flowMacro);
    float midGoldBand = smoothstep(18.0f, 46.0f, distToBoat)
      * (1.0f - smoothstep(72.0f, 142.0f, camDist))
      * smoothstep(0.28f, 0.86f, crestFactor * 0.68f + flowMacro * 0.45f);
    waterCol = mix(baseSea, goldenAmberSwell, midGoldBand * 0.52f);

    float biolumMask = clamp(
      moonLagoon * 0.90f
      + streamRibbon * smoothstep(0.26f, 0.80f, flowMacro) * 0.74f
      + boatAura * 0.30f * flowFine,
      0.0f, 1.0f);
    float3 nebulaGlow = mix(vividEmeraldStream, chartreuseLagoon, flowFine * 0.44f);
    waterCol = mix(waterCol, nebulaGlow, biolumMask * 0.66f);

    if (tileClarity > 0.08f) {
      float organicFilament = smoothstep(0.56f, 0.86f, flowFine) * tileClarity;
      waterCol += float3(0.08f, 0.42f, 0.36f) * organicFilament * (0.25f + 0.65f * biolumMask);
    }

    if (distToMoon < 32.0f) {
      float moonBasePool = exp(-pow(length(xz - (moonXZ + float2(-2.2f, 1.4f))) / 10.0f, 1.8f));
      waterCol += float3(0.75f, 0.55f, 0.16f) * moonBasePool * 0.65f;
      float moonRimDist = abs(length(xz - (moonXZ + float2(-4.6f, 1.8f))) - 6.7f);
      float moonFoamRing = exp(-pow(moonRimDist / 0.55f, 2.0f)) * (0.6f + 0.4f * sin(u.time * 2.8f + polarAng * 5.0f));
      waterCol += float3(0.45f, 0.98f, 0.85f) * moonFoamRing * 0.50f;
    }
  } else {
    float3 abyssalSapphire = float3(0.005f, 0.016f, 0.080f);
    float3 royalIndigo = float3(0.018f, 0.062f, 0.20f);
    float3 electricCyan = float3(0.035f, 0.38f, 0.64f);
    float3 starlightAqua = float3(0.12f, 0.65f, 0.84f);

    waterCol = mix(abyssalSapphire, royalIndigo, crestFactor * 0.50f + flowMacro * 0.55f);
    float streamMask = clamp(
      moonLagoon * 0.84f + streamRibbon * smoothstep(0.26f, 0.80f, flowMacro) * 0.76f + boatAura * 0.28f * flowFine,
      0.0f, 1.0f);
    waterCol = mix(waterCol, mix(electricCyan, starlightAqua, flowFine * 0.44f), streamMask * 0.66f);
    if (tileClarity > 0.08f) {
      float organicFilament = smoothstep(0.56f, 0.86f, flowFine) * tileClarity;
      waterCol += float3(0.10f, 0.46f, 0.70f) * organicFilament * (0.25f + 0.65f * streamMask);
    }
    if (distToMoon < 32.0f) {
      float moonBasePool = exp(-pow(length(xz - (moonXZ + float2(-2.2f, 1.4f))) / 10.0f, 1.8f));
      waterCol += float3(0.72f, 0.52f, 0.18f) * moonBasePool * 0.52f;
    }
  }

  // Distance-softened Crescent Moon reflection (crisp sparkles on near tiles, soft sheen on far tiles)
  float3 moonPos = u.moonPositionAndRadius.xyz + float3(-2.5f, 10.5f, 1.0f);
  float3 Lmoon = normalize(moonPos - in.scenePos);
  float3 H = normalize(Lmoon + V);
  float ndh = saturate(dot(N, H));
  float specBroad = pow(ndh, mix(14.0f, 28.0f, tileClarity));
  float specSparkle = (tileClarity > 0.12f) ? (pow(ndh, 150.0f) * tileClarity) : 0.0f;
  waterCol += float3(1.15f, 0.90f, 0.38f) * (specBroad * 0.22f + specSparkle * 0.82f)
    * exp(-distToMoon * 0.014f);

  // Near-tile dancing wavelet sparkles (skipped completely on far tiles for speed & smooth blur!)
  if (tileClarity > 0.18f) {
    float2 glintGrid = xz * 2.6f + float2(N.x, N.z) * 4.0f;
    float2 gCell = floor(glintGrid);
    float gHash = ss_hash21(gCell);
    if (gHash > 0.92f) {
      float gPulse = pow(0.5f + 0.5f * sin(u.time * (3.4f + gHash * 2.8f) + gHash * 60.0f), 4.0f);
      float gDist = length(fract(glintGrid) - 0.5f);
      float gAA = clamp(camDist * 0.004f, 0.03f, 0.18f);
      float gSpot = 1.0f - smoothstep(0.04f, 0.26f + gAA, gDist);
      float3 gCol = (gHash > 0.965f) ? float3(0.50f, 1.10f, 0.90f) : float3(1.18f, 0.96f, 0.52f);
      waterCol += gCol * gSpot * gPulse * (0.62f * tileClarity);
    }
  }

  // Luminous Shallow Islet Reef Apron & Gentle Lapping Bioluminescent Shore-Foam Rings!
  if (camDist < 125.0f) {
    float shoreDist = ss_nearestIsletShoreDist(xz);
    if (shoreDist < 7.5f && shoreDist > -2.5f) {
      float shoreFade = 1.0f - smoothstep(75.0f, 125.0f, camDist);
      float shallowBand = exp(-max(shoreDist, 0.0f) * 0.42f) * smoothstep(-2.2f, -0.15f, shoreDist);
      float3 shallowCol = (u.themeIndex == 0u)
        ? float3(0.14f, 0.62f, 0.52f)
        : float3(0.12f, 0.52f, 0.78f);
      waterCol = mix(waterCol, shallowCol, shallowBand * 0.54f * shoreFade);

      float foamNoise = ss_noise2(xz * 1.35f + float2(u.time * 0.25f, -u.time * 0.20f));
      float dWave = shoreDist + (foamNoise - 0.5f) * 0.42f;
      float innerFoam = exp(-pow(dWave / 0.28f, 2.0f));
      float ripplePhase = sin(max(dWave, 0.0f) * 3.6f - u.time * 2.15f);
      float outerRipple = smoothstep(0.55f, 0.96f, ripplePhase)
        * exp(-max(dWave, 0.0f) * 0.55f)
        * smoothstep(-0.15f, 0.25f, dWave);
      float totalShoreFoam = clamp(innerFoam * 0.72f + outerRipple * 0.48f, 0.0f, 1.0f) * shoreFade;
      float3 shoreFoamCol = mix(float3(0.38f, 0.98f, 0.86f), float3(1.12f, 0.96f, 0.62f), innerFoam * 0.35f);
      waterCol = mix(waterCol, shoreFoamCol, totalShoreFoam * 0.68f);
    }
  }

  // Interactive Boat Hull Lapping Ring & Sparkling V-Wake Foam (only within 25m of boat!)
  if (in.wakeGlow > 0.01f || in.hullRing > 0.01f) {
    float wakeFoamNoise = ss_fbm2_fast(xz * 3.2f - u.boatForwardAndWake.xy * (u.time * 4.0f));
    float foamMask = clamp(in.wakeGlow * (0.55f + 0.60f * wakeFoamNoise) + in.hullRing * 0.60f, 0.0f, 1.25f);
    float3 wakeCol = mix(float3(0.22f, 0.92f, 0.80f), float3(1.15f, 0.96f, 0.52f), wakeFoamNoise * 0.50f);
    waterCol = mix(waterCol, wakeCol, clamp(foamMask * 0.68f, 0.0f, 0.85f));
  }

  float3 skyReflect = (u.themeIndex == 0u)
    ? float3(0.025f, 0.075f, 0.18f)
    : float3(0.020f, 0.060f, 0.18f);
  waterCol = mix(waterCol, skyReflect, fresnel * 0.36f);

  float distHorizonFade = max(smoothstep(115.0f, 255.0f, camDist), smoothstep(0.74f, 0.99f, in.radialT));
  float3 horizonCloudBase = float3(0.012f, 0.024f, 0.085f);
  waterCol = mix(waterCol, horizonCloudBase, distHorizonFade);

  return float4(waterCol, 1.0f);
}

// ─── Pass 4a: Near/Mid Quadtree 3D Watertight Plump 5-Pointed Stars ──────────

struct StarseaStarOut {
  float4 clipPos [[position]];
  float3 scenePos;
  float3 sceneNormal;
  float3 localPos;
  float3 baseColor;
  float armRho;
  float ridgeFactor;
  float domeMask;
  float isHero;
  float blinkAmount;
  float eyeGlanceX;
  float twinkleBoost;
  float waterClearance;
};

vertex StarseaStarOut starseaStarVertex(
  ushort amplificationID [[amplification_id]],
  const device StarseaStarVertex *vertices [[buffer(0)]],
  const device StarseaStarInstance *instances [[buffer(1)]],
  constant StarseaUniforms &u [[buffer(2)]],
  constant float4x4 *vpMatrices [[buffer(3)]],
  uint vid [[vertex_id]],
  uint iid [[instance_id]])
{
  StarseaStarVertex v = vertices[vid];
  StarseaStarInstance inst = instances[iid];
  uint viewIdx = min((uint)amplificationID, max(u.viewCount, 1u) - 1u);

  float phase = inst.animParams.x;
  float spinSpeed = inst.animParams.y;
  float paramZ = inst.animParams.z;
  float driftAmp = inst.animParams.w;
  float isHero = inst.colorAndKind.w;
  float scale = inst.positionAndScale.w;

  float rawW = v.positionAndDome.w;
  float domeMask = (rawW > 0.0f) ? 1.0f : 0.0f;
  float ridgeFactor = clamp(abs(rawW) - 1.0f, 0.0f, 1.0f);

  float2 drift = float2(
    cos(u.time * 0.52f + phase),
    sin(u.time * 0.45f + phase * 1.3f)) * driftAmp;
  float2 baseXZ = inst.positionAndScale.xz + drift;

  float2 wakePushXZ;
  float wakeLift = 0.0f;
  float wakeGlow = 0.0f;
  float hullRing = 0.0f;
  ss_boatWakeField(baseXZ, u, wakePushXZ, wakeLift, wakeGlow, hullRing);

  float2 finalXZ = baseXZ + wakePushXZ;
  float2 moonXZ = u.moonPositionAndRadius.xz;
  float3 waveN;
  float waveY = ss_waveHeightAndNormal(finalXZ, u.time, moonXZ, waveN);

  float bob = sin(u.time * 1.95f + phase * 2.1f) * (0.025f + 0.035f * isHero);
  float starCenterY = waveY + inst.positionAndScale.y + bob + wakeLift * 1.4f;

  float twinkleWave = sin(u.time * (2.2f + fract(phase) * 1.4f) + phase * 3.7f);
  float sPulse = 0.5f + 0.5f * sin(u.time * 3.4f + phase * 5.1f);
  float sPulse2 = sPulse * sPulse;
  float sparkleSpike = sPulse2 * sPulse2 * sPulse2;
  float scalePulse = 1.0f + 0.05f * twinkleWave + 0.14f * clamp(wakeGlow, 0.0f, 1.0f);

  float3 localP = v.positionAndDome.xyz;
  float3 localN = v.normalAndArm.xyz;
  float blinkAmount = 0.0f;
  float eyeGlanceX = 0.0f;

  if (isHero > 0.5f) {
    float blinkPeriod = max(paramZ, 2.4f);
    float2 toCam = u.cameraScene.xz - finalXZ;
    float distToBoat = length(u.boatPositionAndYaw.xz - finalXZ);
    float faceYaw = atan2(toCam.x, toCam.y) + 0.22f * sin(u.time * 1.15f + phase);

    float pitchUp = 0.98f + 0.08f * sin(u.time * 1.6f + phase);
    float cuteRoll = 0.14f * sin(u.time * 1.35f + phase * 1.7f) + wakeGlow * 0.28f;

    float cr = cos(cuteRoll), sr = sin(cuteRoll);
    float cp = cos(pitchUp), sp = sin(pitchUp);
    float cy = cos(faceYaw), sy = sin(faceYaw);

    float3 p1 = float3(localP.x * cr - localP.z * sr, localP.y, localP.x * sr + localP.z * cr);
    float3 n1 = float3(localN.x * cr - localN.z * sr, localN.y, localN.x * sr + localN.z * cr);

    float3 p2 = float3(p1.x, p1.y * cp - p1.z * sp, p1.y * sp + p1.z * cp);
    float3 n2 = float3(n1.x, n1.y * cp - n1.z * sp, n1.y * sp + n1.z * cp);

    localP = float3(p2.x * cy + p2.z * sy, p2.y, -p2.x * sy + p2.z * cy);
    localN = float3(n2.x * cy + n2.z * sy, n2.y, -n2.x * sy + n2.z * cy);

    float cycle = fract(u.time / blinkPeriod + phase * 0.15915f);
    float singleBlink = 1.0f - smoothstep(0.0f, 0.032f, abs(cycle - 0.045f));
    float nearBoat = smoothstep(14.0f, 4.5f, distToBoat);
    float secondBlink = (1.0f - smoothstep(0.0f, 0.028f, abs(cycle - 0.135f))) * nearBoat;
    blinkAmount = clamp(max(singleBlink, secondBlink), 0.0f, 1.0f);

    float2 toBoat = u.boatPositionAndYaw.xz - finalXZ;
    float boatBearing = atan2(toBoat.x, toBoat.y) - faceYaw;
    eyeGlanceX = clamp(sin(boatBearing) * 0.040f + 0.018f * sin(u.time * 0.95f + phase * 2.3f), -0.048f, 0.048f);
  } else {
    float yawSpin = phase + u.time * spinSpeed * 0.55f + wakeGlow * 1.25f;
    float cs = cos(yawSpin), ss = sin(yawSpin);
    float3 pSpin = float3(localP.x * cs - localP.z * ss, localP.y, localP.x * ss + localP.z * cs);
    float3 nSpin = float3(localN.x * cs - localN.z * ss, localN.y, localN.x * ss + localN.z * cs);

    float tiltAngle = paramZ + 0.13f * sin(u.time * 1.55f + phase * 1.9f) + wakeGlow * 0.55f;
    float ct = cos(tiltAngle), st = sin(tiltAngle);
    float3 pTilt = float3(pSpin.x, pSpin.y * ct - pSpin.z * st, pSpin.y * st + pSpin.z * ct);
    float3 nTilt = float3(nSpin.x, nSpin.y * ct - nSpin.z * st, nSpin.y * st + nSpin.z * ct);

    float tiltAz = phase * 2.37f + u.time * 0.22f * spinSpeed;
    float ca = cos(tiltAz), sa = sin(tiltAz);
    float3 pRot = float3(pTilt.x * ca + pTilt.z * sa, pTilt.y, -pTilt.x * sa + pTilt.z * ca);
    float3 nRot = float3(nTilt.x * ca + nTilt.z * sa, nTilt.y, -nTilt.x * sa + nTilt.z * ca);

    float3 upAxis = normalize(mix(float3(0.0f, 1.0f, 0.0f), waveN, 0.82f));
    float3 refFwd = abs(upAxis.z) < 0.95f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 rightAxis = normalize(cross(upAxis, refFwd));
    float3 fwdAxis = cross(rightAxis, upAxis);

    localP = rightAxis * pRot.x + upAxis * pRot.y + fwdAxis * pRot.z;
    localN = normalize(rightAxis * nRot.x + upAxis * nRot.y + fwdAxis * nRot.z);
  }

  float3 scenePos = float3(finalXZ.x, starCenterY, finalXZ.y) + localP * (scale * scalePulse);
  float3 worldPos = ss_sceneToWorldPos(scenePos, u);

  StarseaStarOut out;
  out.clipPos = vpMatrices[viewIdx] * float4(worldPos, 1.0f);
  out.scenePos = scenePos;
  out.sceneNormal = normalize(localN);
  out.localPos = v.positionAndDome.xyz;
  out.baseColor = inst.colorAndKind.rgb;
  out.armRho = v.normalAndArm.w;
  out.ridgeFactor = ridgeFactor;
  out.domeMask = domeMask;
  out.isHero = isHero;
  out.blinkAmount = blinkAmount;
  out.eyeGlanceX = eyeGlanceX;
  out.twinkleBoost = sparkleSpike * 0.42f + clamp(0.5f + 0.5f * twinkleWave, 0.0f, 1.0f) * 0.18f + wakeGlow * 0.52f;
  out.waterClearance = scenePos.y - waveY;
  return out;
}

fragment float4 starseaStarFragment(
  StarseaStarOut in [[stage_in]],
  constant StarseaUniforms &u [[buffer(0)]])
{
  float3 N = normalize(in.sceneNormal);
  float3 toCam = u.cameraScene.xyz - in.scenePos;
  float camDist = length(toCam);
  float3 V = toCam / max(camDist, 1e-4f);
  float ndv = saturate(dot(N, V));

  // Geometric screen-derivative anti-aliasing: dampens sub-pixel HDR rim/specular spikes
  // along high-curvature rounded star edges, complementing 4x hardware Memoryless MSAA!
  float edgeAA = clamp(fwidth(ndv) * 1.6f, 0.0f, 0.42f);
  float rim = pow(1.0f - ndv, 2.2f) * (1.0f - edgeAA * 0.65f);

  float3 warmValley = pow(max(in.baseColor, float3(0.02f)), float3(1.52f)) * 0.56f;
  float crownGlow = pow(1.0f - smoothstep(0.0f, 0.84f, in.armRho), 1.55f);
  float spineGlow = pow(in.ridgeFactor, 1.35f) * (1.0f - in.armRho * 0.42f) * 0.46f;
  float3 incandescentHeart = mix(in.baseColor * 1.24f, float3(1.70f, 1.50f, 0.86f), 0.45f);

  float3 starCol = mix(warmValley, in.baseColor * 1.08f, 0.38f + 0.62f * ndv);
  starCol = mix(starCol, incandescentHeart, clamp(crownGlow * 0.68f + spineGlow, 0.0f, 1.0f));

  float3 L = normalize(float3(-0.34f, 0.84f, -0.42f));
  float facetLit = 0.52f + 0.48f * saturate(dot(N, L) * 0.74f + 0.26f);
  float3 H = normalize(L + V);
  float specExp = mix(38.0f, 12.0f, edgeAA);
  float crystalSpec = pow(saturate(dot(N, H)), specExp) * (0.55f - 0.25f * edgeAA);

  starCol = starCol * facetLit + in.baseColor * (rim * 0.34f + in.twinkleBoost * 0.48f) + crystalSpec;

  float waterKiss = 1.0f - smoothstep(-0.02f, 0.08f, in.waterClearance);
  starCol = mix(starCol, starCol + float3(0.10f, 0.46f, 0.38f), waterKiss * 0.30f);

  // Kawaii Blinking & Glancing Eyes on Curated Spirit Stars ("漂流星") with fwidth SDF AA!
  if (in.isHero > 0.5f && in.domeMask > 0.5f) {
    float2 faceXY = float2(in.localPos.x, -in.localPos.z);

    float eyeOpen = max(1.0f - in.blinkAmount * 0.90f, 0.085f);
    float2 leftEyeCenter = float2(-0.155f + in.eyeGlanceX, 0.032f);
    float2 rightEyeCenter = float2(0.155f + in.eyeGlanceX, 0.032f);

    float smileArchL = in.blinkAmount * 0.34f * pow((faceXY.x - leftEyeCenter.x) / 0.065f, 2.0f);
    float smileArchR = in.blinkAmount * 0.34f * pow((faceXY.x - rightEyeCenter.x) / 0.065f, 2.0f);

    float2 dL = float2(
      (faceXY.x - leftEyeCenter.x) / 0.054f,
      (faceXY.y - leftEyeCenter.y + smileArchL * 0.042f) / (0.082f * eyeOpen));
    float2 dR = float2(
      (faceXY.x - rightEyeCenter.x) / 0.054f,
      (faceXY.y - rightEyeCenter.y + smileArchR * 0.042f) / (0.082f * eyeOpen));

    float eyeDist = min(length(dL), length(dR));
    float eyeAA = clamp(fwidth(eyeDist), 0.09f, 0.22f);
    float eyeMask = 1.0f - smoothstep(1.0f - eyeAA, 1.0f + eyeAA * 0.5f, eyeDist);

    float2 catch1L = (faceXY - (leftEyeCenter + float2(0.016f, 0.028f * eyeOpen))) / 0.020f;
    float2 catch1R = (faceXY - (rightEyeCenter + float2(0.016f, 0.028f * eyeOpen))) / 0.020f;
    float2 catch2L = (faceXY - (leftEyeCenter + float2(-0.018f, -0.022f * eyeOpen))) / 0.011f;
    float2 catch2R = (faceXY - (rightEyeCenter + float2(-0.018f, -0.022f * eyeOpen))) / 0.011f;
    float catchMask = (
      (1.0f - smoothstep(0.65f, 1.05f, min(length(catch1L), length(catch1R))))
      + 0.65f * (1.0f - smoothstep(0.65f, 1.05f, min(length(catch2L), length(catch2R))))
    ) * smoothstep(0.35f, 0.75f, eyeOpen);

    float2 mouthP = faceXY - float2(0.0f, -0.078f);
    float mouthArc = abs(mouthP.y - 1.75f * mouthP.x * mouthP.x) / 0.013f;
    float mouthSpan = smoothstep(0.062f, 0.038f, abs(mouthP.x));
    float mouthAA = clamp(fwidth(mouthArc), 0.12f, 0.45f);
    float mouthMask = (1.0f - smoothstep(0.50f, 0.95f + mouthAA, mouthArc)) * mouthSpan;

    float2 blushL = float2((faceXY.x + 0.245f) / 0.068f, (faceXY.y + 0.052f) / 0.042f);
    float2 blushR = float2((faceXY.x - 0.245f) / 0.068f, (faceXY.y + 0.052f) / 0.042f);
    float blushMask = 1.0f - smoothstep(0.45f, 1.05f, min(length(blushL), length(blushR)));

    starCol = mix(starCol, float3(1.25f, 0.46f, 0.48f), blushMask * 0.45f);
    float3 plumEspressoEye = float3(0.065f, 0.030f, 0.085f);
    starCol = mix(starCol, plumEspressoEye, max(eyeMask, mouthMask * 0.80f));
    starCol = mix(starCol, float3(1.55f, 1.55f, 1.60f), clamp(catchMask, 0.0f, 1.0f) * eyeMask);
  }

  float distFade = smoothstep(92.0f, 145.0f, camDist);
  starCol = mix(starCol, float3(0.014f, 0.028f, 0.095f), distFade * 0.55f);

  return float4(starCol, 1.0f);
}

// ─── Pass 4b: Mid/Far Quadtree Analytic Anti-Aliased & Soft-Focus Star Sprites

struct StarseaSoftStarOut {
  float4 clipPos [[position]];
  float2 quadUV;
  float3 color;
  float clarity;
  float isBokeh;
  float rotAngle;
  float distFade;
};

vertex StarseaSoftStarOut starseaSoftStarVertex(
  ushort amplificationID [[amplification_id]],
  const device StarseaSoftStarInstance *instances [[buffer(0)]],
  constant StarseaUniforms &u [[buffer(1)]],
  constant float4x4 *vpMatrices [[buffer(2)]],
  constant float4 *packedClarity [[buffer(3)]],
  uint vid [[vertex_id]],
  uint iid [[instance_id]])
{
  const float2 corners[6] = {
    float2(-1.0f, -1.0f), float2(1.0f, -1.0f), float2(-1.0f, 1.0f),
    float2(-1.0f, 1.0f), float2(1.0f, -1.0f), float2(1.0f, 1.0f),
  };

  StarseaSoftStarInstance inst = instances[iid];
  uint viewIdx = min((uint)amplificationID, max(u.viewCount, 1u) - 1u);
  float2 corner = corners[vid % 6u];

  float rawPhase = inst.colorAndPhase.w;
  float isBokeh = (rawPhase >= 12.0f) ? 1.0f : 0.0f;
  float phase = rawPhase - isBokeh * 16.0f;

  float2 xz = inst.positionAndSize.xz;
  float2 moonXZ = u.moonPositionAndRadius.xz;
  float clarity = ss_sampleTileClarity(xz, packedClarity);

  float wakeLift = 0.0f;
  if (clarity > 0.45f) {
    float2 pushXZ;
    float wakeGlow = 0.0f;
    float hullRing = 0.0f;
    ss_boatWakeField(xz, u, pushXZ, wakeLift, wakeGlow, hullRing);
    xz += pushXZ;
  }

  float waveY = ss_waveHeight(xz, u.time, moonXZ) + wakeLift;
  float3 center = float3(xz.x, waveY + inst.positionAndSize.y + 0.03f, xz.y);

  float3 toCam = u.cameraScene.xyz - center;
  float dist = max(length(toCam), 0.1f);
  float3 fwd = toCam / dist;

  // Semi-horizontal water-hugging tilt at mid range, smoothly facing viewer in the far distance
  float3 tiltedNormal = normalize(mix(float3(0.0f, 0.72f, 0.0f) + fwd * 0.45f, fwd, 1.0f - clarity));
  float3 refUp = float3(0.0f, 1.0f, 0.0f);
  float3 right = normalize(cross(refUp, fwd));
  float3 up = normalize(cross(tiltedNormal, right));

  // Gently widen radius as clarity drops to 0 so distant stars blur softly without losing energy!
  float softScale = mix(1.42f, 1.0f, clarity);
  float radius = inst.positionAndSize.w * softScale;

  float3 billPos = center + (right * corner.x + up * corner.y) * radius;
  float twinkle = 0.84f + 0.16f * sin(u.time * 2.1f + phase * 3.1f);
  float distFade = (1.0f - smoothstep(175.0f, 275.0f, dist)) * twinkle;

  StarseaSoftStarOut out;
  out.clipPos = vpMatrices[viewIdx] * float4(ss_sceneToWorldPos(billPos, u), 1.0f);
  out.quadUV = corner;
  out.color = inst.colorAndPhase.rgb;
  out.clarity = clarity;
  out.isBokeh = isBokeh;
  out.rotAngle = phase + u.time * 0.25f;
  out.distFade = distFade;
  return out;
}

fragment float4 starseaSoftStarFragment(
  StarseaSoftStarOut in [[stage_in]],
  constant StarseaUniforms &u [[buffer(0)]])
{
  // Evaluate UV derivative in uniform control flow BEFORE discard_fragment!
  float uvDeriv = max(fwidth(in.quadUV.x), fwidth(in.quadUV.y));
  float r = length(in.quadUV);
  if (r > 1.0f) {
    discard_fragment();
  }

  float alpha;
  float3 col;

  if (in.isBokeh > 0.5f) {
    // Far-field consolidated dreamy star-river bokeh: ultra-smooth out-of-focus glow!
    float smoothWindow = (1.0f - r) * (1.0f - r);
    float bokehCore = exp(-r * r * 3.4f) * smoothWindow;
    alpha = clamp(bokehCore * 0.48f * in.distFade, 0.0f, 0.72f);
    col = mix(in.color * 0.92f, float3(1.46f, 1.32f, 0.80f), bokehCore * 0.36f);
  } else {
    // Analytic 5-pointed star SDF with 10-facet pseudo-3D volumetric ridge lighting at mid range
    // and smooth Gaussian defocus blur in the far distance!
    float ca = cos(in.rotAngle), sa = sin(in.rotAngle);
    float2 p = float2(in.quadUV.x * ca - in.quadUV.y * sa, in.quadUV.x * sa + in.quadUV.y * ca);
    float starD = ss_sdStar5(p, 0.56f, 0.50f) - 0.06f;

    float blurWidth = max(uvDeriv * 1.35f, mix(0.30f, 0.036f, in.clarity));
    float starBody = 1.0f - smoothstep(-blurWidth * 0.55f, blurWidth, starD);
    float softHalo = exp(-r * r * 4.1f) * (1.0f - r) * mix(0.30f, 0.18f, in.clarity);

    // Reconstruct 10-facet 3D plump-star dome normal & bevel depth so mid-range SDF stars
    // match adjacent 3D stars seamlessly without looking flat!
    float facetWeight = smoothstep(0.06f, 0.40f, in.clarity);
    float inward = clamp(-starD / 0.30f, 0.0f, 1.0f);
    float sectorPeriod = 2.0f * M_PI_F / 5.0f;
    float halfSector = M_PI_F / 5.0f;
    float theta = atan2(p.x, p.y) + M_PI_F + halfSector;
    float wrapped = theta - floor(theta / sectorPeriod) * sectorPeriod - halfSector;
    float ridge = 1.0f - abs(wrapped) / halfSector;
    float sideSign = (wrapped >= 0.0f) ? 1.0f : -1.0f;
    float2 armDir = normalize(p + float2(1e-5f));
    float2 armPerp = float2(-armDir.y, armDir.x) * sideSign;
    float2 bevelXY = armDir * ((1.0f - inward) * 0.55f) + armPerp * ((1.0f - ridge) * 0.48f);
    float2 worldSlope = float2(bevelXY.x * ca + bevelXY.y * sa, -bevelXY.x * sa + bevelXY.y * ca);
    float3 Np = normalize(float3(worldSlope.x, 0.55f + 0.45f * inward, worldSlope.y));

    float3 keyL = normalize(float3(-0.34f, 0.84f, -0.42f));
    float facetLit = mix(1.0f, 0.54f + 0.52f * saturate(dot(Np, keyL) * 0.75f + 0.25f), facetWeight);
    float3 warmValley = pow(max(in.color, float3(0.02f)), float3(1.52f)) * 0.58f;
    float3 incandescentHeart = mix(in.color * 1.22f, float3(1.68f, 1.48f, 0.86f), 0.44f);
    float crown = clamp(inward * 0.72f + ridge * inward * 0.38f, 0.0f, 1.0f);

    float3 shaded3D = mix(warmValley, incandescentHeart, crown) * facetLit;
    float3 softFarCol = mix(in.color * 0.94f, float3(1.56f, 1.40f, 0.84f), (1.0f - smoothstep(0.0f, 0.58f, r)) * 0.44f);
    col = mix(softFarCol, shaded3D, facetWeight);
    alpha = clamp((starBody * mix(0.74f, 0.96f, in.clarity) + softHalo) * in.distFade, 0.0f, 0.98f);
  }

  // Premultiplied alpha output for clean, halo-free edge compositing
  return float4(col * alpha, alpha);
}

// ─── Pass 5: Near/Mid Quadtree Handcrafted Floating Sea Curios ───────────────

struct StarseaToyOut {
  float4 clipPos [[position]];
  float3 scenePos;
  float3 sceneNormal;
  float4 colorAndGlow;
};

vertex StarseaToyOut starseaToyVertex(
  ushort amplificationID [[amplification_id]],
  const device StarseaToyVertex *vertices [[buffer(0)]],
  const device StarseaToyInstance *instances [[buffer(1)]],
  constant StarseaUniforms &u [[buffer(2)]],
  constant float4x4 *vpMatrices [[buffer(3)]],
  uint vid [[vertex_id]],
  uint iid [[instance_id]])
{
  StarseaToyVertex v = vertices[vid];
  StarseaToyInstance inst = instances[iid];
  uint viewIdx = min((uint)amplificationID, max(u.viewCount, 1u) - 1u);

  float baseYaw = inst.yawAndPhase.x;
  float phase = inst.yawAndPhase.y;
  float spinSeed = inst.yawAndPhase.z;
  float scale = inst.positionAndScale.w;

  float2 baseXZ = inst.positionAndScale.xz + float2(
    sin(u.time * 0.36f + phase) * 0.32f,
    cos(u.time * 0.31f + phase) * 0.32f);

  float2 wakePushXZ;
  float wakeLift = 0.0f;
  float wakeGlow = 0.0f;
  float hullRing = 0.0f;
  ss_boatWakeField(baseXZ, u, wakePushXZ, wakeLift, wakeGlow, hullRing);

  float2 finalXZ = baseXZ + wakePushXZ * 1.1f;
  float2 moonXZ = u.moonPositionAndRadius.xz;
  float3 waveN;
  float waveY = ss_waveHeightAndNormal(finalXZ, u.time, moonXZ, waveN);

  float yaw = baseYaw + sin(u.time * 0.42f * spinSeed + phase) * 0.42f + wakeGlow * 0.55f;
  float cy = cos(yaw), sy = sin(yaw);
  float3 lp = v.position.xyz * scale;
  float3 ln = v.normal.xyz;

  float3 pSpin = float3(lp.x * cy - lp.z * sy, lp.y, lp.x * sy + lp.z * cy);
  float3 nSpin = float3(ln.x * cy - ln.z * sy, ln.y, ln.x * sy + ln.z * cy);

  float3 upAxis = normalize(mix(float3(0.0f, 1.0f, 0.0f), waveN, 0.85f));
  float3 refFwd = abs(upAxis.z) < 0.95f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
  float3 rightAxis = normalize(cross(upAxis, refFwd));
  float3 fwdAxis = cross(rightAxis, upAxis);

  float bob = sin(u.time * 1.85f + phase) * 0.035f;
  float3 scenePos =
    float3(finalXZ.x, waveY + inst.positionAndScale.y + bob + wakeLift, finalXZ.y)
    + rightAxis * pSpin.x + upAxis * pSpin.y + fwdAxis * pSpin.z;
  float3 sceneNrm = normalize(rightAxis * nSpin.x + upAxis * nSpin.y + fwdAxis * nSpin.z);

  StarseaToyOut out;
  out.clipPos = vpMatrices[viewIdx] * float4(ss_sceneToWorldPos(scenePos, u), 1.0f);
  out.scenePos = scenePos;
  out.sceneNormal = sceneNrm;
  out.colorAndGlow = v.colorAndGlow;
  return out;
}

fragment float4 starseaToyFragment(
  StarseaToyOut in [[stage_in]],
  constant StarseaUniforms &u [[buffer(0)]])
{
  float3 N = normalize(in.sceneNormal);
  float3 toCam = u.cameraScene.xyz - in.scenePos;
  float camDist = length(toCam);
  float3 V = toCam / max(camDist, 1e-4f);
  float3 L = normalize(float3(-0.22f, 0.86f, -0.44f));

  float ndv = saturate(dot(N, V));
  float edgeAA = clamp(fwidth(ndv) * 1.5f, 0.0f, 0.35f);

  float diff = 0.52f + 0.48f * saturate(dot(N, L) * 0.65f + 0.35f);
  float3 H = normalize(L + V);
  float spec = pow(saturate(dot(N, H)), mix(38.0f, 14.0f, edgeAA)) * 0.42f;
  float rim = pow(1.0f - ndv, 2.2f) * 0.28f * (1.0f - edgeAA * 0.5f);

  float glow = in.colorAndGlow.w;
  float3 shaded = in.colorAndGlow.rgb * diff + spec + in.colorAndGlow.rgb * rim;
  float3 emissiveStar = mix(in.colorAndGlow.rgb * 1.25f, float3(1.65f, 1.50f, 0.98f), 0.42f) + spec;
  float3 col = mix(shaded, emissiveStar, clamp(glow, 0.0f, 1.0f));

  col = mix(col, float3(0.014f, 0.028f, 0.095f), smoothstep(80.0f, 130.0f, camDist) * 0.72f);
  return float4(col, 1.0f);
}

// ─── Pass 6: Near/Mid Soft Exponential Optical Bloom Halos & Lagoon Stardust ─

struct StarseaGlowOut {
  float4 clipPos [[position]];
  float2 quadUV;
  float3 color;
  float alpha;
  float mode;
};

vertex StarseaGlowOut starseaGlowVertex(
  ushort amplificationID [[amplification_id]],
  const device StarseaGlowInstance *instances [[buffer(0)]],
  constant StarseaUniforms &u [[buffer(1)]],
  constant float4x4 *vpMatrices [[buffer(2)]],
  uint vid [[vertex_id]],
  uint iid [[instance_id]])
{
  const float2 corners[6] = {
    float2(-1.0f, -1.0f), float2(1.0f, -1.0f), float2(-1.0f, 1.0f),
    float2(-1.0f, 1.0f), float2(1.0f, -1.0f), float2(1.0f, 1.0f),
  };

  StarseaGlowInstance inst = instances[iid];
  uint viewIdx = min((uint)amplificationID, max(u.viewCount, 1u) - 1u);
  float2 corner = corners[vid % 6u];
  float mode = inst.colorAndMode.w;
  float radius = inst.positionAndSize.w;

  float3 center = inst.positionAndSize.xyz;
  float phase = fract(sin(float(iid) * 12.9898f) * 43758.5453f) * 6.283185f;
  float2 moonXZ = u.moonPositionAndRadius.xz;

  if (mode < 0.5f) {
    float2 pushXZ;
    float wakeLift = 0.0f;
    float wakeGlow = 0.0f;
    float hullRing = 0.0f;
    ss_boatWakeField(center.xz, u, pushXZ, wakeLift, wakeGlow, hullRing);
    center.xz += pushXZ;
    center.y += ss_waveHeight(center.xz, u.time, moonXZ) + wakeLift;
    radius *= (0.88f + 0.25f * wakeGlow);
  } else if (mode > 1.5f) {
    float rise = fract(u.time * 0.065f + phase * 0.159f);
    center.y = 0.35f + rise * 14.5f;
    center.x += sin(u.time * 0.7f + phase) * 0.55f;
    radius *= sin(rise * M_PI_F);
  }

  float3 toCam = u.cameraScene.xyz - center;
  float dist = max(length(toCam), 0.1f);
  float3 fwd = toCam / dist;
  float3 worldUp = float3(0.0f, 1.0f, 0.0f);
  float3 right = normalize(cross(worldUp, fwd));
  float3 up = cross(fwd, right);

  float3 billPos = center + (right * corner.x + up * corner.y) * radius;
  float twinkle = 0.76f + 0.24f * sin(u.time * 2.6f + phase);
  float distFade = 1.0f - smoothstep(68.0f, 118.0f, dist);

  StarseaGlowOut out;
  out.clipPos = vpMatrices[viewIdx] * float4(ss_sceneToWorldPos(billPos, u), 1.0f);
  out.quadUV = corner;
  out.color = inst.colorAndMode.rgb;
  out.alpha = ((mode < 0.5f) ? 0.22f : ((mode < 1.5f) ? 0.22f : 0.62f))
    * twinkle * ((mode > 0.5f) ? 1.0f : distFade);
  out.mode = mode;
  return out;
}

fragment float4 starseaGlowFragment(StarseaGlowOut in [[stage_in]]) {
  float r = length(in.quadUV);
  if (r > 1.0f) {
    discard_fragment();
  }
  float smoothEdge = (1.0f - r) * (1.0f - r);
  float gaussianCore = exp(-r * r * 5.2f) * smoothEdge;
  float crossRay = (in.mode > 1.5f)
    ? (exp(-abs(in.quadUV.x) * 14.0f) * exp(-abs(in.quadUV.y) * 3.0f)
       + exp(-abs(in.quadUV.y) * 14.0f) * exp(-abs(in.quadUV.x) * 3.0f)) * 0.28f * smoothEdge
    : 0.0f;
  float intensity = (gaussianCore + crossRay) * in.alpha;
  return float4(in.color * intensity, intensity);
}
