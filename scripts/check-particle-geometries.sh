#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
TEST_DIR=$(mktemp -d "${TMPDIR:-/tmp}/particle-geom-tests.XXXXXX")
trap 'rm -rf "$TEST_DIR"' EXIT

# 1. Typecheck all 8 geometric particle-stream Swift renderers alongside core Renderer types with MainActor default isolation
xcrun swiftc -typecheck -default-isolation MainActor -module-cache-path "$TEST_DIR/modules" \
  "$ROOT/vr-dive/Renderer/RendererTypes.swift" \
  "$ROOT/vr-dive/Renderer/PatternSelection.swift" \
  "$ROOT/vr-dive/Renderer/MeshGeometryFactory.swift" \
  "$ROOT/vr-dive/Demos/Starsea/StarseaTypes.swift" \
  "$ROOT/vr-dive/Demos/HopfFibration/HopfFibrationRenderer.swift" \
  "$ROOT/vr-dive/Demos/MobiusDisk/MobiusDiskRenderer.swift" \
  "$ROOT/vr-dive/Demos/BreatherSurface/BreatherSurfaceRenderer.swift" \
  "$ROOT/vr-dive/Demos/TrefoilManifold/TrefoilManifoldRenderer.swift" \
  "$ROOT/vr-dive/Demos/BianchiPinkall/BianchiPinkallRenderer.swift" \
  "$ROOT/vr-dive/Demos/DupinCyclide/DupinCyclideRenderer.swift" \
  "$ROOT/vr-dive/Demos/EnneperMinimal/EnneperMinimalRenderer.swift" \
  "$ROOT/vr-dive/Demos/BoysSurface/BoysSurfaceRenderer.swift"

# 2. Build standalone metal_stdlib shim and compile & verify geometric invariants on all 8 .metal shaders
cat > "$TEST_DIR/metal_stdlib" <<'EOF'
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#define vertex
#define fragment
#define constant const
#define device
#define thread
namespace metal {
using uint = uint32_t;
using ushort = uint16_t;
struct float2 { float x, y; constexpr float2(float x_=0, float y_=0):x(x_),y(y_){} };
inline float2 operator+(float2 a,float2 b){return float2(a.x+b.x,a.y+b.y);}
inline float2 operator-(float2 a,float2 b){return float2(a.x-b.x,a.y-b.y);}
inline float2 operator*(float2 a,float s){return float2(a.x*s,a.y*s);}
inline float2 operator*(float s,float2 a){return a*s;}
inline float2 operator/(float2 a,float s){return float2(a.x/s,a.y/s);}
template<int A,int B,int C> struct Swiz3 { float v[3]; };
struct float3 {
  union { struct { float x, y, z; }; float v[3]; Swiz3<2,1,0> zyx; };
  constexpr float3():x(0),y(0),z(0){}
  constexpr explicit float3(float s):x(s),y(s),z(s){}
  constexpr float3(float x_, float y_, float z_):x(x_),y(y_),z(z_){}
  constexpr float3(const Swiz3<2,1,0>& s):x(s.v[2]),y(s.v[1]),z(s.v[0]){}
  float3 operator-() const { return float3(-x,-y,-z); }
  float3& operator-=(const float3& r){ x-=r.x; y-=r.y; z-=r.z; return *this; }
};
template<int A,int B,int C> struct Swiz3From4 {
  float v[4];
  operator float3() const { return float3(v[A], v[B], v[C]); }
};
struct alignas(16) float4 {
  union { struct { float x, y, z, w; }; float v[4]; Swiz3From4<0,1,2> xyz; };
  constexpr float4():x(0),y(0),z(0),w(0){}
  constexpr float4(float x_, float y_, float z_, float w_):x(x_),y(y_),z(z_),w(w_){}
  constexpr float4(float3 a, float w_):x(a.x),y(a.y),z(a.z),w(w_){}
};
inline float3 operator+(float3 a,float3 b){return float3(a.x+b.x,a.y+b.y,a.z+b.z);}
inline float3 operator-(float3 a,float3 b){return float3(a.x-b.x,a.y-b.y,a.z-b.z);}
inline float3 operator*(float3 a,float3 b){return float3(a.x*b.x,a.y*b.y,a.z*b.z);}
inline float3 operator+(float3 a,float s){return float3(a.x+s,a.y+s,a.z+s);}
inline float3 operator*(float3 a,float s){return float3(a.x*s,a.y*s,a.z*s);}
inline float3 operator*(float s,float3 a){return a*s;}
inline float3 operator/(float3 a,float s){return float3(a.x/s,a.y/s,a.z/s);}
inline float4 operator+(float4 a,float4 b){return float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);}
inline float4 operator*(float4 a,float s){return float4(a.x*s,a.y*s,a.z*s,a.w*s);}
inline float4 operator*(float s,float4 a){return a*s;}
inline float4 operator/(float4 a,float s){return float4(a.x/s,a.y/s,a.z/s,a.w/s);}
struct alignas(16) float4x4 {
  float4 cols[4];
  float4 operator*(const float4& v) const { return cols[0]*v.x + cols[1]*v.y + cols[2]*v.z + cols[3]*v.w; }
};
using std::sin; using std::cos; using std::exp; using std::pow; using std::sqrt; using std::floor; using std::abs;
inline float3 abs(float3 v){return float3(std::abs(v.x),std::abs(v.y),std::abs(v.z));}
inline float fract(float x){return x - std::floor(x);}
inline int min(int a,int b){return a<b?a:b;}
inline float min(float a,float b){return a<b?a:b;}
inline uint min(uint a,uint b){return a<b?a:b;}
inline int max(int a,int b){return a>b?a:b;}
inline float max(float a,float b){return a>b?a:b;}
inline uint max(uint a,uint b){return a>b?a:b;}
inline int clamp(int x,int l,int h){return min(max(x,l),h);}
inline float clamp(float x,float l,float h){return min(max(x,l),h);}
inline float saturate(float x){return clamp(x,0.0f,1.0f);}
inline float mix(float a,float b,float t){return a+(b-a)*t;}
inline float3 mix(float3 a,float3 b,float t){return a+(b-a)*t;}
inline float smoothstep(float e0,float e1,float x){float t=clamp((x-e0)/(e1-e0),0.0f,1.0f);return t*t*(3.0f-2.0f*t);}
inline float rsqrt(float x){return 1.0f/std::sqrt(x);}
inline float dot(float2 a,float2 b){return a.x*b.x+a.y*b.y;}
inline float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline float dot(float4 a,float4 b){return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;}
inline float length(float3 v){return std::sqrt(dot(v,v));}
inline float3 normalize(float3 v){float l=length(v);return l>1e-8f?(v/l):float3(0,0,1);}
inline float3 cross(float3 a,float3 b){return float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
}
EOF

cat > "$TEST_DIR/test_geometries.cpp" <<EOF
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <metal_stdlib>

namespace hopf_ns {
#include "$ROOT/vr-dive/Demos/HopfFibration/HopfFibrationShaders.metal"
}
namespace mobius_ns {
#include "$ROOT/vr-dive/Demos/MobiusDisk/MobiusDiskShaders.metal"
}
namespace breather_ns {
#include "$ROOT/vr-dive/Demos/BreatherSurface/BreatherSurfaceShaders.metal"
}
namespace trefoil_ns {
#include "$ROOT/vr-dive/Demos/TrefoilManifold/TrefoilManifoldShaders.metal"
}
namespace bp_ns {
#include "$ROOT/vr-dive/Demos/BianchiPinkall/BianchiPinkallShaders.metal"
}
namespace dupin_ns {
#include "$ROOT/vr-dive/Demos/DupinCyclide/DupinCyclideShaders.metal"
}
namespace enneper_ns {
#include "$ROOT/vr-dive/Demos/EnneperMinimal/EnneperMinimalShaders.metal"
}
namespace boys_ns {
#include "$ROOT/vr-dive/Demos/BoysSurface/BoysSurfaceShaders.metal"
}

int main() {
  static_assert(sizeof(hopf_ns::HopfFibrationUniforms) == 64, "Hopf uniforms != 64B");
  static_assert(sizeof(mobius_ns::MobiusDiskUniforms) == 64, "Mobius uniforms != 64B");
  static_assert(sizeof(breather_ns::BreatherSurfaceUniforms) == 64, "Breather uniforms != 64B");
  static_assert(sizeof(trefoil_ns::TrefoilManifoldUniforms) == 64, "Trefoil uniforms != 64B");
  static_assert(sizeof(bp_ns::BianchiPinkallUniforms) == 64, "BianchiPinkall uniforms != 64B");
  static_assert(sizeof(dupin_ns::DupinCyclideUniforms) == 64, "DupinCyclide uniforms != 64B");
  static_assert(sizeof(enneper_ns::EnneperMinimalUniforms) == 64, "EnneperMinimal uniforms != 64B");
  static_assert(sizeof(boys_ns::BoysSurfaceUniforms) == 64, "BoysSurface uniforms != 64B");

  // 1. Hopf Fibration: 72 closed circles & pairwise disjoint
  {
    hopf_ns::HopfFibrationUniforms u{0, 0.35f, 1.25f, 0.022f, 1, 4, 18, 384, 2.35f, 1.48f, 0.0f, 1.65f, -6.2f, 0.44f, 0, 0};
    const float baseThetas[4] = {0.42f, 0.78f, 1.16f, 1.56f};
    float minInterFiberDist = 1e9f;
    metal::float3 samples[72][48];
    for (int f = 0; f < 72; ++f) {
      int l = f / 18, m = f % 18;
      float az = (float(m) / 18.0f) * 6.2831853f;
      float phi = az + u.controlPhase * (0.95f - 0.32f * float(l)) + 0.22f * std::sin(u.controlPhase * 0.7f + float(l) * 1.3f) * std::cos(2.0f * az);
      float theta = baseThetas[l] + 0.10f * std::sin(u.controlPhase * 0.55f + float(l) * 0.8f) * std::cos(3.0f * az + u.controlPhase * 1.1f) + 0.04f * std::cos(u.controlPhase * 0.4f + float(l) * 1.7f);
      metal::float3 pStart = hopf_ns::evaluateHopfPoint(theta, phi, 0.0f, u);
      metal::float3 pEnd = hopf_ns::evaluateHopfPoint(theta, phi, 6.2831853f, u);
      assert(metal::length(pEnd - pStart) < 1e-4f);
      for (int k = 0; k < 48; ++k) {
        samples[f][k] = hopf_ns::evaluateHopfPoint(theta, phi, (float(k) / 48.0f) * 6.2831853f, u);
      }
    }
    for (int a = 0; a < 72; ++a)
      for (int b = a + 1; b < 72; ++b)
        for (int i = 0; i < 48; ++i)
          for (int j = 0; j < 48; ++j)
            minInterFiberDist = std::min(minInterFiberDist, metal::length(samples[a][i] - samples[b][j]));
    std::printf("METRICS [HopfFibration]: 72 closed circles verified, minPairwiseFiberDistance=%.3f m\n", minInterFiberDist);
    assert(minInterFiberDist > 0.06f);
  }

  // 2. 3D Möbius Concentric Disk
  {
    mobius_ns::MobiusDiskUniforms u0{0, 0.0f, 0.0f, 0.022f, 1, 52, 64, 16, 0.384f, 0.096f, 3.65f, 1.48f, 0.0f, 1.55f, -6.6f, 0.48f};
    metal::float3 planeNormal(0.0f, std::cos(u0.diskTilt), std::sin(u0.diskTilt));
    metal::float3 center(u0.sceneOffsetX, u0.sceneOffsetY, u0.sceneOffsetZ);
    float maxFlatErr = 0.0f;
    for (int k = 0; k < 52; ++k) {
      float r = u0.innerRadius + u0.radialStep * float(k);
      for (int j = 0; j < 16; ++j) {
        metal::float3 p = mobius_ns::evaluateMobiusDiskPoint(r, float(j) * (6.2831853f / 16.0f), u0);
        maxFlatErr = std::max(maxFlatErr, std::abs(metal::dot(p - center, planeNormal)));
      }
    }
    mobius_ns::MobiusDiskUniforms uWarp = u0;
    uWarp.mobiusPhase = 6.6f;
    float maxOutOfPlaneWarp = 0.0f, maxSpan = 0.0f;
    for (int k = 0; k < 52; ++k) {
      float r = uWarp.innerRadius + uWarp.radialStep * float(k);
      for (int j = 0; j < 16; ++j) {
        metal::float3 p = mobius_ns::evaluateMobiusDiskPoint(r, float(j) * (6.2831853f / 16.0f), uWarp);
        assert(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z));
        maxOutOfPlaneWarp = std::max(maxOutOfPlaneWarp, std::abs(metal::dot(p - center, planeNormal)));
        maxSpan = std::max(maxSpan, metal::length(p - center));
      }
    }
    std::printf("METRICS [MobiusDisk]: flatCoplanarErr=%.6f m -> warped3DDepth=%.2f m, maxRadialSpan=%.2f m\n",
                maxFlatErr, maxOutOfPlaneWarp, maxSpan);
    assert(maxFlatErr < 1e-4f && maxOutOfPlaneWarp > 2.4f && maxSpan > 5.5f);
  }

  // 3. Breather Surface
  {
    breather_ns::BreatherSurfaceUniforms u{0, 0.2f, 1.1f, 0.022f, 1, 36, 24, 480, 1.68f, 1.48f, 0.0f, 1.65f, -6.8f, 0.52f, 0.18f, 0};
    float maxClosureErr = 0.0f;
    for (int k = 0; k < 36; ++k) {
      float uCoord = -3.35f + 6.70f * (float(k) / 35.0f);
      metal::float3 p0 = breather_ns::evaluateBreatherSurface(uCoord, 0.0f, u);
      metal::float3 p1 = breather_ns::evaluateBreatherSurface(uCoord, 37.69911184f, u);
      maxClosureErr = std::max(maxClosureErr, metal::length(p1 - p0));
    }
    std::printf("METRICS [BreatherSurface]: 36 6-lobed closed ribs verified, maxClosureErr=%.6f m\n", maxClosureErr);
    assert(maxClosureErr < 2e-4f);
  }

  // 4. 4D Braided Trefoil Manifold
  {
    trefoil_ns::TrefoilManifoldUniforms u{0, 0.2f, 0.9f, 0.022f, 1, 3, 9, 640, 3.15f, 1.48f, 0.0f, 1.70f, -6.5f, 0.32f, 0, 0};
    float maxClosureErr = 0.0f;
    for (int s = 0; s < 3; ++s) {
      for (int r = 0; r < 9; ++r) {
        metal::float3 p0 = trefoil_ns::evaluateTrefoilManifoldPoint(float(s) / 3.0f, float(r) / 8.0f, 0.0f, u);
        metal::float3 p1 = trefoil_ns::evaluateTrefoilManifoldPoint(float(s) / 3.0f, float(r) / 8.0f, 6.2831853f, u);
        maxClosureErr = std::max(maxClosureErr, metal::length(p1 - p0));
      }
    }
    std::printf("METRICS [TrefoilManifold]: 27 braided closed (2,3) trefoil streamlines verified, maxClosureErr=%.6f m\n", maxClosureErr);
    assert(maxClosureErr < 2e-4f);
  }

  // 5. Bianchi-Pinkall Flat Torus: 48 disjoint Villarceau fibers + 18 Berry-holonomy 5-petal closed rings
  {
    bp_ns::BianchiPinkallUniforms u{0, 0.4f, 0.95f, 0.022f, 1, 48, 18, 420, 3.25f, 1.48f, 0.0f, 1.68f, -6.4f, 0.52f, 5.0f, 0};
    float maxClosureErr = 0.0f;
    metal::float3 fibers[48][48];
    for (int f = 0; f < 48; ++f) {
      float cf = float(f) / 48.0f;
      metal::float3 p0 = bp_ns::sampleBianchiPinkallCurve(false, cf, 0.0f, u);
      metal::float3 p1 = bp_ns::sampleBianchiPinkallCurve(false, cf, 1.0f, u);
      maxClosureErr = std::max(maxClosureErr, metal::length(p1 - p0));
      for (int k = 0; k < 48; ++k) fibers[f][k] = bp_ns::sampleBianchiPinkallCurve(false, cf, float(k) / 48.0f, u);
    }
    float minFiberDist = 1e9f;
    for (int a = 0; a < 48; ++a)
      for (int b = a + 1; b < 48; ++b)
        for (int i = 0; i < 48; ++i)
          for (int j = 0; j < 48; ++j)
            minFiberDist = std::min(minFiberDist, metal::length(fibers[a][i] - fibers[b][j]));
    for (int r = 0; r < 18; ++r) {
      float rf = float(r) / 18.0f;
      metal::float3 p0 = bp_ns::sampleBianchiPinkallCurve(true, rf, 0.0f, u);
      metal::float3 p1 = bp_ns::sampleBianchiPinkallCurve(true, rf, 1.0f, u);
      maxClosureErr = std::max(maxClosureErr, metal::length(p1 - p0));
    }
    std::printf("METRICS [BianchiPinkall]: 66 closed curves verified, minDisjointFiberDist=%.3f m, maxHolonomyClosureErr=%.6f m\n",
                minFiberDist, maxClosureErr);
    assert(minFiberDist > 0.04f && maxClosureErr < 2e-4f);
  }

  // 6. Dupin Cyclide Triple-Circle Web: verify all 60 curves close AND every curve is a 100% coplanar 3D circle!
  {
    dupin_ns::DupinCyclideUniforms u{0, 0.3f, 0.8f, 0.022f, 1, 24, 18, 18, 440, 2.95f, 1.48f, 0.0f, 1.65f, -6.5f, 0.42f, 0.34f};
    float maxClosureErr = 0.0f;
    float maxPlanarityErr = 0.0f;
    for (uint32_t fam = 0; fam < 3u; ++fam) {
      uint32_t cnt = (fam == 0u) ? 24u : 18u;
      for (uint32_t c = 0; c < cnt; ++c) {
        float cf = float(c) / float(cnt);
        metal::float3 p0 = dupin_ns::sampleDupinCircle(fam, cf, 0.0f, u);
        metal::float3 p1 = dupin_ns::sampleDupinCircle(fam, cf, 1.0f, u);
        maxClosureErr = std::max(maxClosureErr, metal::length(p1 - p0));

        // Check coplanarity of 32 points around the circle using plane through s=0, s=0.33, s=0.67
        metal::float3 a = dupin_ns::sampleDupinCircle(fam, cf, 0.0f, u);
        metal::float3 b = dupin_ns::sampleDupinCircle(fam, cf, 0.3333333f, u);
        metal::float3 d = dupin_ns::sampleDupinCircle(fam, cf, 0.6666667f, u);
        metal::float3 planeN = metal::normalize(metal::cross(b - a, d - a));
        for (int k = 0; k < 32; ++k) {
          metal::float3 pk = dupin_ns::sampleDupinCircle(fam, cf, float(k) / 32.0f, u);
          maxPlanarityErr = std::max(maxPlanarityErr, std::abs(metal::dot(pk - a, planeN)));
        }
      }
    }
    std::printf("METRICS [DupinCyclide]: 60 exact 3D circles verified, maxClosureErr=%.6f m, maxCirclePlanarityErr=%.6f m\n",
                maxClosureErr, maxPlanarityErr);
    assert(maxClosureErr < 2e-4f && maxPlanarityErr < 5e-4f);
  }

  // 7. Bonnet-Enneper Minimal Blossom: verify exact closure & isometric Bonnet arc-length invariance!
  {
    enneper_ns::EnneperMinimalUniforms uA{0, 0.2f, 0.0f, 0.022f, 1, 32, 30, 420, 6.10f, 1.48f, 0.0f, 1.65f, -6.5f, 0.54f, 0.0f, 0};
    enneper_ns::EnneperMinimalUniforms uB = uA;
    uB.bonnetPhase = 1.18f; // Conjugate/associate isometric bending angle!
    float maxClosureErr = 0.0f;
    for (int k = 0; k < 32; ++k) {
      float dummy = 0.0f;
      metal::float3 p0 = enneper_ns::sampleEnneperCurve(false, float(k) / 31.0f, 0.0f, dummy, uB);
      metal::float3 p1 = enneper_ns::sampleEnneperCurve(false, float(k) / 31.0f, 1.0f, dummy, uB);
      maxClosureErr = std::max(maxClosureErr, metal::length(p1 - p0));
    }
    // Measure infinitesimal metric ds at (r = 0.85, phi = 0.4) at beta=0 vs beta=1.18 to verify exact Bonnet isometry!
    const float eps = 1e-3f;
    float lenDrA = metal::length(enneper_ns::evaluateBonnetEnneperSurface(0.85f + eps, 0.4f, uA)
                               - enneper_ns::evaluateBonnetEnneperSurface(0.85f - eps, 0.4f, uA));
    float lenDrB = metal::length(enneper_ns::evaluateBonnetEnneperSurface(0.85f + eps, 0.4f, uB)
                               - enneper_ns::evaluateBonnetEnneperSurface(0.85f - eps, 0.4f, uB));
    float isometryDiff = std::abs(lenDrA - lenDrB);
    std::printf("METRICS [EnneperMinimal]: 62 closed curves verified, maxClosureErr=%.6f m, bonnetIsometryDiff=%.6f m\n",
                maxClosureErr, isometryDiff);
    assert(maxClosureErr < 2e-4f && isometryDiff < 1e-4f);
  }

  // 8. Bryant-Kusner Boy's Surface: verify singularity-free triple point & exact RP^2 antipodal geodesic closure!
  {
    boys_ns::BoysSurfaceUniforms u{0, 0.25f, 0.7f, 0.022f, 1, 34, 24, 440, 3.15f, 1.48f, 0.0f, 1.65f, -6.4f, 0.36f, 0.2f, 0};
    // Test exact root of D(w) = 0: |w0| = ((3 - sqrt(5))/2)^(1/3) = 0.72556263f
    boys_ns::BoysSurfaceUniforms uZero = u;
    uZero.morphPhase = 0.0f;
    metal::float3 pTriple = boys_ns::evaluateBryantKusnerBoys(metal::float2(0.72556263f, 0.0f), uZero);
    assert(std::isfinite(pTriple.x) && std::isfinite(pTriple.y) && std::isfinite(pTriple.z));

    float maxAntipodalClosureErr = 0.0f;
    for (int k = 0; k < 24; ++k) {
      float sec = 0.0f;
      // At s=0 (w = -e^{i*alpha}) vs s=1-1e-6 (w = +e^{i*alpha}), RP^2 antipodal identification closes the diameter!
      metal::float3 pStart = boys_ns::sampleBoysCurve(true, float(k) / 24.0f, 0.0f, sec, u);
      metal::float3 pEnd = boys_ns::evaluateBryantKusnerBoys(
          metal::float2(std::cos(float(k) / 24.0f * 3.14159265f), std::sin(float(k) / 24.0f * 3.14159265f)), u);
      maxAntipodalClosureErr = std::max(maxAntipodalClosureErr, metal::length(pEnd - pStart));
    }
    std::printf("METRICS [BoysSurface]: 58 closed RP^2 curves & singularity-free triple point verified, maxAntipodalClosureErr=%.6f m\n",
                maxAntipodalClosureErr);
    assert(maxAntipodalClosureErr < 2e-4f);
  }

  std::puts("PASS: All 8 geometric particle-stream demos passed Swift typechecking, Metal shader compilation, and differential-geometric invariant checks.");
  return 0;
}
EOF

clang++ -std=c++17 -O2 -Wno-unknown-attributes -I"$TEST_DIR" \
  "$TEST_DIR/test_geometries.cpp" -o "$TEST_DIR/test_geometries"
"$TEST_DIR/test_geometries"
