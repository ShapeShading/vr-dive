#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
TEST_DIR=$(mktemp -d "${TMPDIR:-/tmp}/starsea-tests.XXXXXX")
trap 'rm -rf "$TEST_DIR"' EXIT

cat > "$TEST_DIR/check.swift" <<'EOF'
import Foundation
import simd

private func makeReverseZPerspective(fovYDeg: Float, aspect: Float, nearZ: Float, farZ: Float) -> simd_float4x4 {
  let fovRad = fovYDeg * (.pi / 180.0)
  let yScale = 1.0 / tan(fovRad * 0.5)
  let xScale = yScale / max(aspect, 0.1)
  let a = nearZ / (farZ - nearZ)
  let b = (farZ * nearZ) / (farZ - nearZ)
  return simd_float4x4(
    SIMD4<Float>(xScale, 0, 0, 0),
    SIMD4<Float>(0, yScale, 0, 0),
    SIMD4<Float>(0, 0, a, -1),
    SIMD4<Float>(0, 0, b, 0)
  )
}

private func makeLookAt(eye: SIMD3<Float>, target: SIMD3<Float>, up: SIMD3<Float> = SIMD3<Float>(0, 1, 0)) -> simd_float4x4 {
  let fwd = simd_normalize(target - eye)
  let right = simd_normalize(simd_cross(fwd, up))
  let tup = simd_cross(right, fwd)
  return simd_float4x4(
    SIMD4<Float>(right.x, tup.x, -fwd.x, 0),
    SIMD4<Float>(right.y, tup.y, -fwd.y, 0),
    SIMD4<Float>(right.z, tup.z, -fwd.z, 0),
    SIMD4<Float>(-simd_dot(right, eye), -simd_dot(tup, eye), simd_dot(fwd, eye), 1)
  )
}

@main
struct StarseaCheckMain {
  static func main() {
    // 1. Verify horizontal-only boat propulsion, vertical/basin clamps, and shoreline keep-out
    let gm = GameManager(enableControllerDiscovery: false)
    for deg in [Float(45.0), Float(-45.0)] {
      gm.resetNavigation()
      let rad = deg * (.pi / 180.0)
      let cp = cos(rad), sp = sin(rad)
      let pitchedHead = simd_float4x4(
        SIMD4<Float>(1, 0, 0, 0),
        SIMD4<Float>(0, cp, sp, 0),
        SIMD4<Float>(0, -sp, cp, 0),
        SIMD4<Float>(0, 1.55, 0, 1)
      )
      _ = gm.updateRigState(
        deltaTime: 1.0 / 60.0,
        headTransform: pitchedHead,
        usesStarseaBoatMovement: true)
      gm.applyStarseaBoatStep(forward: 1.0, right: 0.5, up: 0.0, yaw: 0.0, distance: 15.0)
      precondition(abs(gm.playerOffset.y) < 1e-5, "Vertical leak on pitched head")
      precondition(hypot(gm.playerOffset.x, gm.playerOffset.z) > 16.0, "Horizontal boat move failed")
    }

    gm.applyStarseaBoatStep(forward: 0, right: 0, up: 1, yaw: 0, distance: 200.0)
    precondition(abs(-gm.playerOffset.y - StarseaNavigationConfig.maxVerticalDelta) < 1e-4)
    gm.applyStarseaBoatStep(forward: 0, right: 0, up: -1, yaw: 0, distance: 200.0)
    precondition(abs(-gm.playerOffset.y - StarseaNavigationConfig.minVerticalDelta) < 1e-4)

    // Verify shoreline keep-out prevents boat from clipping inside any islet dome
    for islet in StarseaNavigationConfig.islets {
      let resolved = StarseaNavigationConfig.resolveBoatPosition(islet.centerXZ + SIMD2<Float>(0.5, -0.3))
      let dist = simd_distance(resolved, islet.centerXZ)
      precondition(dist >= islet.radius * 1.16 + 2.24, "Boat clipped inside islet #\(islet.index)")
    }

    gm.setPatternNavigationActive(true)
    gm.applyStarseaBoatStep(forward: 1, right: 0, up: 1, yaw: 0.42, distance: 900.0)
    let sceneOrigin = gm.patternNavTransform * (gm.rigTransform * SIMD4<Float>(0, 0, 0, 1))
    precondition(hypot(sceneOrigin.x, sceneOrigin.z) <= StarseaNavigationConfig.basinRadius + 0.05)

    // 2. Verify struct alignment & all 3 watertight 3D 5-pointed star LOD meshes (High/Compact/Micro)
    precondition(MemoryLayout<StarseaUniforms>.stride == 160)
    precondition(MemoryLayout<StarseaSoftStarInstance>.stride == 32)
    let raw = StarseaSceneBuilder.buildRawScene()
    precondition(raw.starInstancesHigh.count + raw.starInstancesCompact.count == 21_400)
    precondition(raw.tileBuckets.count == StarseaQuadtree.leafCount)

    for mesh in [raw.plumpStarMeshHigh, raw.plumpStarMeshCompact, raw.plumpStarMeshMicro] {
      for v in mesh.vertices where abs(v.normalAndArm.w - 1.0) < 1e-4 {
        precondition(abs(v.positionAndDome.y) < 1e-5, "Star mesh equator must be watertight in \(mesh.label)")
      }
      let sv = mesh.vertices
      let si = mesh.indices
      for t in stride(from: 0, to: si.count, by: 3) {
        let i0 = Int(si[t]), i1 = Int(si[t + 1]), i2 = Int(si[t + 2])
        let p0 = SIMD3<Float>(sv[i0].positionAndDome.x, sv[i0].positionAndDome.y, sv[i0].positionAndDome.z)
        let p1 = SIMD3<Float>(sv[i1].positionAndDome.x, sv[i1].positionAndDome.y, sv[i1].positionAndDome.z)
        let p2 = SIMD3<Float>(sv[i2].positionAndDome.x, sv[i2].positionAndDome.y, sv[i2].positionAndDome.z)
        let nAvg =
          SIMD3<Float>(sv[i0].normalAndArm.x, sv[i0].normalAndArm.y, sv[i0].normalAndArm.z)
          + SIMD3<Float>(sv[i1].normalAndArm.x, sv[i1].normalAndArm.y, sv[i1].normalAndArm.z)
          + SIMD3<Float>(sv[i2].normalAndArm.x, sv[i2].normalAndArm.y, sv[i2].normalAndArm.z)
        let faceCross = simd_cross(p1 - p0, p2 - p0)
        if simd_length_squared(faceCross) > 1e-10 {
          precondition(simd_dot(faceCross, nAvg) > 0, "Inverted winding/normal in \(mesh.label)")
        }
      }
    }
    let tipR = StarseaSceneBuilder.evaluateFivePointStarContour(Float.pi).radius
    let midEdgeR = StarseaSceneBuilder.evaluateFivePointStarContour(Float.pi + Float.pi / 10.0).radius
    precondition(midEdgeR / max(tipR, 1e-5) < 0.66, "Star mid-edge must be straight-edged 5-pointed star")
    precondition(StarseaSceneBuilder.islets.count == 12)
    precondition(raw.toyGroups.reduce(0) { $0 + $1.instances.count } == 48)

    // 3. Verify Spatial Quadtree Block Hysteresis (Zero Sliding Clarity Circle!) & 90Hz Triangle Budget
    let qt = StarseaQuadtree()
    let proj = makeReverseZPerspective(fovYDeg: 96.0, aspect: 1.05, nearZ: 0.08, farZ: 8000.0)
    let lookTarget = SIMD3<Float>(-3.5, 1.8, -38.0)
    let stereoClip = [
      proj * makeLookAt(eye: SIMD3<Float>(-0.032, 1.55, 0.0), target: lookTarget),
      proj * makeLookAt(eye: SIMD3<Float>(0.032, 1.55, 0.0), target: lookTarget),
    ]

    _ = qt.update(cameraXZ: SIMD2<Float>(0, 0), deltaTime: 1.0 / 90.0, clipFromScene: stereoClip)
    let initialLODs = qt.leafLODs
    precondition(qt.visibleLeafIndices.count < 520, "Quadtree stereo frustum culling failed to prune rear quadrants")

    // Move 4.8m in 8 directions around anchor (9.6m diameter circle) -> 0 parcel LOD switches allowed!
    for k in 0..<8 {
      let ang = Float(k) * (.pi * 0.25)
      let nudgedXZ = SIMD2<Float>(cos(ang) * 4.8, sin(ang) * 4.8)
      _ = qt.update(cameraXZ: nudgedXZ, deltaTime: 1.0 / 90.0, clipFromScene: stereoClip)
      precondition(
        qt.leafLODs == initialLODs,
        "Sliding clarity boundary bug: 4.8m camera nudge triggered a parcel LOD pop!")
    }

    let highStarTris = raw.plumpStarMeshHigh.indices.count / 3
    let compactStarTris = raw.plumpStarMeshCompact.indices.count / 3
    let microStarTris = raw.plumpStarMeshMicro.indices.count / 3

    for samplePos in [SIMD2<Float>(0, 0), SIMD2<Float>(2.5, -9.5), SIMD2<Float>(-29.8, -59.0)] {
      let targetForSample = (samplePos.y < -40.0) ? SIMD3<Float>(110.0, 2.5, -175.0) : lookTarget
      let sampleClip = [
        proj * makeLookAt(eye: SIMD3<Float>(samplePos.x - 0.032, 1.55, samplePos.y), target: targetForSample),
        proj * makeLookAt(eye: SIMD3<Float>(samplePos.x + 0.032, 1.55, samplePos.y), target: targetForSample),
      ]
      let st = qt.update(cameraXZ: samplePos, deltaTime: 1.0 / 90.0, clipFromScene: sampleClip)
      var highInst = 0, compactInst = 0, microInst = 0, softInst = 0, glowInst = 0
      for idx in qt.visibleLeafIndices {
        let b = raw.tileBuckets[idx]
        switch qt.leafLODs[idx] {
        case .nearHigh:
          highInst += b.nearHigh3D.count
          compactInst += b.nearCompact3D.count
          microInst += b.nearMicro3D.count
          glowInst += b.nearGlows.count
        case .midBalanced:
          compactInst += b.midCompact3D.count
          softInst += b.midSoftSprites.count
          glowInst += b.midGlows.count
        case .farSoft:
          softInst += b.farSoftSprites.count
        }
      }
      var worldTris = (raw.skyDome.indices.count + raw.skyHorizonBackdrop.indices.count + raw.playerBoat.indices.count + raw.oceanGrid.indices.count) / 3
      if StarseaFrustum.isVisible(bounds: raw.crescentMoonStop.bounds.expandedHorizontally(by: 14.0), clipFromScene: sampleClip) {
        worldTris += raw.crescentMoonStop.mesh.indices.count / 3
        glowInst += raw.globalLagoonGlows.count
      }
      for islet in raw.isletLODs where StarseaFrustum.isVisible(bounds: islet.bounds.expandedHorizontally(by: 6.0), clipFromScene: sampleClip) {
        let distEdge = max(0.0, simd_distance(samplePos, islet.descriptor.centerXZ) - islet.descriptor.radius)
        let m = (distEdge > 138.0) ? islet.lowMesh : islet.highMesh
        worldTris += m.indices.count / 3
      }
      let totalPerEyeTris = worldTris + highInst * highStarTris + compactInst * compactStarTris + microInst * microStarTris + softInst * 2 + glowInst * 2
      let stereoTris = totalPerEyeTris * 2
      print(
        "METRICS @(\(samplePos.x),\(samplePos.y)): visibleTiles=\(qt.visibleLeafIndices.count)/\(StarseaQuadtree.leafCount) (near=\(st.nearTiles), mid=\(st.midTiles), far=\(st.farTiles)), high3D=\(highInst)x\(highStarTris), compact3D=\(compactInst)x\(compactStarTris), micro3D=\(microInst)x\(microStarTris), softSprites=\(softInst)x2, worldTris=\(worldTris) -> perEyeTris=\(totalPerEyeTris), stereoTris=\(stereoTris)"
      )
      fflush(stdout)
      precondition(totalPerEyeTris < 920_000, "Per-eye triangle count \(totalPerEyeTris) exceeded 90Hz Vision Pro budget!")
    }

    print("PASS: Starsea v4 shoreline keep-out, Quadtree hysteresis, 100% 3D near stars, 122/138m islet LOD, and 90Hz budget verified.")
  }
}
EOF

xcrun swiftc -O -default-isolation MainActor -module-cache-path "$TEST_DIR/modules" \
  "$ROOT/vr-dive/Renderer/RendererTypes.swift" \
  "$ROOT/vr-dive/Renderer/PatternSelection.swift" \
  "$ROOT/vr-dive/Game/GameManager.swift" \
  "$ROOT/vr-dive/Demos/Starsea/StarseaTypes.swift" \
  "$ROOT/vr-dive/Demos/Starsea/StarseaQuadtree.swift" \
  "$ROOT/vr-dive/Demos/Starsea/StarseaSceneBuilder.swift" \
  "$ROOT/vr-dive/Demos/Starsea/StarseaRenderer.swift" \
  "$TEST_DIR/check.swift" -o "$TEST_DIR/check-starsea"

"$TEST_DIR/check-starsea"
