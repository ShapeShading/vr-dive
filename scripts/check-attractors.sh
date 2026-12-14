#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
TEST_DIR=$(mktemp -d "${TMPDIR:-/tmp}/attractor-tests.XXXXXX")
trap 'rm -rf "$TEST_DIR"' EXIT

cat > "$TEST_DIR/check_attractors.swift" <<'EOF'
import Foundation
import simd

@main
struct AttractorCheckMain {
  static func main() {
    // 1. Verify ABI layout parity between Swift and Metal structs
    precondition(MemoryLayout<AttractorRingNode>.size == 48)
    precondition(MemoryLayout<AttractorRingNode>.stride == 48)
    precondition(MemoryLayout<AttractorStreamUniforms>.size == 64)
    precondition(MemoryLayout<AttractorStreamUniforms>.stride == 64)
    precondition(MemoryLayout<LorenzParticleState>.stride == 32)
    precondition(MemoryLayout<FourWingParticleState>.stride == 32)
    precondition(MemoryLayout<AizawaParticleState>.stride == 32)

    // 2. Verify 24-vertex streamlined crystal geometry: 8 distinct outward CCW facet normals
    let crystal = MeshGeometryFactory.makeStreamlinedCrystalGeometry()
    precondition(crystal.vertices.count == 24, "Expected 24 unshared vertices")
    precondition(crystal.indices.count == 24, "Expected 24 indices (8 triangles)")

    var distinctNormals: [SIMD3<Float>] = []
    for tri in 0..<8 {
      let i0 = Int(crystal.indices[tri * 3])
      let i1 = Int(crystal.indices[tri * 3 + 1])
      let i2 = Int(crystal.indices[tri * 3 + 2])
      let v0 = crystal.vertices[i0]
      let v1 = crystal.vertices[i1]
      let v2 = crystal.vertices[i2]

      precondition(simd_distance(v0.normal, v1.normal) < 1e-6)
      precondition(simd_distance(v0.normal, v2.normal) < 1e-6)
      precondition(abs(simd_length(v0.normal) - 1.0) < 1e-5)

      let geoCross = simd_cross(v1.position - v0.position, v2.position - v0.position)
      precondition(simd_dot(geoCross, v0.normal) > 1e-4, "Face \(tri) is not CCW outward")
      let centroid = (v0.position + v1.position + v2.position) / 3.0
      precondition(simd_dot(centroid, v0.normal) > 1e-3, "Face \(tri) normal points inward")

      let isDuplicate = distinctNormals.contains { simd_distance($0, v0.normal) < 1e-3 }
      precondition(!isDuplicate, "Face \(tri) normal duplicated another facet")
      distinctNormals.append(v0.normal)
    }
    precondition(distinctNormals.count == 8)

    // 3. Verify compact t=0 origin nucleus, progressive emission, non-overlapping spacing, and 150s ODE invariance
    let systems: [(AttractorSystemConfig, Int, Float)] = [
      (.lorenz(), 24_000, 0.28),
      (.fourWing(), 36_000, 0.32),
      (.aizawa(), 36_000, 0.16),
    ]

    for (cfg, particleCount, maxAllowedGapMeters) in systems {
      func require(_ cond: Bool, _ msg: String) {
        if !cond {
          fputs("FAIL [\(cfg.name)]: \(msg)\n", stderr)
          exit(1)
        }
      }

      let nodeCount = cfg.streamCount * cfg.ringCapacity
      let storage = UnsafeMutablePointer<AttractorRingNode>.allocate(capacity: nodeCount)
      defer { storage.deallocate() }

      let engine = AttractorTrajectoryEngine(
        config: cfg,
        totalParticles: particleCount,
        initialStorage: storage
      )

      // Check A: At t = 0, particles must be gathered inside a single compact focal cluster (< 0.30 m),
      // hiding the full strange attractor shape until trajectories progressively emerge!
      var t0Min = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
      var t0Max = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
      var t0Emerged = 0
      var t0Visible = 0
      for s in 0..<cfg.streamCount {
        for j in 0..<engine.particlesPerStream {
          let ev = engine.evaluateParticleHermite(
            streamIndex: s, localParticleIndex: j, storage: storage, time: 0.0)
          if ev.isEmerged { t0Emerged += 1 }
          if ev.isVisible {
            t0Visible += 1
            t0Min = simd_min(t0Min, ev.position)
            t0Max = simd_max(t0Max, ev.position)
          }
        }
      }
      let t0Span = t0Max - t0Min
      let t0MaxDim = max(t0Span.x, max(t0Span.y, t0Span.z))
      require(t0Emerged == cfg.streamCount, "At t=0 expected \(cfg.streamCount) emerged heads, got \(t0Emerged)")
      require(t0Visible <= cfg.streamCount * 18, "Too many overlapping origin reservoir particles: \(t0Visible)")
      require(t0MaxDim < 0.32, "At t=0 initial cluster is too wide (\(t0MaxDim)m) — should be a compact focal point!")

      // Check B: Progressive one-by-one emergence at t = 3.0s
      var simWallTime: Float = 0.0
      engine.update(currentTime: simWallTime, speedMultiplier: 1.0, storage: storage)
      for _ in 0..<270 {
        simWallTime += (1.0 / 90.0)
        engine.update(currentTime: simWallTime, speedMultiplier: 1.0, storage: storage)
      }
      var t3Emerged = 0
      for s in 0..<cfg.streamCount {
        for j in 0..<engine.particlesPerStream {
          let ev = engine.evaluateParticleHermite(
            streamIndex: s, localParticleIndex: j, storage: storage, time: simWallTime)
          if ev.isEmerged { t3Emerged += 1 }
        }
      }
      require(
        t3Emerged > cfg.streamCount * 50 && t3Emerged < particleCount,
        "Expected partial progressive emergence at t=3s, got \(t3Emerged)/\(particleCount)"
      )

      // Advance to t = 65s so all 24,000 particles have emerged onto the strange attractor
      for frame in 0..<5600 {
        let jitteredDt: Float = (1.0 / 90.0) * (0.90 + 0.20 * Float((frame * 37) % 11) / 10.0)
        simWallTime += jitteredDt
        let speed: Float = (frame >= 3600 && frame < 4000) ? 5.0 : 1.0
        engine.update(currentTime: simWallTime, speedMultiplier: speed, storage: storage)
      }

      // Snapshot leading particle (localIndex = 0) of every stream
      var headSnapshots = Array(repeating: SIMD3<Float>.zero, count: cfg.streamCount)
      var headTangents = Array(repeating: SIMD3<Float>.zero, count: cfg.streamCount)
      for s in 0..<cfg.streamCount {
        let eval0 = engine.evaluateParticleHermite(
          streamIndex: s, localParticleIndex: 0, storage: storage)
        headSnapshots[s] = eval0.position
        headTangents[s] = simd_normalize(eval0.velocityScaled)
      }

      // Advance by exact lag of trailing particle k = 900 (`450` nodes = 30% down the ribbon)
      let checkpointTime = simWallTime
      let testFollowerIndex = 900
      let lagNodes = Double(testFollowerIndex) * Double(engine.particleNodeStep)
      let exactWallDelay = lagNodes * cfg.nodeStepH / cfg.simTimeRate
      let targetWallTime = checkpointTime + Float(exactWallDelay)
      let subFrames = max(Int(ceil(exactWallDelay * 90.0)), 400)
      for step in 1...subFrames {
        let nextTime =
          (step == subFrames)
          ? targetWallTime
          : (checkpointTime + Float(exactWallDelay * Double(step) / Double(subFrames)))
        simWallTime = nextTime
        engine.update(currentTime: simWallTime, speedMultiplier: 1.0, storage: storage)
      }

      var maxFollowerError: Float = 0.0
      var minFollowerTangentDot: Float = 1.0
      for s in 0..<cfg.streamCount {
        let follower = engine.evaluateParticleHermite(
          streamIndex: s,
          localParticleIndex: testFollowerIndex,
          storage: storage
        )
        let posErr = simd_distance(follower.position, headSnapshots[s])
        let tanDot = simd_dot(simd_normalize(follower.velocityScaled), headTangents[s])
        maxFollowerError = max(maxFollowerError, posErr)
        minFollowerTangentDot = min(minFollowerTangentDot, tanDot)
      }

      // Continue advancing past 150 seconds total runtime
      for _ in 0..<7200 {
        simWallTime += (1.0 / 90.0)
        engine.update(currentTime: simWallTime, speedMultiplier: 1.0, storage: storage)
      }

      var minPos = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
      var maxPos = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
      var maxGap: Float = 0.0
      var sumGap: Double = 0.0
      var gapCount = 0
      var maxStandardLengthToGapRatio: Float = 0.0
      var minNormalDot: Float = 1.0
      var maxOrthogonalityErr: Float = 0.0
      var minODECosine: Double = 1.0
      var allEmergedCount = 0

      for s in 0..<cfg.streamCount {
        var prevEval = engine.evaluateParticleHermite(
          streamIndex: s, localParticleIndex: 0, storage: storage)
        for j in 0..<engine.particlesPerStream {
          let cur =
            (j == 0)
            ? prevEval
            : engine.evaluateParticleHermite(
              streamIndex: s, localParticleIndex: j, storage: storage)

          if cur.isEmerged { allEmergedCount += 1 }
          require(
            cur.position.x.isFinite && cur.position.y.isFinite && cur.position.z.isFinite,
            "produced non-finite particle position"
          )
          minPos = simd_min(minPos, cur.position)
          maxPos = simd_max(maxPos, cur.position)

          let tUnit = simd_normalize(cur.velocityScaled)
          maxOrthogonalityErr = max(maxOrthogonalityErr, abs(simd_dot(tUnit, cur.normal)))

          if j % 32 == 0 {
            let scenePosD = SIMD3<Double>(
              Double(cur.position.x), Double(cur.position.y), Double(cur.position.z))
            let reoriented = (scenePosD - cfg.sceneOffset) / cfg.worldScale
            let rawAttractorState = SIMD3<Double>(reoriented.x, reoriented.z, reoriented.y)
            let trueF = cfg.derivative(rawAttractorState)
            let trueSceneDir = simd_normalize(SIMD3<Double>(trueF.x, trueF.z, trueF.y))
            let hermiteDir = SIMD3<Double>(Double(tUnit.x), Double(tUnit.y), Double(tUnit.z))
            minODECosine = min(minODECosine, simd_dot(trueSceneDir, hermiteDir))
          }

          if j > 0 {
            let gap = simd_distance(cur.position, prevEval.position)
            maxGap = max(maxGap, gap)
            sumGap += Double(gap)
            gapCount += 1
            if gap > 1e-5 {
              let avgLen = 0.5 * (cur.forwardScale + prevEval.forwardScale)
              maxStandardLengthToGapRatio = max(maxStandardLengthToGapRatio, avgLen / gap)
            }
            minNormalDot = min(minNormalDot, simd_dot(cur.normal, prevEval.normal))
          }
          prevEval = cur
        }
      }

      let avgGapMM = (sumGap / Double(max(gapCount, 1))) * 1000.0
      let maxGapMM = Double(maxGap) * 1000.0
      let span = maxPos - minPos

      print(
        String(
          format:
            "METRICS [%@ @ t=%.1fs]: t0Diam=%.1f cm -> fullSpan=(%.2f x %.2f x %.2f m), emerged=%d/%d, avgGap=%.2f mm, maxGap=%.2f mm, maxLenToGap=%.2f, followerErr=%.4f mm, minODECos=%.6f",
          cfg.name, simWallTime,
          t0MaxDim * 100.0,
          span.x, span.y, span.z,
          allEmergedCount, particleCount,
          avgGapMM, maxGapMM,
          maxStandardLengthToGapRatio,
          maxFollowerError * 1000.0,
          minODECosine
        )
      )
      fflush(stdout)

      require(allEmergedCount == particleCount, "expected all particles emerged by t=150s")
      require(maxFollowerError < 2.5e-4, "trailing particle drifted: \(maxFollowerError) m")
      require(minFollowerTangentDot > 0.999, "trailing tangent diverged: \(minFollowerTangentDot)")
      require(maxGap <= maxAllowedGapMeters, "neighbor gap \(maxGap)m exceeded \(maxAllowedGapMeters)m")
      require(
        maxStandardLengthToGapRatio <= 0.88,
        "standard crystals overlapped excessively: length/gap = \(maxStandardLengthToGapRatio)"
      )
      require(minODECosine > 0.998, "trajectory departed from true ODE: cos=\(minODECosine)")
      require(maxOrthogonalityErr < 1e-4, "Bishop frame lost orthogonality")
      require(minNormalDot > 0.95, "Bishop frame twisted abruptly: \(minNormalDot)")
      require(span.x > 4.0 && span.y > 4.0 && span.z > 4.0, "collapsed spatially: \(span)")

      // Verify resetToInitialState() collapses cleanly back to the compact single-point origin
      engine.reset(into: storage)
      require(engine.headNodeIndex == 0 && engine.headFraction == 0.0, "reset failed")
      let postResetTail = engine.evaluateParticleHermite(
        streamIndex: 0, localParticleIndex: 500, storage: storage)
      require(!postResetTail.isEmerged && !postResetTail.isVisible, "post-reset tail should return to reservoir")
    }

    print("PASS: All 3 attractors verified for compact single-point t=0 origin, progressive real-time emergence, zero large-area overlap, and 150s ODE invariance.")
    fflush(stdout)
  }
}
EOF

xcrun swiftc -O -default-isolation MainActor -module-cache-path "$TEST_DIR/modules" \
  "$ROOT/vr-dive/Renderer/RendererTypes.swift" \
  "$ROOT/vr-dive/Renderer/PatternSelection.swift" \
  "$ROOT/vr-dive/Renderer/MeshGeometryFactory.swift" \
  "$ROOT/vr-dive/Demos/Starsea/StarseaTypes.swift" \
  "$ROOT/vr-dive/Demos/Lorenz/AttractorTrajectoryEngine.swift" \
  "$ROOT/vr-dive/Demos/Lorenz/LorenzTypes.swift" \
  "$ROOT/vr-dive/Demos/Lorenz/LorenzRenderer.swift" \
  "$ROOT/vr-dive/Demos/FourWing/FourWingTypes.swift" \
  "$ROOT/vr-dive/Demos/FourWing/FourWingRenderer.swift" \
  "$ROOT/vr-dive/Demos/Aizawa/AizawaTypes.swift" \
  "$ROOT/vr-dive/Demos/Aizawa/AizawaRenderer.swift" \
  "$TEST_DIR/check_attractors.swift" -o "$TEST_DIR/check-attractors"

"$TEST_DIR/check-attractors"
