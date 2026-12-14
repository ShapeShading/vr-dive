import Foundation
import simd

/// One node of a stream's `Float64`-integrated master trajectory ring buffer (48 bytes, 16-byte aligned).
/// Matches `AttractorRingNode` in Metal shaders byte-for-byte.
struct AttractorRingNode {
  /// xyz: scene-space position `reorient(state) * worldScale + sceneOffset`
  /// w: normalized ODE speed in `[0, 1]`
  var positionAndSpeed: SIMD4<Float>
  /// xyz: scene-space Cubic Hermite derivative `reorient(f(state)) * (nodeStepH * worldScale)`
  /// w: cumulative world-space arc length (meters)
  var tangentScaledAndArc: SIMD4<Float>
  /// xyz: scene-space Bishop parallel-transported unit normal perpendicular to the 3D tangent
  /// w: normalized stream index in `[0, 1)`
  var normalAndStream: SIMD4<Float>
}

/// Per-frame stream uniforms (64 bytes = 4 x 16-byte rows, zero implicit alignment padding).
/// Matches `AttractorStreamUniforms` in Metal shaders byte-for-byte.
struct AttractorStreamUniforms {
  var time: Float
  var headFraction: Float
  var particleNodeStep: Float
  var baseScale: Float

  var headNodeIndex: Int32
  var ringMask: UInt32
  var streamCount: UInt32
  var particlesPerStream: UInt32

  var totalParticles: UInt32
  var layerCount: UInt32
  var accentScaleMultiplier: Float
  var velocityStretch: Float

  var tailFadeParticles: Float
  var headFadeParticles: Float
  var reserved0: Float = 0
  var reserved1: Float = 0
}

/// Mathematical definition & visual/numerical tuning for a 3D autonomous chaotic ODE `dx/dt = f(x)`.
struct AttractorSystemConfig {
  let name: String
  let streamCount: Int
  let ringCapacity: Int
  let substepsPerNode: Int
  /// Fixed ODE time interval `H` between consecutive ring buffer nodes.
  let nodeStepH: Double
  /// Spacing between consecutive particles along a stream in units of ring nodes (`0.5` = 2 particles/node).
  let preferredParticleNodeStep: Float
  /// Base ODE time units advanced per real second at `speedMultiplier = 1.0`.
  let simTimeRate: Double
  /// Number of `nodeStepH` intervals integrated before `t = 0` (`0` = emerge live from compact origin seed).
  let burnInNodes: Int
  /// Attractor-to-world spatial scale factor.
  let worldScale: Double
  /// Scene-space translation offset after `(x, y, z) -> (x, z, y)` coordinate reorientation.
  let sceneOffset: SIMD3<Double>
  /// Reference `[minSpeed, maxSpeed]` of `||f(x)||` in raw attractor coordinates for `[0, 1]` normalization.
  let speedReferenceRange: SIMD2<Double>
  /// Escape & collapse thresholds in raw attractor coordinates.
  let maxValidRadius: Double
  let minActiveSpeed: Double
  /// Visual crystal particle sizing.
  let baseCrystalScale: Float
  let accentScaleMultiplier: Float
  let velocityStretch: Float
  /// Exact ODE vector field `f(x)` evaluated in `Float64`.
  let derivative: (SIMD3<Double>) -> SIMD3<Double>
  /// Deterministic compact focal-cluster seed generator for stream `(streamIndex, generationVariant)`.
  let makeSeed: (Int, Int) -> SIMD3<Double>
}

/// High-precision `Float64` RK4 master trajectory integrator with $C^1$ Cubic Hermite dense output,
/// Bishop parallel-transported 3D normal frames, and progressive real-time particle emergence from
/// a compact starting nucleus (`tau < 0` waiting reservoir -> `tau >= 0` live trajectory sketching).
final class AttractorTrajectoryEngine {
  let config: AttractorSystemConfig
  let totalParticles: Int
  let particlesPerStream: Int
  let ringMask: Int
  let particleNodeStep: Float
  let totalRingNodeCount: Int

  private var streamStates: [SIMD3<Double>]
  private var streamArcLengths: [Double]
  private var streamBishopNormals: [SIMD3<Double>]

  private var continuousHeadNodes: Double = 0.0
  private(set) var headNodeIndex: Int32 = 0
  private(set) var headFraction: Float = 0.0
  private var latestGeneratedNode: Int64 = 0
  private var lastSimulationTimestamp: Float?
  private var resetGeneration: Int = 0

  init(
    config: AttractorSystemConfig,
    totalParticles: Int,
    initialStorage: UnsafeMutablePointer<AttractorRingNode>
  ) {
    precondition(
      config.ringCapacity > 64 && (config.ringCapacity & (config.ringCapacity - 1)) == 0,
      "ringCapacity must be a power of two"
    )
    self.config = config
    self.totalParticles = max(1, totalParticles)
    self.particlesPerStream =
      (self.totalParticles + config.streamCount - 1) / max(config.streamCount, 1)
    self.ringMask = config.ringCapacity - 1
    self.totalRingNodeCount = config.streamCount * config.ringCapacity

    // Leave at least 1,024 slack nodes in the ring buffer so CPU writes ahead of `headNodeIndex + 1`
    // never collide with up to 3 in-flight GPU frames reading `[headNodeIndex - maxLag, headNodeIndex + 1]`.
    let usableHistoryNodes = Float(max(config.ringCapacity - 1024, 64))
    let maxStepForCapacity = usableHistoryNodes / Float(max(self.particlesPerStream, 1))
    self.particleNodeStep = min(config.preferredParticleNodeStep, maxStepForCapacity)

    self.streamStates = Array(repeating: .zero, count: config.streamCount)
    self.streamArcLengths = Array(repeating: 0.0, count: config.streamCount)
    self.streamBishopNormals = Array(
      repeating: SIMD3<Double>(0, 1, 0), count: config.streamCount)

    reset(into: initialStorage)
  }

  /// Resets all streams back to their compact focal origin cluster (`headNodeIndex = 0`, `headFraction = 0`)
  /// so particles gather at the origin point and emerge one-by-one in real time to sketch the strange attractor.
  func reset(into storage: UnsafeMutablePointer<AttractorRingNode>) {
    let generation = resetGeneration
    resetGeneration &+= 1

    continuousHeadNodes = 0.0
    headNodeIndex = 0
    headFraction = 0.0
    lastSimulationTimestamp = nil

    // Only nodes `0` and `1` are needed at `t = 0`: any particle with `localIndex > 0` initially has
    // `n0 < 0` (waiting in the compact origin nucleus at `node[0]`) and emerges onto `[0, +inf)` as
    // `continuousHeadNodes` advances.
    let endLogicalNode: Int64 = 1

    for stream in 0..<config.streamCount {
      var state = prepareInitialSeed(streamIndex: stream, generation: generation)
      var arcLength: Double = 0.0
      let initialSceneVel = reorientToScene(config.derivative(state)) * config.worldScale
      var bishopNormal = makeInitialPerpendicularUnit(to: initialSceneVel)
      let streamNorm = Float(stream) / Float(max(config.streamCount, 1))

      for logicalNode in Int64(0)...endLogicalNode {
        let deriv = config.derivative(state)
        let sceneVel = reorientToScene(deriv) * config.worldScale
        bishopNormal = transportBishopNormal(bishopNormal, alongSceneVelocity: sceneVel)

        let slot = Int(Int32(truncatingIfNeeded: logicalNode) & Int32(ringMask))
        storage[stream * config.ringCapacity + slot] = buildRingNode(
          state: state,
          derivative: deriv,
          arcLength: arcLength,
          bishopNormal: bishopNormal,
          streamNorm: streamNorm
        )

        if logicalNode < endLogicalNode {
          let prevScenePos = reorientToScene(state) * config.worldScale
          state = stepNodeRK4(from: state, streamIndex: stream, generation: generation)
          let nextScenePos = reorientToScene(state) * config.worldScale
          arcLength += simd_length(nextScenePos - prevScenePos)
        }
      }

      streamStates[stream] = state
      streamArcLengths[stream] = arcLength
      streamBishopNormals[stream] = bishopNormal
    }

    latestGeneratedNode = endLogicalNode
  }

  /// Advances the continuous trajectory head according to elapsed frame time & `speedMultiplier`,
  /// appending only newly crossed `Float64` RK4 nodes (`~1–4` nodes/frame at 90 Hz) without any GPU stall.
  func update(
    currentTime: Float,
    speedMultiplier: Float,
    storage: UnsafeMutablePointer<AttractorRingNode>
  ) {
    guard let previousTime = lastSimulationTimestamp else {
      lastSimulationTimestamp = currentTime
      return
    }
    lastSimulationTimestamp = currentTime

    let rawElapsed = Double(currentTime - previousTime)
    guard rawElapsed > 0 else { return }
    let clampedElapsed = min(rawElapsed, 1.0 / 20.0)
    let effectiveSpeed = max(Double(speedMultiplier), 0.0)
    let deltaSimTime = clampedElapsed * config.simTimeRate * effectiveSpeed
    guard deltaSimTime > 0 else { return }

    let maxNodesPerUpdate = Double(max(config.ringCapacity / 16, 32))
    let deltaNodes = min(deltaSimTime / config.nodeStepH, maxNodesPerUpdate)
    continuousHeadNodes += deltaNodes

    let newHeadIndex64 = Int64(floor(continuousHeadNodes))
    let frac = Float(continuousHeadNodes - Double(newHeadIndex64))
    headFraction = min(max(frac, 0.0), 0.999_999)

    let targetLatestNode = newHeadIndex64 + 1
    if latestGeneratedNode < targetLatestNode {
      while latestGeneratedNode < targetLatestNode {
        latestGeneratedNode += 1
        let slot = Int(Int32(truncatingIfNeeded: latestGeneratedNode) & Int32(ringMask))

        for stream in 0..<config.streamCount {
          let prevState = streamStates[stream]
          let prevScenePos = reorientToScene(prevState) * config.worldScale
          let nextState = stepNodeRK4(
            from: prevState,
            streamIndex: stream,
            generation: resetGeneration
          )
          let nextScenePos = reorientToScene(nextState) * config.worldScale
          let arcLength = streamArcLengths[stream] + simd_length(nextScenePos - prevScenePos)

          let deriv = config.derivative(nextState)
          let sceneVel = reorientToScene(deriv) * config.worldScale
          let bishopNormal = transportBishopNormal(
            streamBishopNormals[stream],
            alongSceneVelocity: sceneVel
          )
          let streamNorm = Float(stream) / Float(max(config.streamCount, 1))

          storage[stream * config.ringCapacity + slot] = buildRingNode(
            state: nextState,
            derivative: deriv,
            arcLength: arcLength,
            bishopNormal: bishopNormal,
            streamNorm: streamNorm
          )

          streamStates[stream] = nextState
          streamArcLengths[stream] = arcLength
          streamBishopNormals[stream] = bishopNormal
        }
      }
    }

    headNodeIndex = Int32(truncatingIfNeeded: newHeadIndex64)
  }

  func makeStreamUniforms(time: Float, layerCount: Int) -> AttractorStreamUniforms {
    let tailFade = min(Float(particlesPerStream) * 0.10, 320.0)
    let headFade = min(Float(particlesPerStream) * 0.008, 24.0)
    return AttractorStreamUniforms(
      time: time,
      headFraction: headFraction,
      particleNodeStep: particleNodeStep,
      baseScale: config.baseCrystalScale,
      headNodeIndex: headNodeIndex,
      ringMask: UInt32(ringMask),
      streamCount: UInt32(config.streamCount),
      particlesPerStream: UInt32(particlesPerStream),
      totalParticles: UInt32(totalParticles),
      layerCount: UInt32(max(layerCount, 1)),
      accentScaleMultiplier: config.accentScaleMultiplier,
      velocityStretch: config.velocityStretch,
      tailFadeParticles: max(tailFade, 1.0),
      headFadeParticles: max(headFade, 1.0)
    )
  }

  /// Evaluates particle `(streamIndex, localParticleIndex)` on the CPU using the exact same
  /// pre-emergence origin reservoir (`n0 < 0`) + $C^1$ Cubic Hermite trajectory (`n0 >= 0`) +
  /// anti-overlap sizing logic as the Metal vertex shader.
  func evaluateParticleHermite(
    streamIndex: Int,
    localParticleIndex: Int,
    storage: UnsafePointer<AttractorRingNode>,
    time: Float = 0.0
  ) -> (
    isEmerged: Bool,
    isVisible: Bool,
    position: SIMD3<Float>,
    velocityScaled: SIMD3<Float>,
    normal: SIMD3<Float>,
    speedNorm: Float,
    localSpacing: Float,
    forwardScale: Float
  ) {
    let lag = Float(localParticleIndex) * particleNodeStep
    let rel = headFraction - lag
    let qFloor = floor(rel)
    let q = Int32(qFloor)
    let xi = min(max(rel - qFloor, 0.0), 1.0)
    let n0 = headNodeIndex &+ q

    let base = streamIndex * config.ringCapacity
    if n0 < 0 {
      let waitNodes = Float(-n0) - xi
      let maxReservoirWait: Float = 16.0 * particleNodeStep
      let originNode = storage[base + 0]
      let originPos = SIMD3<Float>(
        originNode.positionAndSpeed.x,
        originNode.positionAndSpeed.y,
        originNode.positionAndSpeed.z
      )
      let originVel = SIMD3<Float>(
        originNode.tangentScaledAndArc.x,
        originNode.tangentScaledAndArc.y,
        originNode.tangentScaledAndArc.z
      )
      let originNormal = SIMD3<Float>(
        originNode.normalAndStream.x,
        originNode.normalAndStream.y,
        originNode.normalAndStream.z
      )
      if waitNodes > maxReservoirWait {
        return (false, false, originPos, originVel, originNormal, 0.0, 0.0, 0.0)
      }
      let uWait = min(max(waitNodes / max(maxReservoirWait, 1e-4), 0.0), 1.0)
      let smoothU = uWait * uWait * (3.0 - 2.0 * uWait)
      let fibIdx = Float(localParticleIndex & 31) + 0.5
      let zFib = 1.0 - 2.0 * (fibIdx / 32.0)
      let rFib = sqrt(max(0.0, 1.0 - zFib * zFib))
      let phiFib = fibIdx * 2.399_963_23 + time * 0.85
      let shellDir = SIMD3<Float>(rFib * cos(phiFib), zFib, rFib * sin(phiFib))
      let shellRadius = config.baseCrystalScale * 2.4 * smoothU
      let waitPos = originPos + shellDir * shellRadius
      let waitScale = config.baseCrystalScale * (0.42 + 0.30 * smoothU)
      return (
        false, true, waitPos, originVel, originNormal, originNode.positionAndSpeed.w,
        shellRadius, waitScale
      )
    }

    let n1 = n0 &+ 1
    let slot0 = Int(n0 & Int32(ringMask))
    let slot1 = Int(n1 & Int32(ringMask))
    let node0 = storage[base + slot0]
    let node1 = storage[base + slot1]

    let xi2 = xi * xi
    let xi3 = xi2 * xi
    let h00 = 2.0 * xi3 - 3.0 * xi2 + 1.0
    let h10 = xi3 - 2.0 * xi2 + xi
    let h01 = -2.0 * xi3 + 3.0 * xi2
    let h11 = xi3 - xi2

    let p0 = SIMD3<Float>(
      node0.positionAndSpeed.x, node0.positionAndSpeed.y, node0.positionAndSpeed.z)
    let p1 = SIMD3<Float>(
      node1.positionAndSpeed.x, node1.positionAndSpeed.y, node1.positionAndSpeed.z)
    let m0 = SIMD3<Float>(
      node0.tangentScaledAndArc.x, node0.tangentScaledAndArc.y, node0.tangentScaledAndArc.z)
    let m1 = SIMD3<Float>(
      node1.tangentScaledAndArc.x, node1.tangentScaledAndArc.y, node1.tangentScaledAndArc.z)

    let pos = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1

    let dh00 = 6.0 * xi2 - 6.0 * xi
    let dh10 = 3.0 * xi2 - 4.0 * xi + 1.0
    let dh01 = -6.0 * xi2 + 6.0 * xi
    let dh11 = 3.0 * xi2 - 2.0 * xi
    let vel = dh00 * p0 + dh10 * m0 + dh01 * p1 + dh11 * m1

    let b0 = SIMD3<Float>(
      node0.normalAndStream.x, node0.normalAndStream.y, node0.normalAndStream.z)
    let b1 = SIMD3<Float>(
      node1.normalAndStream.x, node1.normalAndStream.y, node1.normalAndStream.z)
    let tLen = simd_length(vel)
    let tangent = tLen > 1e-7 ? (vel / tLen) : SIMD3<Float>(0, 0, 1)
    var blendedN = simd_mix(b0, b1, SIMD3<Float>(repeating: xi))
    blendedN -= tangent * simd_dot(blendedN, tangent)
    let nLen = simd_length(blendedN)
    let fallbackAxis = abs(tangent.y) < 0.9 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
    let unitNormal =
      nLen > 1e-5
      ? (blendedN / nLen)
      : simd_normalize(fallbackAxis - tangent * simd_dot(fallbackAxis, tangent))

    let speedNorm =
      node0.positionAndSpeed.w + (node1.positionAndSpeed.w - node0.positionAndSpeed.w) * xi
    let localSpacing = max(tLen * particleNodeStep, 1e-4)
    let nominalForward =
      config.baseCrystalScale * (1.0 + config.velocityStretch * speedNorm)
    let forwardScale = min(nominalForward, localSpacing * 0.78)

    return (true, true, pos, vel, unitNormal, speedNorm, localSpacing, forwardScale)
  }

  // MARK: - Private Float64 RK4 & Parallel-Transport Helpers

  @inline(__always)
  private func reorientToScene(_ p: SIMD3<Double>) -> SIMD3<Double> {
    SIMD3<Double>(p.x, p.z, p.y)
  }

  @inline(__always)
  private func isStateHealthy(_ p: SIMD3<Double>) -> Bool {
    guard p.x.isFinite && p.y.isFinite && p.z.isFinite else { return false }
    let r2 = simd_length_squared(p)
    guard r2 <= config.maxValidRadius * config.maxValidRadius else { return false }
    let d = config.derivative(p)
    guard d.x.isFinite && d.y.isFinite && d.z.isFinite else { return false }
    return simd_length(d) >= config.minActiveSpeed
  }

  private func prepareInitialSeed(streamIndex: Int, generation: Int) -> SIMD3<Double> {
    for attempt in 0..<8 {
      var candidate = config.makeSeed(streamIndex, generation * 8 + attempt)
      var healthy = true
      if config.burnInNodes > 0 {
        for _ in 0..<config.burnInNodes {
          candidate = integrateRK4Substeps(from: candidate)
          if !(candidate.x.isFinite && candidate.y.isFinite && candidate.z.isFinite)
            || simd_length_squared(candidate) > config.maxValidRadius * config.maxValidRadius
          {
            healthy = false
            break
          }
        }
      }
      if healthy && isStateHealthy(candidate) {
        return candidate
      }
    }
    return config.makeSeed(streamIndex, 0)
  }

  @inline(__always)
  private func integrateRK4Substeps(from start: SIMD3<Double>) -> SIMD3<Double> {
    let substeps = max(config.substepsPerNode, 1)
    let h = config.nodeStepH / Double(substeps)
    let halfH = 0.5 * h
    let sixthH = h / 6.0
    var p = start
    for _ in 0..<substeps {
      let k1 = config.derivative(p)
      let k2 = config.derivative(p + halfH * k1)
      let k3 = config.derivative(p + halfH * k2)
      let k4 = config.derivative(p + h * k3)
      p += sixthH * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    }
    return p
  }

  @inline(__always)
  private func stepNodeRK4(
    from current: SIMD3<Double>,
    streamIndex: Int,
    generation: Int
  ) -> SIMD3<Double> {
    let next = integrateRK4Substeps(from: current)
    if next.x.isFinite && next.y.isFinite && next.z.isFinite
      && simd_length_squared(next) <= config.maxValidRadius * config.maxValidRadius
    {
      return next
    }
    return prepareInitialSeed(streamIndex: streamIndex, generation: generation &+ 17)
  }

  private func makeInitialPerpendicularUnit(to velocity: SIMD3<Double>) -> SIMD3<Double> {
    let vLen = simd_length(velocity)
    let tangent = vLen > 1e-12 ? (velocity / vLen) : SIMD3<Double>(0, 0, 1)
    let ref = abs(tangent.y) < 0.85 ? SIMD3<Double>(0, 1, 0) : SIMD3<Double>(1, 0, 0)
    let perp = ref - tangent * simd_dot(ref, tangent)
    let pLen = simd_length(perp)
    return pLen > 1e-12 ? (perp / pLen) : SIMD3<Double>(1, 0, 0)
  }

  @inline(__always)
  private func transportBishopNormal(
    _ prevNormal: SIMD3<Double>,
    alongSceneVelocity velocity: SIMD3<Double>
  ) -> SIMD3<Double> {
    let vLen = simd_length(velocity)
    guard vLen > 1e-12 else { return prevNormal }
    let tangent = velocity / vLen
    let projected = prevNormal - tangent * simd_dot(prevNormal, tangent)
    let pLen = simd_length(projected)
    if pLen > 1e-9 {
      return projected / pLen
    }
    return makeInitialPerpendicularUnit(to: tangent)
  }

  @inline(__always)
  private func buildRingNode(
    state: SIMD3<Double>,
    derivative: SIMD3<Double>,
    arcLength: Double,
    bishopNormal: SIMD3<Double>,
    streamNorm: Float
  ) -> AttractorRingNode {
    let scenePos = reorientToScene(state) * config.worldScale + config.sceneOffset
    let sceneHermiteDeriv = reorientToScene(derivative) * (config.nodeStepH * config.worldScale)

    let rawSpeed = simd_length(derivative)
    let denom = max(config.speedReferenceRange.y - config.speedReferenceRange.x, 1e-9)
    let speedNorm = min(max((rawSpeed - config.speedReferenceRange.x) / denom, 0.0), 1.0)
    let wrappedArc = Float(arcLength.truncatingRemainder(dividingBy: 4096.0))

    return AttractorRingNode(
      positionAndSpeed: SIMD4<Float>(
        Float(scenePos.x),
        Float(scenePos.y),
        Float(scenePos.z),
        Float(speedNorm)
      ),
      tangentScaledAndArc: SIMD4<Float>(
        Float(sceneHermiteDeriv.x),
        Float(sceneHermiteDeriv.y),
        Float(sceneHermiteDeriv.z),
        wrappedArc
      ),
      normalAndStream: SIMD4<Float>(
        Float(bishopNormal.x),
        Float(bishopNormal.y),
        Float(bishopNormal.z),
        streamNorm
      )
    )
  }
}

// MARK: - Canonical Strange Attractor Configurations (Airy Spacing + Single-Point Progressive Emergence)

extension AttractorSystemConfig {
  /// Classic Lorenz (1963) strange attractor emerging from a single ~5.5 cm compact jewel cluster
  /// on the front saddle stem `(0, 0, 10.5)` -> scene `(0.0, +2.32m, -1.50m)`.
  static func lorenz(
    sigma: Double = 10.0,
    beta: Double = 8.0 / 3.0,
    rho: Double = 28.0,
    worldScale: Double = 0.24
  ) -> AttractorSystemConfig {
    AttractorSystemConfig(
      name: "Lorenz",
      streamCount: 8,
      ringCapacity: 8192,
      substepsPerNode: 8,
      nodeStepH: 0.0032,
      preferredParticleNodeStep: 0.5,
      simTimeRate: 0.34,
      burnInNodes: 0,
      worldScale: worldScale,
      sceneOffset: SIMD3<Double>(0.0, -0.2, -1.5),
      speedReferenceRange: SIMD2<Double>(18.0, 215.0),
      maxValidRadius: 90.0,
      minActiveSpeed: 0.25,
      baseCrystalScale: 0.0175,
      accentScaleMultiplier: 1.48,
      velocityStretch: 0.30,
      derivative: { p in
        SIMD3<Double>(
          sigma * (p.y - p.x),
          p.x * (rho - p.z) - p.y,
          p.x * p.y - beta * p.z
        )
      },
      makeSeed: { streamIndex, variant in
        let count = 8.0
        let phase = Double(variant) * 0.618_033_988_75
        let theta = (Double(streamIndex) / count + phase) * (2.0 * Double.pi)
        let u = (Double(streamIndex) + 0.5) / count * 2.0 - 1.0
        let radial = 0.115 * sqrt(max(0.15, 1.0 - 0.65 * u * u))
        return SIMD3<Double>(
          radial * cos(theta),
          radial * sin(theta),
          10.5 + 0.075 * u
        )
      }
    )
  }

  /// Four-Wing strange attractor emerging from a single ~14 cm compact jewel cluster
  /// right upstream of the chaotic 4-lobe saddle `(-0.5102, -0.3707, 0.6583)` -> scene `(-2.45m, +2.96m, -3.28m)`.
  static func fourWing(
    a: Double = 0.2,
    b: Double = 0.01,
    c: Double = -0.4,
    worldScale: Double = 4.8
  ) -> AttractorSystemConfig {
    AttractorSystemConfig(
      name: "FourWing",
      streamCount: 8,
      ringCapacity: 8192,
      substepsPerNode: 8,
      nodeStepH: 0.0170,
      preferredParticleNodeStep: 0.5,
      simTimeRate: 0.80,
      burnInNodes: 0,
      worldScale: worldScale,
      sceneOffset: SIMD3<Double>(0.0, -0.2, -1.5),
      speedReferenceRange: SIMD2<Double>(0.08, 2.40),
      maxValidRadius: 15.0,
      minActiveSpeed: 0.010,
      baseCrystalScale: 0.0270,
      accentScaleMultiplier: 1.46,
      velocityStretch: 0.30,
      derivative: { p in
        SIMD3<Double>(
          a * p.x + yzTerm(p),
          b * p.x + c * p.y - p.x * p.z,
          -p.z - p.x * p.y
        )
      },
      makeSeed: { streamIndex, variant in
        let center = SIMD3<Double>(-0.5102, -0.3707, 0.6583)
        let count = 8.0
        let phase = Double(variant) * 0.618_033_988_75
        let theta = (Double(streamIndex) / count + phase) * (2.0 * Double.pi)
        let u = (Double(streamIndex) + 0.5) / count * 2.0 - 1.0
        let r = 0.015
        let xyR = r * sqrt(max(0.2, 1.0 - 0.6 * u * u))
        return center + SIMD3<Double>(xyR * cos(theta), xyR * sin(theta), r * 0.8 * u)
      }
    )
  }

  @inline(__always)
  private static func yzTerm(_ p: SIMD3<Double>) -> Double {
    p.y * p.z
  }

  /// Aizawa torus-tube strange attractor emerging from a single ~14 cm jewel cluster
  /// symmetrically encircling the upper central vortex `(0.0, 0.0, 0.78)` -> scene `(0.00m, +3.54m, -1.50m)`,
  /// spiraling upward and blooming into an 8-ribbed umbrella fountain across the spherical torus shell.
  static func aizawa(
    a: Double = 0.95,
    b: Double = 0.7,
    c: Double = 0.6,
    d: Double = 3.5,
    e: Double = 0.25,
    f: Double = 0.1,
    worldScale: Double = 4.8
  ) -> AttractorSystemConfig {
    AttractorSystemConfig(
      name: "Aizawa",
      streamCount: 8,
      ringCapacity: 8192,
      substepsPerNode: 8,
      nodeStepH: 0.0058,
      preferredParticleNodeStep: 0.5,
      simTimeRate: 0.40,
      burnInNodes: 0,
      worldScale: worldScale,
      sceneOffset: SIMD3<Double>(0.0, -0.2, -1.5),
      speedReferenceRange: SIMD2<Double>(0.85, 4.35),
      maxValidRadius: 10.0,
      minActiveSpeed: 0.08,
      baseCrystalScale: 0.0205,
      accentScaleMultiplier: 1.48,
      velocityStretch: 0.28,
      derivative: { p in
        let r2 = p.x * p.x + p.y * p.y
        return SIMD3<Double>(
          (p.z - b) * p.x - d * p.y,
          d * p.x + (p.z - b) * p.y,
          c + a * p.z - (p.z * p.z * p.z) / 3.0 - r2 * (1.0 + e * p.z)
            + f * p.z * p.x * p.x * p.x
        )
      },
      makeSeed: { streamIndex, variant in
        let center = SIMD3<Double>(0.0, 0.0, 0.78)
        let count = 8.0
        let phase = Double(variant) * 0.618_033_988_75
        let theta = (Double(streamIndex) / count + phase) * (2.0 * Double.pi)
        let u = (Double(streamIndex) + 0.5) / count * 2.0 - 1.0
        let r = 0.015
        return center + SIMD3<Double>(r * cos(theta), r * sin(theta), 0.008 * u)
      }
    )
  }
}
