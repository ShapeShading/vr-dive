import Foundation
import Metal
import simd

nonisolated struct StarseaRawMesh<Vertex> {
  let vertices: [Vertex]
  let indices: [UInt32]
  let label: String
}

nonisolated struct StarseaRawToyGroup {
  let mesh: StarseaRawMesh<StarseaToyVertex>
  let instances: [StarseaToyInstance]
  let tileIndices: [Int]
}

nonisolated struct StarseaRawLandmark {
  let mesh: StarseaRawMesh<StarseaSceneVertex>
  let bounds: StarseaAABB
}

nonisolated struct StarseaRawIsletLOD {
  let descriptor: StarseaIsletDescriptor
  let bounds: StarseaAABB
  let ownerTileIndex: Int
  let highMesh: StarseaRawMesh<StarseaSceneVertex>
  let lowMesh: StarseaRawMesh<StarseaSceneVertex>
}

/// Pre-partitioned instances belonging to one fixed `16m × 16m` Quadtree leaf parcel ("地块").
nonisolated struct StarseaTileBucket {
  var nearHigh3D: [StarseaStarInstance] = []
  var nearCompact3D: [StarseaStarInstance] = []
  var nearMicro3D: [StarseaStarInstance] = []
  var midCompact3D: [StarseaStarInstance] = []
  var midSoftSprites: [StarseaSoftStarInstance] = []
  var farSoftSprites: [StarseaSoftStarInstance] = []
  var nearGlows: [StarseaGlowInstance] = []
  var midGlows: [StarseaGlowInstance] = []
}

nonisolated struct StarseaRawScene {
  let skyDome: StarseaRawMesh<SIMD4<Float>>
  let skyHorizonBackdrop: StarseaRawMesh<StarseaSceneVertex>
  let crescentMoonStop: StarseaRawLandmark
  let isletLODs: [StarseaRawIsletLOD]
  let playerBoat: StarseaRawMesh<StarseaSceneVertex>
  let oceanGrid: StarseaRawMesh<StarseaWaterVertex>
  let plumpStarMeshHigh: StarseaRawMesh<StarseaStarVertex>
  let plumpStarMeshCompact: StarseaRawMesh<StarseaStarVertex>
  let plumpStarMeshMicro: StarseaRawMesh<StarseaStarVertex>
  let starInstancesHigh: [StarseaStarInstance]
  let starInstancesCompact: [StarseaStarInstance]
  let tileBuckets: [StarseaTileBucket]
  let globalLagoonGlows: [StarseaGlowInstance]
  let toyGroups: [StarseaRawToyGroup]
  let glowInstances: [StarseaGlowInstance]
}

nonisolated struct StarseaBuiltMesh {
  let vertexBuffer: MTLBuffer
  let indexBuffer: MTLBuffer
  let indexCount: Int
}

nonisolated struct StarseaBuiltLandmark {
  let mesh: StarseaBuiltMesh
  let bounds: StarseaAABB
}

nonisolated struct StarseaBuiltIsletLOD {
  let centerXZ: SIMD2<Float>
  let radius: Float
  let bounds: StarseaAABB
  let ownerTileIndex: Int
  let highMesh: StarseaBuiltMesh
  let lowMesh: StarseaBuiltMesh
}

nonisolated struct StarseaBuiltToyGroup {
  let mesh: StarseaBuiltMesh
  let instances: [StarseaToyInstance]
  let tileIndices: [Int]
  let ringBuffers: [MTLBuffer]
}

nonisolated struct StarseaBuiltScene {
  static let maxFramesInFlight = 3

  let skyDome: StarseaBuiltMesh
  let skyHorizonBackdrop: StarseaBuiltMesh
  let crescentMoonStop: StarseaBuiltLandmark
  let isletLODs: [StarseaBuiltIsletLOD]
  let playerBoat: StarseaBuiltMesh
  let oceanGrid: StarseaBuiltMesh
  let plumpStarMeshHigh: StarseaBuiltMesh
  let plumpStarMeshCompact: StarseaBuiltMesh
  let plumpStarMeshMicro: StarseaBuiltMesh

  let tileBuckets: [StarseaTileBucket]
  let globalLagoonGlows: [StarseaGlowInstance]
  let toyGroups: [StarseaBuiltToyGroup]

  /// Triple-buffered dynamic instance & clarity buffers assembled per-frame from visible Quadtree tiles.
  let highStarRingBuffers: [MTLBuffer]
  let compactStarRingBuffers: [MTLBuffer]
  let microStarRingBuffers: [MTLBuffer]
  let softStarRingBuffers: [MTLBuffer]
  let glowRingBuffers: [MTLBuffer]
  let clarityRingBuffers: [MTLBuffer]
}

nonisolated enum StarseaSceneError: Error {
  case bufferAllocationFailed(String)
}

/// Deterministic fast PRNG so the Starsea star-streams, islets, and curios
/// spawn in an identical, carefully composed layout on every launch.
private nonisolated struct StarseaRNG {
  private var state: UInt64

  init(seed: UInt64) {
    self.state = seed == 0 ? 0x9E37_79B9_7F4A_7C15 : seed
  }

  mutating func nextUInt64() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }

  mutating func nextFloat() -> Float {
    Float(nextUInt64() >> 40) / Float(1 << 24)
  }

  mutating func range(_ low: Float, _ high: Float) -> Float {
    low + (high - low) * nextFloat()
  }
}

nonisolated enum StarseaSceneBuilder {
  static let highDetailStarTarget = 3_400
  static let compactStarTarget = 18_000
  static var totalStarInstances: Int { highDetailStarTarget + compactStarTarget }

  static var islets: [StarseaIsletDescriptor] { StarseaNavigationConfig.islets }

  static func buildRawScene() -> StarseaRawScene {
    let starsAndGlows = makeStarAndGlowInstances()
    let partitioned = partitionIntoQuadtreeBuckets(
      highStars: starsAndGlows.highStars,
      compactStars: starsAndGlows.compactStars,
      glows: starsAndGlows.glows)

    return StarseaRawScene(
      skyDome: makeSkyDome(),
      skyHorizonBackdrop: makeSkyHorizonBackdropMesh(),
      crescentMoonStop: makeCrescentMoonLandmark(),
      isletLODs: makeIsletLODMeshes(),
      playerBoat: makePlayerBoatMesh(),
      oceanGrid: makeAdaptiveOceanGrid(),
      plumpStarMeshHigh: makeWatertightFivePointStarMesh(
        rings: 3, sectorsPerArm: 10, label: "Starsea Plump Star High"),
      plumpStarMeshCompact: makeWatertightFivePointStarMesh(
        rings: 2, sectorsPerArm: 6, label: "Starsea Plump Star Compact"),
      plumpStarMeshMicro: makeWatertightFivePointStarMesh(
        rings: 2, sectorsPerArm: 4, label: "Starsea Plump Star Micro"),
      starInstancesHigh: starsAndGlows.highStars,
      starInstancesCompact: starsAndGlows.compactStars,
      tileBuckets: partitioned.buckets,
      globalLagoonGlows: partitioned.globalLagoonGlows,
      toyGroups: makeToyGroups(),
      glowInstances: starsAndGlows.glows
    )
  }

  static func buildAll(device: MTLDevice) throws -> StarseaBuiltScene {
    let raw = buildRawScene()
    let skyDome = try uploadRawMesh(device: device, raw: raw.skyDome)
    let skyBackdrop = try uploadRawMesh(device: device, raw: raw.skyHorizonBackdrop)
    let moonMesh = try uploadRawMesh(device: device, raw: raw.crescentMoonStop.mesh)
    let moonLandmark = StarseaBuiltLandmark(mesh: moonMesh, bounds: raw.crescentMoonStop.bounds)

    var builtIslets: [StarseaBuiltIsletLOD] = []
    builtIslets.reserveCapacity(raw.isletLODs.count)
    for item in raw.isletLODs {
      let high = try uploadRawMesh(device: device, raw: item.highMesh)
      let low = try uploadRawMesh(device: device, raw: item.lowMesh)
      builtIslets.append(
        StarseaBuiltIsletLOD(
          centerXZ: item.descriptor.centerXZ,
          radius: item.descriptor.radius,
          bounds: item.bounds,
          ownerTileIndex: item.ownerTileIndex,
          highMesh: high,
          lowMesh: low))
    }

    let playerBoat = try uploadRawMesh(device: device, raw: raw.playerBoat)
    let oceanGrid = try uploadRawMesh(device: device, raw: raw.oceanGrid)
    let plumpStarHigh = try uploadRawMesh(device: device, raw: raw.plumpStarMeshHigh)
    let plumpStarCompact = try uploadRawMesh(device: device, raw: raw.plumpStarMeshCompact)
    let plumpStarMicro = try uploadRawMesh(device: device, raw: raw.plumpStarMeshMicro)

    let ringCount = StarseaBuiltScene.maxFramesInFlight
    let highCap = max(raw.starInstancesHigh.count, 1)
    let compactCap = max(raw.starInstancesCompact.count + raw.starInstancesHigh.count, 1)
    let microCap = max(raw.starInstancesCompact.count, 1)
    let softCap = max(raw.starInstancesHigh.count + raw.starInstancesCompact.count, 1)
    let glowCap = max(raw.glowInstances.count, 1)

    var highRings: [MTLBuffer] = []
    var compactRings: [MTLBuffer] = []
    var microRings: [MTLBuffer] = []
    var softRings: [MTLBuffer] = []
    var glowRings: [MTLBuffer] = []
    var clarityRings: [MTLBuffer] = []
    let clarityVecCount = StarseaQuadtree.leafCount / 4

    for slot in 0..<ringCount {
      highRings.append(
        try allocateDynamicBuffer(
          device: device, count: highCap, elementType: StarseaStarInstance.self,
          label: "Starsea High3D Ring \(slot)"))
      compactRings.append(
        try allocateDynamicBuffer(
          device: device, count: compactCap, elementType: StarseaStarInstance.self,
          label: "Starsea Compact3D Ring \(slot)"))
      microRings.append(
        try allocateDynamicBuffer(
          device: device, count: microCap, elementType: StarseaStarInstance.self,
          label: "Starsea Micro3D Ring \(slot)"))
      softRings.append(
        try allocateDynamicBuffer(
          device: device, count: softCap, elementType: StarseaSoftStarInstance.self,
          label: "Starsea SoftSprite Ring \(slot)"))
      glowRings.append(
        try allocateDynamicBuffer(
          device: device, count: glowCap, elementType: StarseaGlowInstance.self,
          label: "Starsea Glow Ring \(slot)"))
      clarityRings.append(
        try allocateDynamicBuffer(
          device: device, count: clarityVecCount, elementType: SIMD4<Float>.self,
          label: "Starsea TileClarity Ring \(slot)"))
    }

    var builtToys: [StarseaBuiltToyGroup] = []
    for (idx, group) in raw.toyGroups.enumerated() {
      let mesh = try uploadRawMesh(device: device, raw: group.mesh)
      var tRings: [MTLBuffer] = []
      for slot in 0..<ringCount {
        tRings.append(
          try allocateDynamicBuffer(
            device: device, count: max(group.instances.count, 1),
            elementType: StarseaToyInstance.self,
            label: "Starsea Curio \(idx) Ring \(slot)"))
      }
      builtToys.append(
        StarseaBuiltToyGroup(
          mesh: mesh,
          instances: group.instances,
          tileIndices: group.tileIndices,
          ringBuffers: tRings))
    }

    return StarseaBuiltScene(
      skyDome: skyDome,
      skyHorizonBackdrop: skyBackdrop,
      crescentMoonStop: moonLandmark,
      isletLODs: builtIslets,
      playerBoat: playerBoat,
      oceanGrid: oceanGrid,
      plumpStarMeshHigh: plumpStarHigh,
      plumpStarMeshCompact: plumpStarCompact,
      plumpStarMeshMicro: plumpStarMicro,
      tileBuckets: raw.tileBuckets,
      globalLagoonGlows: raw.globalLagoonGlows,
      toyGroups: builtToys,
      highStarRingBuffers: highRings,
      compactStarRingBuffers: compactRings,
      microStarRingBuffers: microRings,
      softStarRingBuffers: softRings,
      glowRingBuffers: glowRings,
      clarityRingBuffers: clarityRings
    )
  }

  // MARK: - Sky Dome

  private static func makeSkyDome() -> StarseaRawMesh<SIMD4<Float>> {
    let lonSegments = 40
    let latSegments = 20
    var vertices: [SIMD4<Float>] = []
    vertices.reserveCapacity((lonSegments + 1) * (latSegments + 1))

    for lat in 0...latSegments {
      let phi = -Float.pi * 0.5 + (Float(lat) / Float(latSegments)) * Float.pi
      let cosPhi = cos(phi)
      let sinPhi = sin(phi)
      for lon in 0...lonSegments {
        let theta = (Float(lon) / Float(lonSegments)) * (Float.pi * 2.0)
        vertices.append(
          SIMD4<Float>(
            cosPhi * cos(theta),
            sinPhi,
            cosPhi * sin(theta),
            1.0))
      }
    }

    var indices: [UInt32] = []
    indices.reserveCapacity(lonSegments * latSegments * 6)
    let stride = lonSegments + 1
    for lat in 0..<latSegments {
      for lon in 0..<lonSegments {
        let a = UInt32(lat * stride + lon)
        let b = a + 1
        let c = UInt32((lat + 1) * stride + lon)
        let d = c + 1
        indices.append(contentsOf: [a, c, b, b, c, d])
      }
    }

    return StarseaRawMesh(vertices: vertices, indices: indices, label: "Starsea Sky Dome")
  }

  // MARK: - Adaptive Camera-Centered Ocean Surface (Right-Sized for 90Hz Vision Pro)

  private static func makeAdaptiveOceanGrid() -> StarseaRawMesh<StarseaWaterVertex> {
    let radialRings = 56
    let angularSegments = 96
    let maxRadius: Float = 860.0

    var vertices: [StarseaWaterVertex] = []
    vertices.reserveCapacity((radialRings + 1) * (angularSegments + 1))

    for rIdx in 0...radialRings {
      let t = Float(rIdx) / Float(radialRings)
      let radius = maxRadius * pow(t, 2.25)
      for aIdx in 0...angularSegments {
        let angle = (Float(aIdx) / Float(angularSegments)) * (Float.pi * 2.0)
        let x = radius * cos(angle)
        let z = radius * sin(angle)
        vertices.append(
          StarseaWaterVertex(offsetAndRadial: SIMD4<Float>(x, z, t, 0)))
      }
    }

    var indices: [UInt32] = []
    indices.reserveCapacity(radialRings * angularSegments * 6)
    let rowStride = angularSegments + 1
    for rIdx in 0..<radialRings {
      for aIdx in 0..<angularSegments {
        let a = UInt32(rIdx * rowStride + aIdx)
        let b = a + 1
        let c = UInt32((rIdx + 1) * rowStride + aIdx)
        let d = c + 1
        indices.append(contentsOf: [a, b, c, b, d, c])
      }
    }

    return StarseaRawMesh(vertices: vertices, indices: indices, label: "Starsea Adaptive Ocean")
  }

  // MARK: - True Watertight 3D Rounded & Ridged 5-Pointed Star ("立体圆润五角幸运星")

  /// Evaluates the exact rounded-corner 5-pointed star polar contour `R(theta)`
  /// (straight 5-pointed star edges with soft filleted tips & valleys — never a
  /// sinusoidal flower petal!) and returns `(radius, ridgeFactor)` where
  /// `ridgeFactor` is `1.0` along the 5 outer arm spines and `0.0` in the 5 valleys.
  static func evaluateFivePointStarContour(_ theta: Float) -> (
    radius: Float, ridgeFactor: Float
  ) {
    let halfSector = Float.pi / 5.0  // 36 degrees
    let fullSector = halfSector * 2.0  // 72 degrees
    // Shift by +pi so theta = pi (local -Z, upright 12 o'clock) is the top star tip!
    var wrapped = fmod(theta + Float.pi + halfSector, fullSector)
    if wrapped < 0 { wrapped += fullSector }
    let alpha = abs(wrapped - halfSector)  // 0 at outer tip, pi/5 at inner valley
    let u = min(max(alpha / halfSector, 0.0), 1.0)

    // True straight-edged 5-pointed star with tactile chubby rounded tips & inner valleys!
    let eTip: Float = 0.145
    let eVal: Float = 0.085
    let f0 = eTip - sqrt(1.0 + eVal * eVal)
    let f1 = sqrt(1.0 + eTip * eTip) - eVal
    let rawF = sqrt(u * u + eTip * eTip) - sqrt((1.0 - u) * (1.0 - u) + eVal * eVal)
    let uFillet = min(max((rawF - f0) / max(f1 - f0, 1e-5), 0.0), 1.0)

    let alphaSmooth = uFillet * halfSector
    let rOut: Float = 1.0
    let rIn: Float = 0.475  // Cute plump 5-pointed star inner-to-outer valley ratio
    let xv = rIn * sin(halfSector)
    let zv = rIn * cos(halfSector)
    // Exact polar intersection with straight star edge from (0, rOut) to (xv, zv)
    let denom = cos(alphaSmooth) + sin(alphaSmooth) * ((rOut - zv) / max(xv, 1e-5))
    let r = rOut / max(denom, 1e-4)
    return (r, 1.0 - uFillet)
  }

  /// Evaluates a 100% watertight 3D plump star point: `y` reaches `±crownHeight` at
  /// `rho = 0` with proud 3D ridges running out to the 5 tips, and reaches
  /// **exact `y == 0.0` at `rho == 1.0`** so top and bottom halves meet seamlessly!
  private static func evaluatePlumpStarPoint(
    rho: Float,
    theta: Float,
    signY: Float,
    crownHeight: Float = 0.46
  ) -> (pos: SIMD3<Float>, ridge: Float) {
    let clampedRho = min(max(rho, 0.0), 1.0)
    let (contour, ridge) = evaluateFivePointStarContour(theta)
    let r = clampedRho * contour
    let x = r * sin(theta)
    let z = r * cos(theta)

    if clampedRho >= 0.9999 {
      return (SIMD3<Float>(x, 0.0, z), ridge)
    }

    // Hybrid 3D profile: crisp star tent-ridge `(1 - rho)` blended with a plump
    // rounded pillow bevel `(1 - rho^2)^0.58` that meets `y = 0` vertically at `rho = 1`!
    let tent = 1.0 - clampedRho
    let roundedBevel = pow(max(1.0 - clampedRho * clampedRho, 0.0), 0.58)
    let profile = 0.50 * tent + 0.50 * roundedBevel
    // Sculpted 10-facet 3D star dihedral valley tuck vanishing at rho=0 and rho=1.
    let valleyTuck = 1.0 - 0.18 * sin(Float.pi * clampedRho) * (1.0 - ridge)
    let y = signY * crownHeight * profile * valleyTuck
    return (SIMD3<Float>(x, y, z), ridge)
  }

  private static func evaluatePlumpStarNormal(
    rho: Float,
    theta: Float,
    signY: Float,
    crownHeight: Float = 0.46
  ) -> SIMD3<Float> {
    if rho < 0.002 {
      return SIMD3<Float>(0, signY, 0)
    }
    let epsR: Float = 0.018
    let epsT: Float = 0.018
    let r0 = min(max(rho, 0.015), 0.982)
    let pR1 = evaluatePlumpStarPoint(
      rho: min(1.0, r0 + epsR), theta: theta, signY: signY, crownHeight: crownHeight).pos
    let pR0 = evaluatePlumpStarPoint(
      rho: max(0.0, r0 - epsR), theta: theta, signY: signY, crownHeight: crownHeight).pos
    let pT1 = evaluatePlumpStarPoint(
      rho: r0, theta: theta + epsT, signY: signY, crownHeight: crownHeight).pos
    let pT0 = evaluatePlumpStarPoint(
      rho: r0, theta: theta - epsT, signY: signY, crownHeight: crownHeight).pos
    var n = signY > 0 ? simd_cross(pR1 - pR0, pT1 - pT0) : simd_cross(pT1 - pT0, pR1 - pR0)
    if simd_length_squared(n) < 1e-9 {
      return SIMD3<Float>(0, signY, 0)
    }
    n = simd_normalize(n)
    // At the rounded equator (rho -> 1), keep outward horizontal normal smooth so
    // top & bottom halves blend without a hard lighting crease.
    if rho > 0.96 {
      let flat = SIMD3<Float>(n.x, n.y * 0.28, n.z)
      if simd_length_squared(flat) > 1e-6 {
        n = simd_normalize(flat)
      }
    }
    return n
  }

  private static func makeWatertightFivePointStarMesh(
    rings: Int,
    sectorsPerArm: Int,
    label: String
  ) -> StarseaRawMesh<StarseaStarVertex> {
    let sectors = 5 * sectorsPerArm
    let crownHeight: Float = 0.46

    var vertices: [StarseaStarVertex] = []
    var indices: [UInt32] = []
    vertices.reserveCapacity(2 * (1 + rings * (sectors + 1)))
    indices.reserveCapacity(2 * sectors * (2 * rings - 1) * 3)

    for hemisphere in 0..<2 {
      let signY: Float = hemisphere == 0 ? 1.0 : -1.0
      let baseIndex = UInt32(vertices.count)

      // Center crown apex (`domeAndRidge` > 0 on +Y front dome, < 0 on -Y back dome)
      vertices.append(
        StarseaStarVertex(
          positionAndDome: SIMD4<Float>(0, signY * crownHeight, 0, signY * 2.0),
          normalAndArm: SIMD4<Float>(0, signY, 0, 0)))

      for ring in 1...rings {
        // Cosine/sine bevel-concentrated spacing preserves roundness at 4.4x fewer tris!
        let rho: Float = (ring == rings) ? 1.0 : sin((Float(ring) / Float(rings)) * (Float.pi * 0.5))
        for sec in 0...sectors {
          let theta = (Float(sec) / Float(sectors)) * (Float.pi * 2.0)
          let eval = evaluatePlumpStarPoint(
            rho: rho, theta: theta, signY: signY, crownHeight: crownHeight)
          let nrm = evaluatePlumpStarNormal(
            rho: rho, theta: theta, signY: signY, crownHeight: crownHeight)
          let domeAndRidge = signY * (1.0 + eval.ridge)
          vertices.append(
            StarseaStarVertex(
              positionAndDome: SIMD4<Float>(eval.pos.x, eval.pos.y, eval.pos.z, domeAndRidge),
              normalAndArm: SIMD4<Float>(nrm.x, nrm.y, nrm.z, rho)))
        }
      }

      let ringStride = UInt32(sectors + 1)
      for sec in 0..<UInt32(sectors) {
        let a = baseIndex
        let b = baseIndex + 1 + sec
        let c = baseIndex + 1 + sec + 1
        if signY > 0 {
          indices.append(contentsOf: [a, b, c])
        } else {
          indices.append(contentsOf: [a, c, b])
        }
      }

      for ring in 0..<(rings - 1) {
        let rStart = baseIndex + 1 + UInt32(ring) * ringStride
        let nextStart = rStart + ringStride
        for sec in 0..<UInt32(sectors) {
          let a = rStart + sec
          let b = a + 1
          let c = nextStart + sec
          let d = c + 1
          if signY > 0 {
            indices.append(contentsOf: [a, c, b, b, c, d])
          } else {
            indices.append(contentsOf: [a, b, c, b, d, c])
          }
        }
      }
    }

    return StarseaRawMesh(vertices: vertices, indices: indices, label: label)
  }

  // MARK: - Split Culling-Friendly Static Landmarks & Dual-LOD Islets

  private static func makeCrescentMoonLandmark() -> StarseaRawLandmark {
    var vertices: [StarseaSceneVertex] = []
    var indices: [UInt32] = []
    vertices.reserveCapacity(4_200)
    indices.reserveCapacity(15_000)
    appendGiantCrescentMoonStop(vertices: &vertices, indices: &indices)
    let mc = StarseaNavigationConfig.moonStopCenter
    let bounds = StarseaAABB(
      min: SIMD3<Float>(mc.x - 22.0, -3.0, mc.z - 20.0),
      max: SIMD3<Float>(mc.x + 18.0, 24.0, mc.z + 18.0))
    return StarseaRawLandmark(
      mesh: StarseaRawMesh(vertices: vertices, indices: indices, label: "Starsea Crescent Moon Stop"),
      bounds: bounds)
  }

  private static func makeSkyHorizonBackdropMesh() -> StarseaRawMesh<StarseaSceneVertex> {
    var vertices: [StarseaSceneVertex] = []
    var indices: [UInt32] = []
    appendSkyFloating3DStars(vertices: &vertices, indices: &indices)
    appendHorizonMiniPlanets(vertices: &vertices, indices: &indices)
    return StarseaRawMesh(vertices: vertices, indices: indices, label: "Starsea Sky & Horizon Planets")
  }

  private static func makeIsletLODMeshes() -> [StarseaRawIsletLOD] {
    var result: [StarseaRawIsletLOD] = []
    result.reserveCapacity(islets.count)
    for islet in islets {
      var highV: [StarseaSceneVertex] = []
      var highI: [UInt32] = []
      appendIslet(islet, vertices: &highV, indices: &highI)

      var lowV: [StarseaSceneVertex] = []
      var lowI: [UInt32] = []
      appendIsletLowLOD(islet, vertices: &lowV, indices: &lowI)

      let r = islet.radius * 1.38
      let bounds = StarseaAABB(
        min: SIMD3<Float>(islet.centerXZ.x - r, -4.0, islet.centerXZ.y - r),
        max: SIMD3<Float>(islet.centerXZ.x + r, 13.5, islet.centerXZ.y + r))
      let tileIdx = StarseaQuadtree.leafIndex(forXZ: islet.centerXZ)
      result.append(
        StarseaRawIsletLOD(
          descriptor: islet,
          bounds: bounds,
          ownerTileIndex: tileIdx,
          highMesh: StarseaRawMesh(vertices: highV, indices: highI, label: "Islet \(islet.index) High"),
          lowMesh: StarseaRawMesh(vertices: lowV, indices: lowI, label: "Islet \(islet.index) Low")))
    }
    return result
  }

  /// Soft, simplified distant Islet silhouette (~85% fewer triangles when islet's Quadtree tile is `.farSoft`).
  private static func appendIsletLowLOD(
    _ islet: StarseaIsletDescriptor,
    vertices: inout [StarseaSceneVertex],
    indices: inout [UInt32]
  ) {
    let cx = islet.centerXZ.x
    let cz = islet.centerXZ.y
    let r = islet.radius

    appendSphere(
      center: SIMD3<Float>(cx, -r * 0.50, cz),
      radius: r * 1.18,
      scale: SIMD3<Float>(1.0, 0.55, 1.0),
      segments: 14,
      color: SIMD4<Float>(0.76, 0.64, 0.42, 0.7),
      tag: 0.0,
      vertices: &vertices,
      indices: &indices)

    let lowerTurf: SIMD4<Float>
    let upperTurf: SIMD4<Float>
    switch islet.kind {
    case 1:
      lowerTurf = SIMD4<Float>(0.62, 0.48, 0.16, 0.65)
      upperTurf = SIMD4<Float>(0.80, 0.64, 0.22, 0.65)
    case 2:
      lowerTurf = SIMD4<Float>(0.16, 0.28, 0.44, 0.65)
      upperTurf = SIMD4<Float>(0.24, 0.40, 0.58, 0.65)
    default:
      lowerTurf = SIMD4<Float>(0.14, 0.45, 0.34, 0.65)
      upperTurf = SIMD4<Float>(0.21, 0.58, 0.41, 0.65)
    }
    appendSphere(
      center: SIMD3<Float>(cx, -r * 0.14, cz),
      radius: r * 0.96,
      scale: SIMD3<Float>(1.0, 0.52, 1.0),
      segments: 14,
      color: lowerTurf,
      tag: 0.0,
      vertices: &vertices,
      indices: &indices)
    let knollAngle = Float(islet.index) * 1.15
    let kx = cx + cos(knollAngle) * (r * 0.16)
    let kz = cz + sin(knollAngle) * (r * 0.16)
    appendSphere(
      center: SIMD3<Float>(kx, r * 0.12, kz),
      radius: r * 0.66,
      scale: SIMD3<Float>(1.0, 0.54, 1.0),
      segments: 12,
      color: upperTurf,
      tag: 0.0,
      vertices: &vertices,
      indices: &indices)

    let turfTopY = r * 0.42
    let toOrigin = simd_normalize(SIMD2<Float>(-cx, -cz))
    let dockYaw = atan2(toOrigin.x, -toOrigin.y)
    if islet.kind == 1 {
      // Distant windmill silhouette WITH 4 iconic sails & 2 golden tree puffs (~220 tris total)
      for side in [-1.0 as Float, 1.0] {
        let ang = side * 1.35 + 0.6
        appendSphere(
          center: SIMD3<Float>(cx + cos(ang) * (r * 0.44), turfTopY + 1.85, cz + sin(ang) * (r * 0.44)),
          radius: 1.35,
          scale: SIMD3<Float>(1.05, 0.95, 1.05),
          segments: 10,
          color: SIMD4<Float>(0.94, 0.70, 0.16, 0.55),
          tag: 0.0,
          vertices: &vertices,
          indices: &indices)
      }
      appendCylinder(
        base: SIMD3<Float>(kx, turfTopY, kz),
        height: 4.6,
        radiusBottom: 1.5,
        radiusTop: 1.0,
        segments: 10,
        color: SIMD4<Float>(0.94, 0.89, 0.78, 0.7),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
      appendCylinder(
        base: SIMD3<Float>(kx, turfTopY + 4.55, kz),
        height: 1.75,
        radiusBottom: 1.22,
        radiusTop: 0.06,
        segments: 10,
        color: SIMD4<Float>(0.72, 0.30, 0.20, 0.7),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
      let hubPos = SIMD3<Float>(kx + toOrigin.x * 1.15, turfTopY + 4.05, kz + toOrigin.y * 1.15)
      let right2D = SIMD2<Float>(-toOrigin.y, toOrigin.x)
      for b in 0..<4 {
        let bAngle = Float(b) * (Float.pi * 0.5) + 0.38
        let bx = cos(bAngle) * 1.55
        let by = sin(bAngle) * 1.55
        appendBox(
          center: hubPos + SIMD3<Float>(right2D.x * bx, by, right2D.y * bx),
          size: SIMD3<Float>(abs(cos(bAngle)) > 0.5 ? 2.6 : 0.58, abs(sin(bAngle)) > 0.5 ? 2.6 : 0.58, 0.09),
          yaw: dockYaw,
          color: SIMD4<Float>(0.96, 0.90, 0.76, 0.6),
          tag: 0.0,
          vertices: &vertices,
          indices: &indices)
      }
    } else if islet.kind == 6 {
      // Distant cabin silhouette
      appendBox(
        center: SIMD3<Float>(kx, turfTopY + 0.95, kz),
        size: SIMD3<Float>(3.5, 2.3, 3.1),
        yaw: 0,
        color: SIMD4<Float>(0.94, 0.89, 0.78, 0.7),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
      appendCylinder(
        base: SIMD3<Float>(kx, turfTopY + 2.1, kz),
        height: 2.1,
        radiusBottom: 2.85,
        radiusTop: 0.10,
        segments: 4,
        color: SIMD4<Float>(0.18, 0.44, 0.82, 0.65),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
    } else {
      // Multi-crown storybook distant grove (>105m) — eliminates single-ball pimple silhouette!
      let crownTint: SIMD4<Float> = (islet.kind == 3)
        ? SIMD4<Float>(0.88, 0.50, 0.68, 0.6)
        : SIMD4<Float>(0.18, 0.60, 0.38, 0.6)
      let offsets: [(SIMD3<Float>, Float)] = [
        (SIMD3<Float>(0.0, 1.85, 0.0), 1.85),
        (SIMD3<Float>(-r * 0.28, 1.35, r * 0.20), 1.45),
        (SIMD3<Float>(r * 0.26, 1.45, -r * 0.22), 1.50),
      ]
      for (off, rad) in offsets {
        appendSphere(
          center: SIMD3<Float>(kx, turfTopY, kz) + off,
          radius: rad,
          scale: SIMD3<Float>(1.15, 0.88, 1.15),
          segments: 12,
          color: crownTint,
          tag: 0.0,
          vertices: &vertices,
          indices: &indices)
      }
    }
  }

  private static func appendGiantCrescentMoonStop(
    vertices: inout [StarseaSceneVertex],
    indices: inout [UInt32]
  ) {
    let moonCenter = StarseaNavigationConfig.moonStopCenter
    let yaw: Float = 0.42
    let cosY = cos(yaw)
    let sinY = sin(yaw)

    func orient(_ local: SIMD3<Float>) -> SIMD3<Float> {
      SIMD3<Float>(
        moonCenter.x + local.x * cosY + local.z * sinY,
        moonCenter.y + local.y,
        moonCenter.z - local.x * sinY + local.z * cosY)
    }

    func orientDir(_ local: SIMD3<Float>) -> SIMD3<Float> {
      simd_normalize(
        SIMD3<Float>(
          local.x * cosY + local.z * sinY,
          local.y,
          -local.x * sinY + local.z * cosY))
    }

    let uSteps = 58
    let vSteps = 30
    let arcRadius: Float = 11.6
    let arcCenterY: Float = 7.4
    let alphaStart: Float = -0.55 * Float.pi
    let alphaEnd: Float = 0.59 * Float.pi

    func hornSpine(_ u: Float) -> (
      center: SIMD3<Float>, normalInward: SIMD3<Float>, binormalZ: SIMD3<Float>, radius: Float
    ) {
      let alpha = alphaStart + (alphaEnd - alphaStart) * u
      let cx = -arcRadius * cos(alpha)
      let cy = arcCenterY + arcRadius * sin(alpha)
      let center = SIMD3<Float>(cx, cy, 0)
      let inward = simd_normalize(SIMD3<Float>(cos(alpha), -sin(alpha), 0))
      let binormal = SIMD3<Float>(0, 0, 1)
      let envelope = pow(max(sin(Float.pi * u), 0.0), 0.54) * (1.10 - 0.22 * u)
      let radius: Float = 5.75 * envelope
      return (center, inward, binormal, radius)
    }

    let baseVertex = UInt32(vertices.count)
    for iu in 0...uSteps {
      let u = Float(iu) / Float(uSteps)
      let spine = hornSpine(u)
      let du: Float = 0.007
      let sPrev = hornSpine(max(0.0, u - du))
      let sNext = hornSpine(min(1.0, u + du))

      for iv in 0...vSteps {
        let v = (Float(iv) / Float(vSteps)) * (Float.pi * 2.0)
        let cv = cos(v)
        let sv = sin(v)

        func pointOnCrescent(
          _ sp: (
            center: SIMD3<Float>, normalInward: SIMD3<Float>, binormalZ: SIMD3<Float>, radius: Float
          )
        ) -> SIMD3<Float> {
          let innerPinch: Float = cv > 0 ? (1.0 - 0.15 * cv) : 1.0
          let rIn = sp.radius * innerPinch
          let rZ = sp.radius * 0.78
          return sp.center + sp.normalInward * (cv * rIn) + sp.binormalZ * (sv * rZ)
        }

        let pLocal = pointOnCrescent(spine)
        let pU0 = pointOnCrescent(sPrev)
        let pU1 = pointOnCrescent(sNext)
        let vNext = v + 0.035
        let innerPinchN: Float = cos(vNext) > 0 ? (1.0 - 0.15 * cos(vNext)) : 1.0
        let pV1 =
          spine.center
          + spine.normalInward * (cos(vNext) * spine.radius * innerPinchN)
          + spine.binormalZ * (sin(vNext) * spine.radius * 0.78)

        var nLocal = simd_cross(pV1 - pLocal, pU1 - pU0)
        if simd_length_squared(nLocal) < 1e-7 {
          nLocal = spine.normalInward * cv + spine.binormalZ * sv
        }
        nLocal = simd_normalize(nLocal)

        let isInnerRim = cv > 0.22 && u > 0.10 && u < 0.95
        let tag: Float = isInnerRim ? 3.0 : 2.0
        let rimParam = isInnerRim ? min(max((cv - 0.22) / 0.78, 0.0), 1.0) : u
        let baseGold = SIMD4<Float>(1.0, 0.84, 0.36, u)

        let worldP = orient(pLocal)
        let worldN = orientDir(nLocal)
        vertices.append(
          StarseaSceneVertex(
            positionAndTag: SIMD4<Float>(worldP.x, worldP.y, worldP.z, tag),
            normalAndParam: SIMD4<Float>(worldN.x, worldN.y, worldN.z, rimParam),
            color: baseGold))
      }
    }

    let rowStride = UInt32(vSteps + 1)
    for iu in 0..<UInt32(uSteps) {
      for iv in 0..<UInt32(vSteps) {
        let a = baseVertex + iu * rowStride + iv
        let b = a + 1
        let c = a + rowStride
        let d = c + 1
        indices.append(contentsOf: [a, b, c, b, d, c])
      }
    }

    // High-detail chubby peach-orange 5-pointed star perched atop the Crescent Moon ridge
    let topSpine = hornSpine(0.74)
    let perchedLocal = topSpine.center - topSpine.normalInward * (topSpine.radius + 1.08)
    appendSolidPlumpStar(
      center: orient(perchedLocal),
      scale: 2.15,
      yaw: -0.10,
      pitch: 1.48,
      roll: -0.20,
      color: SIMD4<Float>(1.15, 0.56, 0.18, 1.0),
      tag: 4.0,
      vertices: &vertices,
      indices: &indices)

    // Two smaller floating companion 3D stars drifting near the upper Moon curve
    appendSolidPlumpStar(
      center: orient(SIMD3<Float>(-10.2, 17.6, -2.0)),
      scale: 0.92,
      yaw: 0.12,
      pitch: 1.42,
      roll: 0.28,
      color: SIMD4<Float>(1.15, 0.88, 0.34, 1.0),
      tag: 4.0,
      vertices: &vertices,
      indices: &indices)
    appendSolidPlumpStar(
      center: orient(SIMD3<Float>(-13.4, 13.8, -1.2)),
      scale: 0.58,
      yaw: -0.25,
      pitch: 1.35,
      roll: -0.32,
      color: SIMD4<Float>(1.12, 0.72, 0.30, 1.0),
      tag: 4.0,
      vertices: &vertices,
      indices: &indices)

    // Detailed curved wooden Moon-Stop boarding pier with individual planks & bollards
    for plank in 0..<8 {
      let pz = 0.0 + Float(plank) * 0.42
      let shade: Float = (plank % 2 == 0) ? 1.0 : 0.91
      appendBox(
        center: orient(SIMD3<Float>(3.8, 0.32, pz)),
        size: SIMD3<Float>(5.4, 0.16, 0.36),
        yaw: yaw,
        color: SIMD4<Float>(0.54 * shade, 0.33 * shade, 0.17 * shade, 0.7),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
    }
    for postOffset in [
      SIMD3<Float>(1.3, -0.55, 0.1),
      SIMD3<Float>(6.2, -0.55, 0.1),
      SIMD3<Float>(1.3, -0.55, 2.9),
      SIMD3<Float>(6.2, -0.55, 2.9),
    ] {
      appendCylinder(
        base: orient(postOffset),
        height: 1.65,
        radiusBottom: 0.19,
        radiusTop: 0.19,
        segments: 12,
        color: SIMD4<Float>(0.38, 0.23, 0.12, 0.8),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
    }
    // Dock curved lantern post + hanging miniature 3D star lantern
    let dockPostBase = orient(SIMD3<Float>(6.0, 0.42, 2.8))
    appendCylinder(
      base: dockPostBase,
      height: 2.35,
      radiusBottom: 0.11,
      radiusTop: 0.08,
      segments: 10,
      color: SIMD4<Float>(0.32, 0.19, 0.11, 0.8),
      tag: 0.0,
      vertices: &vertices,
      indices: &indices)
    appendSolidPlumpStar(
      center: dockPostBase + SIMD3<Float>(0, 2.48, 0),
      scale: 0.44,
      yaw: 0.2,
      pitch: 1.5,
      roll: 0.1,
      color: SIMD4<Float>(1.25, 0.92, 0.38, 1.0),
      tag: 4.0,
      vertices: &vertices,
      indices: &indices)
  }

  /// Replaces stiff straight billboard lines with organic, varied-size 3D plump stars
  /// gently curving down from the night sky (matching the top-left of Petit Planet's vista!).
  private static func appendSkyFloating3DStars(
    vertices: inout [StarseaSceneVertex],
    indices: inout [UInt32]
  ) {
    let skyArcs: [[(pos: SIMD3<Float>, scale: Float, roll: Float, tint: SIMD4<Float>)]] = [
      // Left horizon graceful 3-star cascade (large -> medium -> small peach-gold)
      [
        (SIMD3<Float>(-115, 58, -175), 5.6, -0.18, SIMD4<Float>(1.22, 0.88, 0.48, 1.0)),
        (SIMD3<Float>(-102, 43, -182), 3.4, 0.24, SIMD4<Float>(1.20, 0.84, 0.44, 1.0)),
        (SIMD3<Float>(-108, 30, -188), 2.1, -0.35, SIMD4<Float>(1.15, 0.62, 0.32, 1.0)),
      ],
      // Right-back gentle 3-star constellation
      [
        (SIMD3<Float>(138, 62, -162), 4.8, 0.22, SIMD4<Float>(1.20, 0.90, 0.50, 1.0)),
        (SIMD3<Float>(152, 46, -156), 2.9, -0.28, SIMD4<Float>(0.82, 0.95, 1.15, 1.0)),
        (SIMD3<Float>(146, 33, -165), 1.8, 0.40, SIMD4<Float>(1.15, 0.78, 0.42, 1.0)),
      ],
      // Rear horizon star trio
      [
        (SIMD3<Float>(-95, 54, 185), 4.6, 0.15, SIMD4<Float>(1.20, 0.88, 0.46, 1.0)),
        (SIMD3<Float>(-82, 39, 192), 2.8, -0.30, SIMD4<Float>(0.78, 0.96, 1.10, 1.0)),
      ],
    ]

    for arc in skyArcs {
      for item in arc {
        let toOriginYaw = atan2(-item.pos.x, -item.pos.z)
        appendSolidPlumpStar(
          center: item.pos,
          scale: item.scale,
          yaw: toOriginYaw,
          pitch: 1.52,
          roll: item.roll,
          color: item.tint,
          tag: 4.0,
          vertices: &vertices,
          indices: &indices)
      }
    }
  }

  /// Dreamy spherical neighbor planets ("其他种星人的小星球") nestled on the dark-indigo
  /// cloud horizon (`tag == 6.0` for swirling pastel continents & atmospheric limb halo —
  /// zero protruding snowman-cap balls!).
  private static func appendHorizonMiniPlanets(
    vertices: inout [StarseaSceneVertex],
    indices: inout [UInt32]
  ) {
    let planets: [(center: SIMD3<Float>, radius: Float, baseCol: SIMD4<Float>)] = [
      (
        SIMD3<Float>(-76, 4.2, -222), 15.2,
        SIMD4<Float>(0.09, 0.24, 0.48, 0.15)
      ),
      (
        SIMD3<Float>(158, 6.4, -205), 17.0,
        SIMD4<Float>(0.08, 0.22, 0.46, 0.52)
      ),
      (
        SIMD3<Float>(45, 5.2, 238), 15.6,
        SIMD4<Float>(0.11, 0.21, 0.48, 0.85)
      ),
    ]

    for p in planets {
      appendSphere(
        center: p.center,
        radius: p.radius,
        scale: SIMD3<Float>(1.0, 0.97, 1.0),
        segments: 36,
        color: p.baseCol,
        tag: 6.0,
        vertices: &vertices,
        indices: &indices)
    }
  }

  // MARK: - Multi-Tiered Lush Miniature Planet-Islets ("12座禾夏星屿")

  private static func appendIslet(
    _ islet: StarseaIsletDescriptor,
    vertices: inout [StarseaSceneVertex],
    indices: inout [UInt32]
  ) {
    let cx = islet.centerXZ.x
    let cz = islet.centerXZ.y
    let r = islet.radius

    // 1. High-smoothness (38-segment) submerged coral/sandy reef apron
    appendSphere(
      center: SIMD3<Float>(cx, -r * 0.50, cz),
      radius: r * 1.18,
      scale: SIMD3<Float>(1.0, 0.55, 1.0),
      segments: 38,
      color: SIMD4<Float>(0.78, 0.66, 0.44, 0.7),
      tag: 0.0,
      vertices: &vertices,
      indices: &indices)

    // 2. Stepped lower & upper mossy planetoid turf terraces (38/32-segment silky curves!)
    let lowerTurf: SIMD4<Float>
    let upperTurf: SIMD4<Float>
    switch islet.kind {
    case 1:  // Autumnbreeze golden meadow
      lowerTurf = SIMD4<Float>(0.62, 0.48, 0.16, 0.65)
      upperTurf = SIMD4<Float>(0.80, 0.64, 0.22, 0.65)
    case 2:  // Ashen Ore / Reef sapphire-slate dome
      lowerTurf = SIMD4<Float>(0.16, 0.28, 0.44, 0.65)
      upperTurf = SIMD4<Float>(0.24, 0.40, 0.58, 0.65)
    case 3:  // Twin Beach coral-turquoise cove
      lowerTurf = SIMD4<Float>(0.16, 0.48, 0.40, 0.65)
      upperTurf = SIMD4<Float>(0.24, 0.62, 0.50, 0.65)
    case 5:  // Flower Garden lush emerald
      lowerTurf = SIMD4<Float>(0.14, 0.46, 0.30, 0.65)
      upperTurf = SIMD4<Float>(0.22, 0.60, 0.38, 0.65)
    default:  // Lush Hexia star-meadow
      lowerTurf = SIMD4<Float>(0.13, 0.44, 0.34, 0.65)
      upperTurf = SIMD4<Float>(0.20, 0.56, 0.42, 0.65)
    }

    appendSphere(
      center: SIMD3<Float>(cx, -r * 0.14, cz),
      radius: r * 0.96,
      scale: SIMD3<Float>(1.0, 0.52, 1.0),
      segments: 38,
      color: lowerTurf,
      tag: 0.0,
      vertices: &vertices,
      indices: &indices)

    let knollAngle = Float(islet.index) * 1.15
    let kx = cx + cos(knollAngle) * (r * 0.16)
    let kz = cz + sin(knollAngle) * (r * 0.16)
    appendSphere(
      center: SIMD3<Float>(kx, r * 0.12, kz),
      radius: r * 0.66,
      scale: SIMD3<Float>(1.0, 0.54, 1.0),
      segments: 32,
      color: upperTurf,
      tag: 0.0,
      vertices: &vertices,
      indices: &indices)

    // Exact 3D ellipsoid terrain surface height at any (px, pz) on the islet!
    // Guarantees zero floating trunks and zero underwater trees anywhere on the slope.
    func islandSurfaceY(_ px: Float, _ pz: Float) -> Float {
      let rReef = r * 1.18
      let dReefSq = ((px - cx) * (px - cx) + (pz - cz) * (pz - cz)) / max(rReef * rReef, 1e-4)
      let yReef = dReefSq < 1.0 ? (-r * 0.50 + rReef * 0.55 * sqrt(1.0 - dReefSq)) : -1.0

      let rLow = r * 0.96
      let dLowSq = ((px - cx) * (px - cx) + (pz - cz) * (pz - cz)) / max(rLow * rLow, 1e-4)
      let yLow = dLowSq < 1.0 ? (-r * 0.14 + rLow * 0.52 * sqrt(1.0 - dLowSq)) : yReef

      let rUp = r * 0.66
      let dUpSq = ((px - kx) * (px - kx) + (pz - kz) * (pz - kz)) / max(rUp * rUp, 1e-4)
      let yUp = dUpSq < 1.0 ? (r * 0.12 + rUp * 0.54 * sqrt(1.0 - dUpSq)) : -99.0

      return max(max(yReef, yLow), yUp)
    }

    // Sculpted coastal rock clusters nestled naturally into the sandy beach apron
    for b in 0..<5 {
      let bAng = Float(b) * 1.28 + Float(islet.index) * 0.7
      let bx = cx + cos(bAng) * (r * 0.89)
      let bz = cz + sin(bAng) * (r * 0.89)
      let by = islandSurfaceY(bx, bz) - 0.10
      let mainR: Float = 0.62 + Float(b % 3) * 0.20
      appendSphere(
        center: SIMD3<Float>(bx, by, bz),
        radius: mainR,
        scale: SIMD3<Float>(1.18, 0.72, 0.96),
        segments: 16,
        color: SIMD4<Float>(0.36, 0.40, 0.48, 0.8),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
      appendSphere(
        center: SIMD3<Float>(bx - sin(bAng) * mainR * 0.75, by - 0.08, bz + cos(bAng) * mainR * 0.75),
        radius: mainR * 0.58,
        scale: SIMD3<Float>(1.1, 0.65, 1.0),
        segments: 14,
        color: SIMD4<Float>(0.42, 0.45, 0.52, 0.8),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
    }

    // Handcrafted 6-plank slatted wooden landing pier + 4 corner pilings + Star-Anchor lantern
    let toOrigin = simd_normalize(SIMD2<Float>(-cx, -cz))
    let dockYaw = atan2(-toOrigin.x, -toOrigin.y)
    let dockPos = SIMD3<Float>(
      cx + toOrigin.x * (r * 1.03),
      0.28,
      cz + toOrigin.y * (r * 1.03))
    for plank in 0..<6 {
      let along = -1.25 + Float(plank) * 0.50
      let shade: Float = (plank % 2 == 0) ? 1.0 : 0.90
      appendBox(
        center: dockPos + SIMD3<Float>(toOrigin.x * along, 0.0, toOrigin.y * along),
        size: SIMD3<Float>(1.95, 0.15, 0.42),
        yaw: dockYaw,
        color: SIMD4<Float>(0.54 * shade, 0.33 * shade, 0.17 * shade, 0.7),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
    }
    for along in [-1.10 as Float, 1.18] {
      for side in [-0.82 as Float, 0.82] {
        let perp = SIMD2<Float>(-toOrigin.y, toOrigin.x) * side
        appendCylinder(
          base: dockPos + SIMD3<Float>(perp.x + toOrigin.x * along, -0.72, perp.y + toOrigin.y * along),
          height: (along > 0 && side > 0) ? 1.62 : 1.32,
          radiusBottom: 0.13,
          radiusTop: 0.12,
          segments: 10,
          color: SIMD4<Float>(0.38, 0.23, 0.12, 0.8),
          tag: 0.0,
          vertices: &vertices,
          indices: &indices)
      }
    }
    appendSolidPlumpStar(
      center: dockPos + SIMD3<Float>(toOrigin.x * 1.18 - toOrigin.y * 0.82, 1.16, toOrigin.y * 1.18 + toOrigin.x * 0.82),
      scale: 0.30,
      yaw: dockYaw,
      pitch: 1.48,
      roll: 0.0,
      color: SIMD4<Float>(0.42, 0.98, 0.88, 1.0),
      tag: 4.0,
      vertices: &vertices,
      indices: &indices)

    // 3. Detailed Storybook Landmarks per Islet Biome (planted flush on true 3D surface!)
    switch islet.kind {
    case 0:
      // Lush Star-Orchard Islet (multi-puff billowing trees + glowing star-fruits + bushes)
      for i in 0..<4 {
        let ang = Float(i) * 1.62 + Float(islet.index)
        let dist = r * (i == 0 ? 0.12 : 0.36)
        let tx = kx + cos(ang) * dist
        let tz = kz + sin(ang) * dist
        let ty = islandSurfaceY(tx, tz) - 0.36
        appendMultiPuffTree(
          base: SIMD3<Float>(tx, ty, tz),
          height: 3.55 + Float(i % 2) * 0.55,
          canopyColor: SIMD4<Float>(0.18, 0.62, 0.36, 0.6),
          hasFruits: true,
          vertices: &vertices,
          indices: &indices)
      }

    case 1:
      // Golden Ginkgo + Storybook Stone-and-Timber Windmill Islet
      for i in 0..<3 {
        let ang = Float(i) * 2.1 + 0.6
        let tx = cx + cos(ang) * (r * 0.40)
        let tz = cz + sin(ang) * (r * 0.40)
        let ty = islandSurfaceY(tx, tz) - 0.36
        appendMultiPuffTree(
          base: SIMD3<Float>(tx, ty, tz),
          height: 3.45,
          canopyColor: SIMD4<Float>(0.94, 0.70, 0.16, 0.55),
          hasFruits: false,
          vertices: &vertices,
          indices: &indices)
      }
      let towerGroundY = islandSurfaceY(kx, kz) - 0.32
      let towerBase = SIMD3<Float>(kx, towerGroundY, kz)
      appendCylinder(
        base: towerBase,
        height: 1.15,
        radiusBottom: 1.62,
        radiusTop: 1.48,
        segments: 22,
        color: SIMD4<Float>(0.46, 0.44, 0.48, 0.8),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
      appendCylinder(
        base: towerBase + SIMD3<Float>(0, 1.12, 0),
        height: 3.6,
        radiusBottom: 1.44,
        radiusTop: 0.98,
        segments: 22,
        color: SIMD4<Float>(0.94, 0.89, 0.78, 0.7),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
      appendCylinder(
        base: towerBase + SIMD3<Float>(0, 4.68, 0),
        height: 1.75,
        radiusBottom: 1.22,
        radiusTop: 0.05,
        segments: 22,
        color: SIMD4<Float>(0.72, 0.30, 0.20, 0.7),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
      appendBox(
        center: towerBase + SIMD3<Float>(toOrigin.x * 1.26, 2.42, toOrigin.y * 1.26),
        size: SIMD3<Float>(0.55, 0.72, 0.22),
        yaw: dockYaw,
        color: SIMD4<Float>(1.15, 0.86, 0.36, 1.0),
        tag: 4.0,
        vertices: &vertices,
        indices: &indices)
      let hubPos = towerBase + SIMD3<Float>(toOrigin.x * 1.15, 4.18, toOrigin.y * 1.15)
      appendSphere(
        center: hubPos,
        radius: 0.28,
        scale: SIMD3<Float>(1, 1, 1),
        segments: 12,
        color: SIMD4<Float>(0.42, 0.25, 0.14, 0.7),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
      for b in 0..<4 {
        let bAngle = Float(b) * (Float.pi * 0.5) + 0.38
        let right2D = SIMD2<Float>(-toOrigin.y, toOrigin.x)
        let bladeOffsetX = cos(bAngle) * 1.55
        let bladeOffsetY = sin(bAngle) * 1.55
        let worldCenter =
          hubPos
          + SIMD3<Float>(right2D.x * bladeOffsetX, bladeOffsetY, right2D.y * bladeOffsetX)
        appendBox(
          center: worldCenter,
          size: SIMD3<Float>(
            abs(cos(bAngle)) > 0.5 ? 2.6 : 0.58,
            abs(sin(bAngle)) > 0.5 ? 2.6 : 0.58,
            0.09),
          yaw: dockYaw,
          color: SIMD4<Float>(0.96, 0.90, 0.76, 0.6),
          tag: 0.0,
          vertices: &vertices,
          indices: &indices)
      }

    case 2:
      // Ashen Ore / Reef Crystal Islet
      let crystalColors: [SIMD4<Float>] = [
        SIMD4<Float>(1.05, 0.52, 0.78, 1.0),
        SIMD4<Float>(0.36, 0.92, 1.05, 1.0),
        SIMD4<Float>(1.10, 0.86, 0.32, 1.0),
      ]
      for i in 0..<7 {
        let ang = Float(i) * 0.92 + Float(islet.index) * 0.4
        let dist = (i == 0) ? 0.0 : r * (0.22 + Float(i % 2) * 0.16)
        let h: Float = (i == 0) ? 4.4 : 2.2 + Float(i % 3) * 0.75
        let px = kx + cos(ang) * dist
        let pz = kz + sin(ang) * dist
        let baseP = SIMD3<Float>(px, islandSurfaceY(px, pz) - 0.30, pz)
        appendCylinder(
          base: baseP,
          height: h * 0.72,
          radiusBottom: (i == 0) ? 0.92 : 0.54,
          radiusTop: (i == 0) ? 0.76 : 0.44,
          segments: 6,
          color: crystalColors[i % crystalColors.count],
          tag: 5.0,
          vertices: &vertices,
          indices: &indices)
        appendCylinder(
          base: baseP + SIMD3<Float>(0, h * 0.72, 0),
          height: h * 0.34,
          radiusBottom: (i == 0) ? 0.76 : 0.44,
          radiusTop: 0.03,
          segments: 6,
          color: crystalColors[i % crystalColors.count],
          tag: 5.0,
          vertices: &vertices,
          indices: &indices)
      }

    case 3:
      // Twin Beach Sakura-Plum & Star-Monument Islet
      for i in 0..<2 {
        let side: Float = i == 0 ? -1.8 : 1.9
        let tx = kx + side
        let tz = kz - 0.8 * Float(i)
        appendMultiPuffTree(
          base: SIMD3<Float>(tx, islandSurfaceY(tx, tz) - 0.22, tz),
          height: 3.3,
          canopyColor: SIMD4<Float>(0.95, 0.54, 0.72, 0.6),
          hasFruits: false,
          vertices: &vertices,
          indices: &indices)
      }
      let starX = kx + 0.4
      let starZ = kz + 1.4
      appendSolidPlumpStar(
        center: SIMD3<Float>(starX, islandSurfaceY(starX, starZ) + 1.15, starZ),
        scale: 1.45,
        yaw: dockYaw,
        pitch: 1.46,
        roll: 0.12,
        color: SIMD4<Float>(1.15, 0.78, 0.32, 1.0),
        tag: 4.0,
        vertices: &vertices,
        indices: &indices)

    case 4:
      // Night Bamboo & Glowing Stone-Lantern Grove Islet
      for i in 0..<11 {
        let ang = Float(i) * 0.61
        let dist = r * (0.14 + 0.30 * Float(i % 3) * 0.5)
        let bx = kx + cos(ang) * dist
        let bz = kz + sin(ang) * dist
        let by = islandSurfaceY(bx, bz) - 0.22
        let bh: Float = 3.6 + Float(i % 3) * 1.0
        for seg in 0..<3 {
          let segH = bh / 3.0
          appendCylinder(
            base: SIMD3<Float>(bx, by + Float(seg) * segH, bz),
            height: segH * 0.94,
            radiusBottom: 0.17 - Float(seg) * 0.02,
            radiusTop: 0.16 - Float(seg) * 0.02,
            segments: 10,
            color: SIMD4<Float>(0.18, 0.72, 0.42, 0.6),
            tag: 0.0,
            vertices: &vertices,
            indices: &indices)
        }
        for leaf in 0..<3 {
          let la = ang + Float(leaf) * 2.1
          appendSphere(
            center: SIMD3<Float>(bx + cos(la) * 0.45, by + bh - 0.10 - Float(leaf) * 0.35, bz + sin(la) * 0.45),
            radius: 0.78,
            scale: SIMD3<Float>(1.3, 0.48, 0.9),
            segments: 14,
            color: SIMD4<Float>(0.24, 0.82, 0.52, 0.6),
            tag: 0.0,
            vertices: &vertices,
            indices: &indices)
        }
      }

    case 5:
      // Sculpted 5-Petal Starsea Flower Garden Islet
      let bloomPalette: [SIMD4<Float>] = [
        SIMD4<Float>(1.04, 0.62, 0.84, 0.9),
        SIMD4<Float>(0.42, 0.94, 0.86, 0.9),
        SIMD4<Float>(1.06, 0.88, 0.44, 0.9),
      ]
      let treeX = kx - 1.6
      let treeZ = kz - 1.4
      appendMultiPuffTree(
        base: SIMD3<Float>(treeX, islandSurfaceY(treeX, treeZ) - 0.22, treeZ),
        height: 3.4,
        canopyColor: SIMD4<Float>(0.20, 0.64, 0.38, 0.6),
        hasFruits: false,
        vertices: &vertices,
        indices: &indices)
      for i in 0..<7 {
        let ang = Float(i) * 0.90
        let dist = (i == 0) ? 0.5 : r * 0.38
        let fx = kx + cos(ang) * dist
        let fz = kz + sin(ang) * dist
        let fh: Float = 1.45 + Float(i % 3) * 0.35
        appendSculptedFlower(
          base: SIMD3<Float>(fx, islandSurfaceY(fx, fz) - 0.18, fz),
          height: fh,
          petalColor: bloomPalette[i % bloomPalette.count],
          vertices: &vertices,
          indices: &indices)
      }

    default:
      // Cozy Storybook Blue-Roofed Timber Cabin Islet ("湖岸小屋之屿")
      let cabinGroundY = islandSurfaceY(kx, kz) - 0.25
      let houseBase = SIMD3<Float>(kx, cabinGroundY + 1.05, kz)
      appendBox(
        center: houseBase,
        size: SIMD3<Float>(3.5, 2.3, 3.1),
        yaw: dockYaw,
        color: SIMD4<Float>(0.94, 0.89, 0.78, 0.7),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
      appendCylinder(
        base: SIMD3<Float>(kx, cabinGroundY + 2.20, kz),
        height: 2.1,
        radiusBottom: 2.85,
        radiusTop: 0.10,
        segments: 4,
        color: SIMD4<Float>(0.18, 0.44, 0.82, 0.65),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
      appendBox(
        center: houseBase + SIMD3<Float>(-toOrigin.y * 1.1, 1.9, toOrigin.x * 1.1),
        size: SIMD3<Float>(0.55, 1.4, 0.55),
        yaw: dockYaw,
        color: SIMD4<Float>(0.48, 0.44, 0.46, 0.8),
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
      appendBox(
        center: houseBase + SIMD3<Float>(toOrigin.x * 1.56, 0.1, toOrigin.y * 1.56),
        size: SIMD3<Float>(0.95, 0.88, 0.20),
        yaw: dockYaw,
        color: SIMD4<Float>(1.18, 0.86, 0.36, 1.0),
        tag: 4.0,
        vertices: &vertices,
        indices: &indices)
      let tx = kx - toOrigin.y * 3.1
      let tz = kz + toOrigin.x * 3.1
      appendMultiPuffTree(
        base: SIMD3<Float>(tx, islandSurfaceY(tx, tz) - 0.22, tz),
        height: 3.6,
        canopyColor: SIMD4<Float>(0.20, 0.66, 0.42, 0.6),
        hasFruits: true,
        vertices: &vertices,
        indices: &indices)
    }
  }

  // MARK: - Handcrafted Storybook Wooden Boat & Maritime Star-Lantern ("星海小木船")

  private static func makePlayerBoatMesh() -> StarseaRawMesh<StarseaSceneVertex> {
    var vertices: [StarseaSceneVertex] = []
    var indices: [UInt32] = []

    let zStations = 36
    let profilePoints = 18
    let bowZ: Float = -2.18
    let sternZ: Float = 1.78

    func hullHalfBeam(_ u: Float) -> Float {
      if u < 0.56 {
        let t = u / 0.56
        return 0.86 * pow(sin(t * Float.pi * 0.5), 0.70)
      } else {
        let t = (u - 0.56) / 0.44
        return 0.86 * (1.0 - 0.34 * t * t)
      }
    }

    func hullSheerY(_ u: Float) -> Float {
      let bowLift = pow(max(1.0 - u * 1.45, 0.0), 2.0) * 0.36
      let sternLift = pow(max((u - 0.5) * 2.0, 0.0), 2.0) * 0.15
      return 0.46 + bowLift + sternLift
    }

    func hullKeelY(_ u: Float) -> Float {
      let bowRocker = pow(max(1.0 - u * 2.2, 0.0), 2.0) * 0.25
      return -0.29 + bowRocker
    }

    // 1. Smooth double-sided clinker wooden hull shell
    for sidePass in 0..<2 {
      let isInner = (sidePass == 1)
      let thicknessInset: Float = isInner ? 0.055 : 0.0
      let baseIndex = UInt32(vertices.count)

      for iz in 0...zStations {
        let u = Float(iz) / Float(zStations)
        let z = bowZ + (sternZ - bowZ) * u
        let halfW = max(hullHalfBeam(u) - thicknessInset * min(u * 3.8, 1.0), 0.0)
        let sheerY = hullSheerY(u) - (isInner ? 0.02 : 0.0)
        let keelY = hullKeelY(u) + (isInner ? 0.05 : 0.0)

        for ip in 0...profilePoints {
          let s = (Float(ip) / Float(profilePoints)) * 2.0 - 1.0
          let absS = abs(s)
          let x = sin(s * Float.pi * 0.5) * halfW
          // Subtle clinker lapstrake step along plank strakes
          let clinkerRipple = sin(absS * Float.pi * 5.0) * 0.008
          let y = keelY + (sheerY - keelY) * pow(absS, 1.55) + clinkerRipple

          var n = SIMD3<Float>(
            sin(s * Float.pi * 0.5),
            -0.55 * (1.0 - absS),
            (u < 0.18) ? -0.35 : 0.0)
          if simd_length_squared(n) < 1e-6 { n = SIMD3<Float>(0, 1, 0) }
          n = simd_normalize(isInner ? -n : n)

          let plankBand = Int((absS * 5.0).rounded(.down))
          let strakeShade: Float = (plankBand % 2 == 0) ? 1.0 : 0.90

          let col: SIMD4<Float>
          if absS > 0.87 {
            // Rich walnut-mahogany gunwale trim
            col = SIMD4<Float>(0.54, 0.30, 0.15, 0.6)
          } else if isInner {
            col = SIMD4<Float>(0.76 * strakeShade, 0.51 * strakeShade, 0.28 * strakeShade, 0.7)
          } else {
            col =
              absS > 0.68
              ? SIMD4<Float>(0.88 * strakeShade, 0.75 * strakeShade, 0.52 * strakeShade, 0.6)
              : SIMD4<Float>(0.10 * strakeShade, 0.36 * strakeShade, 0.36 * strakeShade, 0.55)
          }

          vertices.append(
            StarseaSceneVertex(
              positionAndTag: SIMD4<Float>(x, y, z, 1.0),
              normalAndParam: SIMD4<Float>(n.x, n.y, n.z, 0.0),
              color: col))
        }
      }

      let rowStride = UInt32(profilePoints + 1)
      for iz in 0..<UInt32(zStations) {
        for ip in 0..<UInt32(profilePoints) {
          let a = baseIndex + iz * rowStride + ip
          let b = a + 1
          let c = a + rowStride
          let d = c + 1
          if isInner {
            indices.append(contentsOf: [a, b, c, b, d, c])
          } else {
            indices.append(contentsOf: [a, c, b, b, c, d])
          }
        }
      }
    }

    // 1b. Continuous Curved Mahogany Gunwale Trim Rails capping port & starboard hull rims!
    for sideSign in [-1.0 as Float, 1.0] {
      var railPts: [SIMD3<Float>] = []
      railPts.reserveCapacity(zStations + 1)
      for iz in 0...zStations {
        let u = Float(iz) / Float(zStations)
        let z = bowZ + (sternZ - bowZ) * u
        let x = sideSign * max(hullHalfBeam(u) - 0.022, 0.0)
        let y = hullSheerY(u)
        railPts.append(SIMD3<Float>(x, y, z))
      }
      appendCurvedTube(
        points: railPts,
        radiusStart: 0.030,
        radiusEnd: 0.036,
        radialSegments: 8,
        color: SIMD4<Float>(0.48, 0.26, 0.13, 0.65),
        tag: 1.0,
        vertices: &vertices,
        indices: &indices)
    }

    // 2. Smoothly Curved U-Shaped Oak Interior Hull Ribs hugging the inner planking!
    for ribIdx in 0..<7 {
      let u = 0.18 + Float(ribIdx) * 0.11
      let z = bowZ + (sternZ - bowZ) * u
      let halfW = max(hullHalfBeam(u) - 0.052, 0.1)
      let sheerY = hullSheerY(u) - 0.025
      let keelY = hullKeelY(u) + 0.048
      var ribPts: [SIMD3<Float>] = []
      let ribSteps = 14
      for step in 0...ribSteps {
        let s = -0.94 + (Float(step) / Float(ribSteps)) * 1.88
        let x = sin(s * Float.pi * 0.5) * halfW
        let y = keelY + (sheerY - keelY) * pow(abs(s), 1.55)
        ribPts.append(SIMD3<Float>(x, y, z))
      }
      appendCurvedTube(
        points: ribPts,
        radiusStart: 0.022,
        radiusEnd: 0.022,
        radialSegments: 6,
        color: SIMD4<Float>(0.48, 0.27, 0.14, 0.7),
        tag: 1.0,
        vertices: &vertices,
        indices: &indices)
    }

    // 3. Individual slatted floorboards inside hull
    for slat in -2...2 {
      let sx = Float(slat) * 0.18
      appendBox(
        center: SIMD3<Float>(sx, -0.17, -0.06),
        size: SIMD3<Float>(0.14, 0.04, 2.65),
        yaw: 0,
        color: SIMD4<Float>(0.66, 0.43, 0.22, 0.7),
        tag: 1.0,
        vertices: &vertices,
        indices: &indices)
    }

    // 4. Flush Continuous Curved Foredeck (12 overlapping strips following the bow sheer — zero gaps!)
    let deckStrips = 12
    for strip in 0..<deckStrips {
      let u0 = 0.015 + (Float(strip) / Float(deckStrips)) * 0.165
      let u1 = 0.015 + (Float(strip + 1) / Float(deckStrips)) * 0.165
      let um = (u0 + u1) * 0.5
      let dz = bowZ + (sternZ - bowZ) * um
      let dw = max(hullHalfBeam(um) * 1.92, 0.10)
      let dy = hullSheerY(um) - 0.028
      let stripShade: Float = (strip % 2 == 0) ? 1.0 : 0.94
      appendBox(
        center: SIMD3<Float>(0, dy, dz),
        size: SIMD3<Float>(dw, 0.042, ((sternZ - bowZ) * 0.165 / Float(deckStrips)) * 1.35),
        yaw: 0,
        color: SIMD4<Float>(0.64 * stripShade, 0.39 * stripShade, 0.20 * stripShade, 0.65),
        tag: 1.0,
        vertices: &vertices,
        indices: &indices)
    }

    // Three wooden thwarts (benches) + stern transom
    for (bz, bw, by) in [
      (-0.74 as Float, 1.30 as Float, 0.22 as Float),
      (0.36, 1.44, 0.20),
      (1.30, 1.18, 0.24),
    ] {
      appendBox(
        center: SIMD3<Float>(0, by, bz),
        size: SIMD3<Float>(bw, 0.065, 0.34),
        yaw: 0,
        color: SIMD4<Float>(0.72, 0.45, 0.22, 0.65),
        tag: 1.0,
        vertices: &vertices,
        indices: &indices)
    }
    appendBox(
      center: SIMD3<Float>(0, 0.21, 1.75),
      size: SIMD3<Float>(1.06, 0.64, 0.10),
      yaw: 0,
      color: SIMD4<Float>(0.56, 0.33, 0.16, 0.7),
      tag: 1.0,
      vertices: &vertices,
      indices: &indices)

    // 5. Two stowed wooden oars resting along port & starboard inner sides
    for side in [-1.0 as Float, 1.0] {
      appendBox(
        center: SIMD3<Float>(side * 0.64, 0.34, 0.05),
        size: SIMD3<Float>(0.05, 0.05, 1.85),
        yaw: side * 0.05,
        color: SIMD4<Float>(0.76, 0.52, 0.28, 0.65),
        tag: 1.0,
        vertices: &vertices,
        indices: &indices)
      appendBox(
        center: SIMD3<Float>(side * 0.68, 0.34, 1.02),
        size: SIMD3<Float>(0.13, 0.025, 0.45),
        yaw: side * 0.05,
        color: SIMD4<Float>(0.82, 0.58, 0.32, 0.65),
        tag: 1.0,
        vertices: &vertices,
        indices: &indices)
    }

    // Elsasani's Cozy Travel Satchel + Rolled Starsea Chart on the front bench
    appendBox(
      center: SIMD3<Float>(-0.30, 0.33, -0.74),
      size: SIMD3<Float>(0.32, 0.18, 0.19),
      yaw: 0.18,
      color: SIMD4<Float>(0.90, 0.46, 0.60, 0.5),
      tag: 1.0,
      vertices: &vertices,
      indices: &indices)
    appendBox(
      center: SIMD3<Float>(-0.30, 0.43, -0.74),
      size: SIMD3<Float>(0.33, 0.04, 0.20),
      yaw: 0.18,
      color: SIMD4<Float>(0.96, 0.88, 0.76, 0.5),
      tag: 1.0,
      vertices: &vertices,
      indices: &indices)
    appendCylinder(
      base: SIMD3<Float>(0.16, 0.28, -0.72),
      height: 0.36,
      radiusBottom: 0.045,
      radiusTop: 0.045,
      segments: 10,
      color: SIMD4<Float>(0.94, 0.87, 0.70, 0.6),
      tag: 1.0,
      vertices: &vertices,
      indices: &indices)

    // 6. Graceful Smooth-Curved Bronze Bow Hook + Miniature Framed Maritime Star-Lantern
    // (Replaces the big flat 25-gon yellow cutout in IMG_0453.PNG with a true crafted lantern!)
    let bronzeCol = SIMD4<Float>(0.24, 0.17, 0.13, 0.7)
    let hookSteps = 12
    var hookPts: [SIMD3<Float>] = []
    hookPts.reserveCapacity(hookSteps + 1)
    let pA = SIMD3<Float>(0, 0.71, -2.05)
    let pB = SIMD3<Float>(0, 1.25, -2.16)
    let pC = SIMD3<Float>(0, 1.10, -2.31)
    for step in 0...hookSteps {
      let t = Float(step) / Float(hookSteps)
      let omt = 1.0 - t
      let pt = pA * (omt * omt) + pB * (2.0 * omt * t) + pC * (t * t)
      hookPts.append(pt)
    }
    appendCurvedTube(
      points: hookPts,
      radiusStart: 0.025,
      radiusEnd: 0.015,
      radialSegments: 10,
      color: bronzeCol,
      tag: 1.0,
      vertices: &vertices,
      indices: &indices)

    // Lantern top conical bronze cap + finial + bottom saucer + 4 slender cage ribs + high-res 3D star inside
    let lanternCenter = SIMD3<Float>(0, 0.94, -2.31)
    appendSphere(
      center: lanternCenter + SIMD3<Float>(0, 0.185, 0),
      radius: 0.022,
      scale: SIMD3<Float>(1, 1.15, 1),
      segments: 10,
      color: SIMD4<Float>(0.42, 0.30, 0.18, 0.6),
      tag: 1.0,
      vertices: &vertices,
      indices: &indices)
    appendCylinder(
      base: lanternCenter + SIMD3<Float>(0, 0.115, 0),
      height: 0.08,
      radiusBottom: 0.138,
      radiusTop: 0.025,
      segments: 14,
      color: bronzeCol,
      tag: 1.0,
      vertices: &vertices,
      indices: &indices)
    appendCylinder(
      base: lanternCenter + SIMD3<Float>(0, -0.135, 0),
      height: 0.036,
      radiusBottom: 0.092,
      radiusTop: 0.122,
      segments: 14,
      color: bronzeCol,
      tag: 1.0,
      vertices: &vertices,
      indices: &indices)
    for c in 0..<4 {
      let ang = Float(c) * (Float.pi * 0.5) + Float.pi * 0.25
      appendCylinder(
        base: lanternCenter + SIMD3<Float>(cos(ang) * 0.112, -0.115, sin(ang) * 0.112),
        height: 0.24,
        radiusBottom: 0.0085,
        radiusTop: 0.0085,
        segments: 6,
        color: bronzeCol,
        tag: 1.0,
        vertices: &vertices,
        indices: &indices)
    }
    // Crisp 60-sector 3D glowing 5-pointed golden star core suspended cleanly inside the bronze cage!
    appendSolidPlumpStar(
      center: lanternCenter,
      scale: 0.082,
      yaw: 0.0,
      pitch: 1.55,
      roll: 0.0,
      color: SIMD4<Float>(1.38, 0.96, 0.28, 1.0),
      tag: 1.5,
      vertices: &vertices,
      indices: &indices)

    // 7. Sleek Stern Tiller & Starlight Outboard Rudder (matching Petit Planet's stern motor!)
    appendCylinder(
      base: SIMD3<Float>(0, -0.05, 1.88),
      height: 0.62,
      radiusBottom: 0.045,
      radiusTop: 0.055,
      segments: 10,
      color: SIMD4<Float>(0.16, 0.26, 0.38, 0.6),
      tag: 1.0,
      vertices: &vertices,
      indices: &indices)
    appendBox(
      center: SIMD3<Float>(0, 0.56, 1.84),
      size: SIMD3<Float>(0.22, 0.16, 0.26),
      yaw: 0,
      color: SIMD4<Float>(0.18, 0.34, 0.46, 0.5),
      tag: 1.0,
      vertices: &vertices,
      indices: &indices)
    appendSphere(
      center: SIMD3<Float>(0, 0.56, 1.98),
      radius: 0.075,
      scale: SIMD3<Float>(1, 1, 1),
      segments: 10,
      color: SIMD4<Float>(0.38, 0.98, 0.88, 1.0),
      tag: 1.5,
      vertices: &vertices,
      indices: &indices)

    return StarseaRawMesh(vertices: vertices, indices: indices, label: "Starsea Cozy Wooden Boat")
  }

  // MARK: - 21,400 Multi-Scale 3D Floating Stars + Paired Optical Bloom Halos

  private static func makeStarAndGlowInstances() -> (
    highStars: [StarseaStarInstance],
    compactStars: [StarseaStarInstance],
    glows: [StarseaGlowInstance]
  ) {
    var rng = StarseaRNG(seed: 2026_1212)
    var highStars: [StarseaStarInstance] = []
    highStars.reserveCapacity(highDetailStarTarget)

    var compactStars: [StarseaStarInstance] = []
    compactStars.reserveCapacity(compactStarTarget)

    var glows: [StarseaGlowInstance] = []
    glows.reserveCapacity(3_200)

    let moonXZ = SIMD2<Float>(
      StarseaNavigationConfig.moonStopCenter.x,
      StarseaNavigationConfig.moonStopCenter.z)

    func pickStarColor(_ roll: Float) -> SIMD3<Float> {
      if roll < 0.52 {
        // Rich golden-honey / mango-amber starlight
        return SIMD3<Float>(1.24, 0.82, 0.18)
      } else if roll < 0.76 {
        // Sunny butter-gold starlight
        return SIMD3<Float>(1.26, 0.98, 0.32)
      } else if roll < 0.88 {
        // Luminous spring-emerald / mint-jade (signature Petit Planet green stars!)
        return SIMD3<Float>(0.26, 1.06, 0.58)
      } else if roll < 0.95 {
        // Glowing ice-aquamarine
        return SIMD3<Float>(0.26, 0.84, 1.16)
      } else {
        // Warm coral-peach / sakura-amber star
        return SIMD3<Float>(1.22, 0.58, 0.42)
      }
    }

    func keepsClearOfSolidCores(_ xz: SIMD2<Float>) -> Bool {
      let dMoon = simd_length(xz - (moonXZ + SIMD2<Float>(-4.8, 1.8)))
      if dMoon < 7.0 { return false }
      for islet in islets {
        if simd_length(xz - islet.centerXZ) < islet.radius * 1.06 {
          return false
        }
      }
      return true
    }

    // 0. Curated Special Blinking Spirit Stars ("漂流星" — 36 special characters across the sea,
    // NEVER spammed everywhere so encountering them near the prow & streams feels magical!)
    let spiritSpots: [SIMD2<Float>] = [
      SIMD2<Float>(-2.1, -6.4),
      SIMD2<Float>(2.5, -9.8),
      SIMD2<Float>(-3.6, -15.5),
      SIMD2<Float>(3.9, -21.0),
      SIMD2<Float>(-1.8, -27.5),
      SIMD2<Float>(5.2, -33.0),
    ]
    let spiritPalette: [SIMD3<Float>] = [
      SIMD3<Float>(1.22, 0.94, 0.34),
      SIMD3<Float>(0.40, 1.04, 0.72),
      SIMD3<Float>(1.18, 0.70, 0.42),
      SIMD3<Float>(0.46, 0.90, 1.12),
    ]
    for (idx, spot) in spiritSpots.enumerated() {
      let col = spiritPalette[idx % spiritPalette.count]
      let sc: Float = 0.27 + Float(idx % 3) * 0.035
      highStars.append(
        StarseaStarInstance(
          positionAndScale: SIMD4<Float>(spot.x, 0.14, spot.y, sc),
          colorAndKind: SIMD4<Float>(col.x, col.y, col.z, 1.0),
          animParams: SIMD4<Float>(Float(idx) * 0.83, 0.22, 3.6 + Float(idx % 4) * 0.55, 0.10)))
      glows.append(
        StarseaGlowInstance(
          positionAndSize: SIMD4<Float>(spot.x, 0.18, spot.y, sc * 3.4),
          colorAndMode: SIMD4<Float>(col.x, col.y, col.z, 0.0)))
    }
    // 24 more special Spirit Stars guarding the 12 Islet approaches (2 per islet)
    for (iIdx, islet) in islets.enumerated() {
      let toMoon = simd_normalize(moonXZ - islet.centerXZ)
      let perp = SIMD2<Float>(-toMoon.y, toMoon.x)
      for side in [-1.0 as Float, 1.0] {
        let spot = islet.centerXZ + toMoon * (islet.radius + 4.5) + perp * (side * 3.2)
        let col = spiritPalette[(iIdx + (side > 0 ? 1 : 0)) % spiritPalette.count]
        let sc = rng.range(0.26, 0.34)
        highStars.append(
          StarseaStarInstance(
            positionAndScale: SIMD4<Float>(spot.x, 0.15, spot.y, sc),
            colorAndKind: SIMD4<Float>(col.x, col.y, col.z, 1.0),
            animParams: SIMD4<Float>(rng.range(0, 6.28), 0.25, rng.range(3.5, 5.8), 0.12)))
        glows.append(
          StarseaGlowInstance(
            positionAndSize: SIMD4<Float>(spot.x, 0.18, spot.y, sc * 3.4),
            colorAndMode: SIMD4<Float>(col.x, col.y, col.z, 0.0)))
      }
    }

    func appendRegularStar(xz: SIMD2<Float>, isHighDetail: Bool, scaleRange: ClosedRange<Float>) {
      guard simd_length(xz) <= StarseaNavigationConfig.basinRadius + 15.0 else { return }
      guard keepsClearOfSolidCores(xz) else { return }

      let scale = rng.range(scaleRange.lowerBound, scaleRange.upperBound)
      let color = pickStarColor(rng.nextFloat())
      // Varied 3D tumble tilt (`0.22 .. 0.98 rad` = `12° .. 56°`) + occasional hovering leapers!
      let isLeaper = rng.nextFloat() < 0.06
      let floatY: Float = isLeaper ? rng.range(0.16, 0.42) : rng.range(0.015, 0.075)
      let tiltAngle: Float = isLeaper ? rng.range(0.55, 1.15) : rng.range(0.20, 0.92)
      let phase = rng.range(0, Float.pi * 2.0)
      let spin = rng.range(-0.75, 0.75)
      let drift = rng.range(0.05, 0.22)

      let inst = StarseaStarInstance(
        positionAndScale: SIMD4<Float>(xz.x, floatY, xz.y, scale),
        colorAndKind: SIMD4<Float>(color.x, color.y, color.z, 0.0),
        animParams: SIMD4<Float>(phase, spin, tiltAngle, drift))

      if isHighDetail {
        highStars.append(inst)
        if glows.count < 2_650 && (isLeaper || scale > 0.16 || rng.nextFloat() < 0.48) {
          glows.append(
            StarseaGlowInstance(
              positionAndSize: SIMD4<Float>(xz.x, floatY + 0.03, xz.y, scale * 3.2),
              colorAndMode: SIMD4<Float>(color.x, color.y, color.z, 0.0)))
        }
      } else {
        compactStars.append(inst)
        if glows.count < 2_900 && scale > 0.105 && rng.nextFloat() < 0.09 {
          glows.append(
            StarseaGlowInstance(
              positionAndSize: SIMD4<Float>(xz.x, floatY + 0.02, xz.y, scale * 3.5),
              colorAndMode: SIMD4<Float>(color.x, color.y, color.z, 0.0)))
        }
      }
    }

    // 1. High-Detail 3D Stars (`3,400` total) concentrated along the starting voyage channel,
    // Moon Lagoon vortex, and primary star-streams so close/mid stars have 80-sector smoothness!
    var guardIter = 0
    while highStars.count < 1_750 && guardIter < 12_000 {
      guardIter += 1
      let spiralT = rng.nextFloat()
      let radius = 2.4 + 44.0 * pow(spiralT, 0.85)
      let angle = spiralT * 10.8 + Float(guardIter % 3) * (Float.pi * 2.0 / 3.0) + rng.range(-0.28, 0.28)
      let anchor = (guardIter % 3 == 0) ? SIMD2<Float>(0, -10) : moonXZ
      let xz = anchor + SIMD2<Float>(cos(angle), sin(angle)) * radius
        + SIMD2<Float>(rng.range(-2.6, 2.6), rng.range(-2.6, 2.6))
      appendRegularStar(xz: xz, isHighDetail: true, scaleRange: 0.11...0.24)
    }

    while highStars.count < highDetailStarTarget {
      let islet = islets[highStars.count % islets.count]
      let start = SIMD2<Float>(moonXZ.x * 0.5, moonXZ.y * 0.5)
      let end = islet.centerXZ
      let dir = simd_normalize(end - start)
      let perp = SIMD2<Float>(-dir.y, dir.x)
      let len = simd_length(end - start)
      let s = rng.nextFloat()
      let meander = sin(s * 3.1 * Float.pi + Float(islet.index)) * min(len * 0.10, 10.0)
      let offset = (rng.nextFloat() - 0.5) * rng.range(2.5, 8.5)
      let xz = start + dir * (s * len) + perp * (meander + offset)
      appendRegularStar(xz: xz, isHighDetail: true, scaleRange: 0.12...0.25)
    }

    // 2. Sparkling Star-Carpet 3D Stars (`18,000` instances) forming dense glowing galactic rivers!
    // 2a. Dense Moon Lagoon & Starting Channel Carpet (~5,800 stars)
    guardIter = 0
    while compactStars.count < 5_800 && guardIter < 30_000 {
      guardIter += 1
      let spiralT = rng.nextFloat()
      let radius = 2.8 + 48.0 * pow(spiralT, 0.78)
      let armAngle = spiralT * 12.5 + Float(guardIter % 4) * (Float.pi * 0.5)
      let jitterR = rng.range(-3.2, 3.2) * (0.4 + 0.8 * spiralT)
      let anchor = (guardIter % 4 == 0) ? SIMD2<Float>(0, -12) : moonXZ
      let xz = anchor + SIMD2<Float>(cos(armAngle), sin(armAngle)) * (radius + jitterR)
        + SIMD2<Float>(rng.range(-1.8, 1.8), rng.range(-1.8, 1.8))
      appendRegularStar(xz: xz, isHighDetail: false, scaleRange: 0.045...0.135)
    }

    // 2b. 12 Dense Winding Star-Stream Rivers ("星流银河航道", ~7,200 stars)
    for islet in islets {
      let start = SIMD2<Float>(moonXZ.x * 0.5, moonXZ.y * 0.5)
      let end = islet.centerXZ
      let dir = simd_normalize(end - start)
      let perp = SIMD2<Float>(-dir.y, dir.x)
      let len = simd_length(end - start)
      let freq = 2.6 + Float(islet.index % 3) * 0.45
      let phase = Float(islet.index) * 0.9

      for _ in 0..<600 {
        let s = rng.nextFloat()
        let meander = sin(s * freq * Float.pi + phase) * min(len * 0.11, 10.5)
        // Gaussian-like concentration along the core of each river
        let bell = (rng.nextFloat() + rng.nextFloat() - 1.0) * 7.5
        let xz = start + dir * (s * len) + perp * (meander + bell)
        appendRegularStar(xz: xz, isHighDetail: false, scaleRange: 0.048...0.14)
      }
    }

    // 2c. Islet Shore Shoals & Open-Sea Drifting Constellations (~5,000 stars to reach 18,000)
    for islet in islets {
      for _ in 0..<140 {
        let ang = rng.range(0, Float.pi * 2.0)
        let dist = islet.radius * rng.range(1.06, 1.95)
        let xz = islet.centerXZ + SIMD2<Float>(cos(ang), sin(ang)) * dist
        appendRegularStar(xz: xz, isHighDetail: false, scaleRange: 0.055...0.145)
      }
    }
    while compactStars.count < compactStarTarget {
      let r = StarseaNavigationConfig.basinRadius * sqrt(rng.nextFloat())
      let ang = rng.range(0, Float.pi * 2.0)
      let swirl = sin(r * 0.075 + ang * 3.0) * 6.5
      let xz = SIMD2<Float>(cos(ang) * r + swirl, sin(ang) * r - swirl * 0.6)
      appendRegularStar(xz: xz, isHighDetail: false, scaleRange: 0.042...0.125)
    }

    // 3. Giant Crescent Moon Golden Bloom Backdrop & Delicate Rising Lagoon Stardust
    glows.append(
      StarseaGlowInstance(
        positionAndSize: SIMD4<Float>(moonXZ.x - 2.5, 8.2, moonXZ.y + 0.5, 22.0),
        colorAndMode: SIMD4<Float>(1.05, 0.80, 0.28, 1.0)))

    for _ in 0..<180 {
      let ang = rng.range(0, Float.pi * 2.0)
      let rad = rng.range(5.5, 28.0)
      let y = rng.range(0.4, 15.0)
      let col = rng.nextFloat() < 0.72
        ? SIMD3<Float>(1.15, 0.92, 0.38)
        : SIMD3<Float>(0.34, 0.98, 0.80)
      glows.append(
        StarseaGlowInstance(
          positionAndSize: SIMD4<Float>(
            moonXZ.x + cos(ang) * rad,
            y,
            moonXZ.y + sin(ang) * rad,
            rng.range(0.12, 0.30)),
          colorAndMode: SIMD4<Float>(col.x, col.y, col.z, 2.0)))
    }

    return (highStars, compactStars, glows)
  }

  /// Pre-buckets all 21,400 stars and optical halos into the `32 × 32 = 1,024` fixed `16m × 16m`
  /// Quadtree parcels so each parcel has ready-to-stream Near 3D, Mid 3D+SDF, and Far Soft-Focus representations.
  private static func partitionIntoQuadtreeBuckets(
    highStars: [StarseaStarInstance],
    compactStars: [StarseaStarInstance],
    glows: [StarseaGlowInstance]
  ) -> (buckets: [StarseaTileBucket], globalLagoonGlows: [StarseaGlowInstance]) {
    var buckets = Array(repeating: StarseaTileBucket(), count: StarseaQuadtree.leafCount)
    var globalLagoonGlows: [StarseaGlowInstance] = []

    for star in highStars {
      let xz = SIMD2<Float>(star.positionAndScale.x, star.positionAndScale.z)
      let tileIdx = StarseaQuadtree.leafIndex(forXZ: xz)
      let scale = star.positionAndScale.w
      let isSpirit = star.colorAndKind.w > 0.5
      let col = SIMD3<Float>(star.colorAndKind.x, star.colorAndKind.y, star.colorAndKind.z)
      let phase = star.animParams.x

      if isSpirit || scale >= 0.188 {
        buckets[tileIdx].nearHigh3D.append(star)
      } else {
        buckets[tileIdx].nearCompact3D.append(star)
      }

      if isSpirit || scale >= 0.195 {
        buckets[tileIdx].midCompact3D.append(star)
      } else {
        buckets[tileIdx].midSoftSprites.append(
          StarseaSoftStarInstance(
            positionAndSize: SIMD4<Float>(xz.x, star.positionAndScale.y + 0.02, xz.y, scale * 1.26),
            colorAndPhase: SIMD4<Float>(col.x, col.y, col.z, phase)))
      }

      // In far soft-focus tiles, prominent stars become soft blurred 5-pointed star motes
      buckets[tileIdx].farSoftSprites.append(
        StarseaSoftStarInstance(
          positionAndSize: SIMD4<Float>(xz.x, star.positionAndScale.y + 0.03, xz.y, scale * 1.55),
          colorAndPhase: SIMD4<Float>(col.x, col.y, col.z, phase)))
    }

    for (idx, star) in compactStars.enumerated() {
      let xz = SIMD2<Float>(star.positionAndScale.x, star.positionAndScale.z)
      let tileIdx = StarseaQuadtree.leafIndex(forXZ: xz)
      let scale = star.positionAndScale.w
      let col = SIMD3<Float>(star.colorAndKind.x, star.colorAndKind.y, star.colorAndKind.z)
      let phase = star.animParams.x

      // 100% true watertight 3D stars in `.nearHigh` foreground parcels — zero flat 2D sprites near the boat!
      if scale >= 0.098 {
        buckets[tileIdx].nearCompact3D.append(star)
      } else {
        buckets[tileIdx].nearMicro3D.append(star)
      }

      if scale >= 0.140 {
        buckets[tileIdx].midCompact3D.append(star)
      } else {
        buckets[tileIdx].midSoftSprites.append(
          StarseaSoftStarInstance(
            positionAndSize: SIMD4<Float>(xz.x, star.positionAndScale.y + 0.015, xz.y, scale * 1.22),
            colorAndPhase: SIMD4<Float>(col.x, col.y, col.z, phase)))
      }

      // Consolidate 3->1 small carpet stars in far tiles into wide, dreamy, energy-conserving bokeh!
      if idx % 3 == 0 {
        buckets[tileIdx].farSoftSprites.append(
          StarseaSoftStarInstance(
            positionAndSize: SIMD4<Float>(xz.x, star.positionAndScale.y + 0.03, xz.y, scale * 2.55),
            colorAndPhase: SIMD4<Float>(col.x * 1.12, col.y * 1.12, col.z * 1.12, phase + 16.0)))
      }
    }

    for (gIdx, g) in glows.enumerated() {
      if g.colorAndMode.w > 0.5 {
        globalLagoonGlows.append(g)
      } else {
        let xz = SIMD2<Float>(g.positionAndSize.x, g.positionAndSize.z)
        let tileIdx = StarseaQuadtree.leafIndex(forXZ: xz)
        buckets[tileIdx].nearGlows.append(g)
        if gIdx % 3 == 0 {
          buckets[tileIdx].midGlows.append(g)
        }
      }
    }

    return (buckets, globalLagoonGlows)
  }

  // MARK: - 48 Handcrafted Floating Sea Curios ("精致星海漂浮小物" — Zero Debug Cubes!)

  private static func makeToyGroups() -> [StarseaRawToyGroup] {
    let curioMeshes: [StarseaRawMesh<StarseaToyVertex>] = [
      makeToyStarLanternBuoyMesh(),
      makeToyStarDuckMesh(),
      makeToyOrigamiBoatMesh(),
      makeToyStarBottleMesh(),
    ]

    var rng = StarseaRNG(seed: 91_204)
    let moonXZ = SIMD2<Float>(
      StarseaNavigationConfig.moonStopCenter.x,
      StarseaNavigationConfig.moonStopCenter.z)

    let curatedNearSpots: [SIMD2<Float>] = [
      SIMD2<Float>(-4.2, -10.5),
      SIMD2<Float>(4.6, -13.8),
      SIMD2<Float>(-5.8, -21.5),
      SIMD2<Float>(5.4, -26.0),
    ]

    var groups: [StarseaRawToyGroup] = []
    for (kindIdx, mesh) in curioMeshes.enumerated() {
      var instances: [StarseaToyInstance] = []
      var tileIndices: [Int] = []
      instances.reserveCapacity(12)
      tileIndices.reserveCapacity(12)

      let nearSpot = curatedNearSpots[kindIdx % curatedNearSpots.count]
      instances.append(
        StarseaToyInstance(
          positionAndScale: SIMD4<Float>(nearSpot.x, 0.02, nearSpot.y, rng.range(0.76, 0.96)),
          yawAndPhase: SIMD4<Float>(
            rng.range(0, Float.pi * 2.0),
            rng.range(0, Float.pi * 2.0),
            rng.range(0.4, 1.0),
            Float(kindIdx))))
      tileIndices.append(StarseaQuadtree.leafIndex(forXZ: nearSpot))

      while instances.count < 12 {
        let islet = islets[(instances.count + kindIdx * 3) % islets.count]
        let t = rng.range(0.22, 0.84)
        let base = moonXZ * (1.0 - t) + islet.centerXZ * t
        let xz = base + SIMD2<Float>(rng.range(-9, 9), rng.range(-9, 9))
        if simd_length(xz - islet.centerXZ) < islet.radius + 2.5 { continue }
        if simd_length(xz - moonXZ) < 9.5 { continue }
        instances.append(
          StarseaToyInstance(
            positionAndScale: SIMD4<Float>(xz.x, 0.02, xz.y, rng.range(0.75, 1.05)),
            yawAndPhase: SIMD4<Float>(
              rng.range(0, Float.pi * 2.0),
              rng.range(0, Float.pi * 2.0),
              rng.range(0.35, 1.05),
              Float(kindIdx))))
        tileIndices.append(StarseaQuadtree.leafIndex(forXZ: xz))
      }

      groups.append(StarseaRawToyGroup(mesh: mesh, instances: instances, tileIndices: tileIndices))
    }

    return groups
  }

  /// Curio 0: Maritime Wooden-Float Star-Lantern Buoy ("星光木圈浮标灯")
  private static func makeToyStarLanternBuoyMesh() -> StarseaRawMesh<StarseaToyVertex> {
    var v: [StarseaToyVertex] = []
    var idx: [UInt32] = []
    let woodFloat = SIMD4<Float>(0.58, 0.35, 0.18, 0.0)
    let creamBand = SIMD4<Float>(0.94, 0.86, 0.70, 0.05)
    let bronze = SIMD4<Float>(0.24, 0.18, 0.14, 0.0)

    appendToySphere(
      center: SIMD3<Float>(0, 0.06, 0),
      radius: 0.34,
      scale: SIMD3<Float>(1.0, 0.36, 1.0),
      segments: 18,
      color: woodFloat,
      vertices: &v, indices: &idx)
    appendToyCylinder(
      base: SIMD3<Float>(0, 0.08, 0),
      height: 0.07,
      rBottom: 0.27,
      rTop: 0.24,
      segments: 18,
      color: creamBand,
      vertices: &v, indices: &idx)
    for c in 0..<4 {
      let a = Float(c) * (Float.pi * 0.5)
      appendToyCylinder(
        base: SIMD3<Float>(cos(a) * 0.15, 0.14, sin(a) * 0.15),
        height: 0.32,
        rBottom: 0.014,
        rTop: 0.012,
        segments: 6,
        color: bronze,
        vertices: &v, indices: &idx)
    }
    appendToyCylinder(
      base: SIMD3<Float>(0, 0.45, 0),
      height: 0.12,
      rBottom: 0.19,
      rTop: 0.02,
      segments: 16,
      color: bronze,
      vertices: &v, indices: &idx)
    appendToyPlumpStar(
      center: SIMD3<Float>(0, 0.30, 0),
      scale: 0.15,
      pitch: 1.57,
      color: SIMD4<Float>(1.25, 0.95, 0.38, 1.0),
      vertices: &v, indices: &idx)
    return StarseaRawMesh(vertices: v, indices: idx, label: "Curio Star Buoy")
  }

  /// Curio 1: Smooth High-Segment Sailor Star-Duckling ("圆润星海水手小黄鸭")
  private static func makeToyStarDuckMesh() -> StarseaRawMesh<StarseaToyVertex> {
    var v: [StarseaToyVertex] = []
    var idx: [UInt32] = []
    let bodyYellow = SIMD4<Float>(1.0, 0.82, 0.20, 0.05)
    let wingYellow = SIMD4<Float>(0.96, 0.74, 0.15, 0.04)

    appendToySphere(
      center: SIMD3<Float>(0, 0.15, 0.03),
      radius: 0.34,
      scale: SIMD3<Float>(0.90, 0.70, 1.14),
      segments: 22,
      color: bodyYellow,
      vertices: &v, indices: &idx)
    // Upturned tail feather puff
    appendToySphere(
      center: SIMD3<Float>(0, 0.25, 0.34),
      radius: 0.12,
      scale: SIMD3<Float>(0.8, 0.85, 1.25),
      segments: 14,
      color: bodyYellow,
      vertices: &v, indices: &idx)
    // Sculpted side wings
    for signX in [-1.0 as Float, 1.0] {
      appendToySphere(
        center: SIMD3<Float>(signX * 0.27, 0.19, 0.04),
        radius: 0.16,
        scale: SIMD3<Float>(0.36, 0.65, 1.15),
        segments: 14,
        color: wingYellow,
        vertices: &v, indices: &idx)
    }
    // Smooth round head + coral bill + berry eyes + tiny blue sailor cap with star badge
    appendToySphere(
      center: SIMD3<Float>(0, 0.42, -0.17),
      radius: 0.22,
      scale: SIMD3<Float>(1.0, 0.96, 1.0),
      segments: 22,
      color: bodyYellow,
      vertices: &v, indices: &idx)
    appendToySphere(
      center: SIMD3<Float>(0, 0.39, -0.39),
      radius: 0.10,
      scale: SIMD3<Float>(1.15, 0.48, 1.22),
      segments: 14,
      color: SIMD4<Float>(1.0, 0.42, 0.14, 0.0),
      vertices: &v, indices: &idx)
    for signX in [-1.0 as Float, 1.0] {
      appendToySphere(
        center: SIMD3<Float>(signX * 0.15, 0.46, -0.31),
        radius: 0.036,
        scale: SIMD3<Float>(1, 1, 1),
        segments: 10,
        color: SIMD4<Float>(0.06, 0.03, 0.08, 0.0),
        vertices: &v, indices: &idx)
    }
    appendToySphere(
      center: SIMD3<Float>(0, 0.60, -0.15),
      radius: 0.13,
      scale: SIMD3<Float>(1.05, 0.46, 1.05),
      segments: 16,
      color: SIMD4<Float>(0.22, 0.52, 0.90, 0.08),
      vertices: &v, indices: &idx)
    appendToyPlumpStar(
      center: SIMD3<Float>(0, 0.64, -0.25),
      scale: 0.065,
      pitch: 1.4,
      color: SIMD4<Float>(1.20, 0.94, 0.38, 0.95),
      vertices: &v, indices: &idx)
    return StarseaRawMesh(vertices: v, indices: idx, label: "Curio Star Duck")
  }

  /// Curio 2: Folded Origami Wish-Boat Carrying a Glowing 3D Star ("折纸星珠许愿船")
  private static func makeToyOrigamiBoatMesh() -> StarseaRawMesh<StarseaToyVertex> {
    var v: [StarseaToyVertex] = []
    var idx: [UInt32] = []
    let paperCream = SIMD4<Float>(0.97, 0.95, 0.92, 0.10)
    let paperBlue = SIMD4<Float>(0.64, 0.82, 1.0, 0.14)

    func addTri(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ col: SIMD4<Float>) {
      var n = simd_cross(b - a, c - a)
      if simd_length_squared(n) < 1e-8 { n = SIMD3<Float>(0, 1, 0) }
      n = simd_normalize(n)
      let base = UInt32(v.count)
      for p in [a, b, c] {
        v.append(
          StarseaToyVertex(
            position: SIMD4<Float>(p.x, p.y, p.z, 1),
            normal: SIMD4<Float>(n.x, n.y, n.z, 0),
            colorAndGlow: col))
      }
      idx.append(contentsOf: [base, base + 1, base + 2, base, base + 2, base + 1])
    }

    let bow = SIMD3<Float>(0, 0.30, -0.58)
    let stern = SIMD3<Float>(0, 0.30, 0.58)
    let portMid = SIMD3<Float>(-0.27, 0.21, 0)
    let stbdMid = SIMD3<Float>(0.27, 0.21, 0)
    let keelF = SIMD3<Float>(0, 0.01, -0.32)
    let keelB = SIMD3<Float>(0, 0.01, 0.32)
    let sailPeak = SIMD3<Float>(0, 0.45, 0)
    let sailF = SIMD3<Float>(0, 0.12, -0.22)
    let sailB = SIMD3<Float>(0, 0.12, 0.22)
    let sailL = SIMD3<Float>(-0.13, 0.12, 0)
    let sailR = SIMD3<Float>(0.13, 0.12, 0)

    addTri(bow, keelF, portMid, paperCream)
    addTri(bow, stbdMid, keelF, paperCream)
    addTri(stern, portMid, keelB, paperCream)
    addTri(stern, keelB, stbdMid, paperCream)
    addTri(portMid, keelF, keelB, paperBlue)
    addTri(stbdMid, keelB, keelF, paperBlue)
    addTri(sailPeak, sailF, sailL, paperBlue)
    addTri(sailPeak, sailR, sailF, paperBlue)
    addTri(sailPeak, sailL, sailB, paperBlue)
    addTri(sailPeak, sailB, sailR, paperBlue)

    appendToyPlumpStar(
      center: SIMD3<Float>(0, 0.24, -0.22),
      scale: 0.095,
      pitch: 0.5,
      color: SIMD4<Float>(1.25, 0.94, 0.38, 1.0),
      vertices: &v, indices: &idx)

    return StarseaRawMesh(vertices: v, indices: idx, label: "Curio Origami Boat")
  }

  /// Curio 3: Tilted Sea-Glass Wish-Bottle with Inner 3D Star ("倾斜星光许愿漂流瓶")
  private static func makeToyStarBottleMesh() -> StarseaRawMesh<StarseaToyVertex> {
    var rawV: [StarseaToyVertex] = []
    var idx: [UInt32] = []

    appendToySphere(
      center: SIMD3<Float>(0, 0.08, 0),
      radius: 0.18,
      scale: SIMD3<Float>(1.0, 0.5, 1.0),
      segments: 18,
      color: SIMD4<Float>(0.36, 0.84, 0.96, 0.26),
      vertices: &rawV, indices: &idx)
    appendToyCylinder(
      base: SIMD3<Float>(0, 0.08, 0),
      height: 0.36,
      rBottom: 0.18,
      rTop: 0.17,
      segments: 18,
      color: SIMD4<Float>(0.42, 0.88, 0.98, 0.28),
      vertices: &rawV, indices: &idx)
    appendToySphere(
      center: SIMD3<Float>(0, 0.44, 0),
      radius: 0.17,
      scale: SIMD3<Float>(1.0, 0.65, 1.0),
      segments: 18,
      color: SIMD4<Float>(0.46, 0.90, 1.0, 0.28),
      vertices: &rawV, indices: &idx)
    appendToyCylinder(
      base: SIMD3<Float>(0, 0.52, 0),
      height: 0.14,
      rBottom: 0.078,
      rTop: 0.075,
      segments: 14,
      color: SIMD4<Float>(0.52, 0.92, 1.0, 0.25),
      vertices: &rawV, indices: &idx)
    appendToyCylinder(
      base: SIMD3<Float>(0, 0.64, 0),
      height: 0.09,
      rBottom: 0.068,
      rTop: 0.076,
      segments: 14,
      color: SIMD4<Float>(0.64, 0.40, 0.20, 0.0),
      vertices: &rawV, indices: &idx)
    appendToyPlumpStar(
      center: SIMD3<Float>(0, 0.26, 0),
      scale: 0.115,
      pitch: 1.35,
      color: SIMD4<Float>(1.30, 0.96, 0.40, 1.0),
      vertices: &rawV, indices: &idx)

    // Tilt bottle naturally at ~34 degrees so it bobs buoyantly in the waves!
    let tilt: Float = 0.60
    let ct = cos(tilt), st = sin(tilt)
    let tiltedV = rawV.map { vert -> StarseaToyVertex in
      let p = vert.position
      let y0 = p.y - 0.18
      let nx = vert.normal.x * ct + vert.normal.y * st
      let ny = -vert.normal.x * st + vert.normal.y * ct
      return StarseaToyVertex(
        position: SIMD4<Float>(p.x * ct + y0 * st, -p.x * st + y0 * ct + 0.12, p.z, 1),
        normal: SIMD4<Float>(nx, ny, vert.normal.z, 0),
        colorAndGlow: vert.colorAndGlow)
    }

    return StarseaRawMesh(vertices: tiltedV, indices: idx, label: "Curio Star Bottle")
  }

  // MARK: - Lush Organic Geometry Helpers

  private static func appendMultiPuffTree(
    base: SIMD3<Float>,
    height: Float,
    canopyColor: SIMD4<Float>,
    hasFruits: Bool,
    vertices: inout [StarseaSceneVertex],
    indices: inout [UInt32]
  ) {
    // Compact mossy root-flare collar hugging trunk base flush into sloped hillsides (zero overhang!)
    appendSphere(
      center: base + SIMD3<Float>(0, 0.24, 0),
      radius: 0.48,
      scale: SIMD3<Float>(1.0, 0.40, 1.0),
      segments: 14,
      color: SIMD4<Float>(canopyColor.x * 0.72, canopyColor.y * 0.78, canopyColor.z * 0.78, 0.75),
      tag: 0.0,
      vertices: &vertices,
      indices: &indices)

    // Smooth deep-rooted tapered trunk (16 segments -> zero polygonal edges or slope gaps!)
    appendCylinder(
      base: base,
      height: height * 0.58,
      radiusBottom: 0.38,
      radiusTop: 0.19,
      segments: 16,
      color: SIMD4<Float>(0.42, 0.25, 0.14, 0.75),
      tag: 0.0,
      vertices: &vertices,
      indices: &indices)

    let crownCenter = base + SIMD3<Float>(0, height * 0.58, 0)
    let rMain = height * 0.34
    let darkFoliage = SIMD4<Float>(
      canopyColor.x * 0.78, canopyColor.y * 0.82, canopyColor.z * 0.84, canopyColor.w)
    let brightFoliage = SIMD4<Float>(
      min(canopyColor.x * 1.16, 1.05), min(canopyColor.y * 1.14, 1.05),
      min(canopyColor.z * 1.10, 1.05), canopyColor.w)

    // High-smoothness (18/20-segment) billowing foliage puffs
    for k in 0..<5 {
      let ang = Float(k) * (Float.pi * 2.0 / 5.0)
      let px = cos(ang) * (rMain * 0.62)
      let pz = sin(ang) * (rMain * 0.62)
      appendSphere(
        center: crownCenter + SIMD3<Float>(px, -rMain * 0.12, pz),
        radius: rMain * 0.72,
        scale: SIMD3<Float>(1.06, 0.88, 1.06),
        segments: 18,
        color: (k % 2 == 0) ? canopyColor : darkFoliage,
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)

      if hasFruits && k % 2 == 0 {
        appendSphere(
          center: crownCenter + SIMD3<Float>(px * 1.48, -rMain * 0.24, pz * 1.48),
          radius: 0.19,
          scale: SIMD3<Float>(1, 1.05, 1),
          segments: 10,
          color: SIMD4<Float>(1.08, 0.68, 0.24, 1.0),
          tag: 4.0,
          vertices: &vertices,
          indices: &indices)
      }
    }

    appendSphere(
      center: crownCenter + SIMD3<Float>(0, rMain * 0.28, 0),
      radius: rMain * 0.80,
      scale: SIMD3<Float>(1.05, 0.90, 1.05),
      segments: 20,
      color: canopyColor,
      tag: 0.0,
      vertices: &vertices,
      indices: &indices)
    appendSphere(
      center: crownCenter + SIMD3<Float>(rMain * 0.12, rMain * 0.62, -rMain * 0.08),
      radius: rMain * 0.56,
      scale: SIMD3<Float>(1.05, 0.88, 1.05),
      segments: 18,
      color: brightFoliage,
      tag: 0.0,
      vertices: &vertices,
      indices: &indices)
  }

  /// Sculpted 5-petal Starsea flower with basal leaves and glowing center pistil
  /// (completely replaces the crude cylinder-plus-ball lollipops!).
  private static func appendSculptedFlower(
    base: SIMD3<Float>,
    height: Float,
    petalColor: SIMD4<Float>,
    vertices: inout [StarseaSceneVertex],
    indices: inout [UInt32]
  ) {
    let leafGreen = SIMD4<Float>(0.16, 0.58, 0.34, 0.7)
    // Basal leaf rosette
    for l in 0..<4 {
      let la = Float(l) * (Float.pi * 0.5) + 0.3
      appendSphere(
        center: base + SIMD3<Float>(cos(la) * 0.36, 0.12, sin(la) * 0.36),
        radius: 0.32,
        scale: SIMD3<Float>(1.3, 0.28, 0.7),
        segments: 8,
        color: leafGreen,
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
    }
    appendCylinder(
      base: base,
      height: height,
      radiusBottom: 0.10,
      radiusTop: 0.07,
      segments: 8,
      color: leafGreen,
      tag: 0.0,
      vertices: &vertices,
      indices: &indices)

    let head = base + SIMD3<Float>(0, height, 0)
    for p in 0..<5 {
      let pa = Float(p) * (Float.pi * 2.0 / 5.0)
      appendSphere(
        center: head + SIMD3<Float>(cos(pa) * 0.44, 0.05, sin(pa) * 0.44),
        radius: 0.36,
        scale: SIMD3<Float>(1.15, 0.38, 0.85),
        segments: 10,
        color: petalColor,
        tag: 0.0,
        vertices: &vertices,
        indices: &indices)
    }
    appendSphere(
      center: head + SIMD3<Float>(0, 0.14, 0),
      radius: 0.24,
      scale: SIMD3<Float>(1.0, 0.75, 1.0),
      segments: 10,
      color: SIMD4<Float>(1.20, 0.94, 0.38, 1.0),
      tag: 4.0,
      vertices: &vertices,
      indices: &indices)
  }

  /// Appends a smooth, 100% watertight 60-sector 3D 5-pointed star into a static/boat mesh.
  private static func appendSolidPlumpStar(
    center: SIMD3<Float>,
    scale: Float,
    yaw: Float,
    pitch: Float,
    roll: Float,
    color: SIMD4<Float>,
    tag: Float,
    vertices: inout [StarseaSceneVertex],
    indices: inout [UInt32]
  ) {
    let rings = 6
    let sectors = 60  // 12 vertices per star arm -> silky-smooth rounded tips!
    let crownHeight: Float = 0.43

    let cy = cos(yaw), sy = sin(yaw)
    let cp = cos(pitch), sp = sin(pitch)
    let cr = cos(roll), sr = sin(roll)
    let rotY = simd_float3x3(
      SIMD3<Float>(cy, 0, -sy),
      SIMD3<Float>(0, 1, 0),
      SIMD3<Float>(sy, 0, cy))
    let rotX = simd_float3x3(
      SIMD3<Float>(1, 0, 0),
      SIMD3<Float>(0, cp, sp),
      SIMD3<Float>(0, -sp, cp))
    let rotZ = simd_float3x3(
      SIMD3<Float>(cr, sr, 0),
      SIMD3<Float>(-sr, cr, 0),
      SIMD3<Float>(0, 0, 1))
    let rot = rotY * rotX * rotZ

    for hemi in 0..<2 {
      let signY: Float = hemi == 0 ? 1.0 : -1.0
      let base = UInt32(vertices.count)
      let apexP = center + (rot * SIMD3<Float>(0, signY * crownHeight, 0)) * scale
      let apexN = simd_normalize(rot * SIMD3<Float>(0, signY, 0))
      vertices.append(
        StarseaSceneVertex(
          positionAndTag: SIMD4<Float>(apexP.x, apexP.y, apexP.z, tag),
          normalAndParam: SIMD4<Float>(apexN.x, apexN.y, apexN.z, 1.0),
          color: color))

      for ring in 1...rings {
        let rho = Float(ring) / Float(rings)
        for sec in 0...sectors {
          let theta = (Float(sec) / Float(sectors)) * (Float.pi * 2.0)
          let eval = evaluatePlumpStarPoint(
            rho: rho, theta: theta, signY: signY, crownHeight: crownHeight)
          let ln = evaluatePlumpStarNormal(
            rho: rho, theta: theta, signY: signY, crownHeight: crownHeight)
          let wp = center + (rot * eval.pos) * scale
          let wn = simd_normalize(rot * ln)
          let ridgeGlow = (1.0 - rho * 0.45) * (0.75 + 0.25 * eval.ridge)
          vertices.append(
            StarseaSceneVertex(
              positionAndTag: SIMD4<Float>(wp.x, wp.y, wp.z, tag),
              normalAndParam: SIMD4<Float>(wn.x, wn.y, wn.z, ridgeGlow),
              color: color))
        }
      }

      let stride = UInt32(sectors + 1)
      for sec in 0..<UInt32(sectors) {
        if signY > 0 {
          indices.append(contentsOf: [base, base + 1 + sec, base + 2 + sec])
        } else {
          indices.append(contentsOf: [base, base + 2 + sec, base + 1 + sec])
        }
      }
      for ring in 0..<(rings - 1) {
        let r0 = base + 1 + UInt32(ring) * stride
        let r1 = r0 + stride
        for sec in 0..<UInt32(sectors) {
          let a = r0 + sec
          let b = a + 1
          let c = r1 + sec
          let d = c + 1
          if signY > 0 {
            indices.append(contentsOf: [a, c, b, b, c, d])
          } else {
            indices.append(contentsOf: [a, b, c, b, d, c])
          }
        }
      }
    }
  }

  private static func appendToyPlumpStar(
    center: SIMD3<Float>,
    scale: Float,
    pitch: Float,
    color: SIMD4<Float>,
    vertices: inout [StarseaToyVertex],
    indices: inout [UInt32]
  ) {
    let rings = 4
    let sectors = 40
    let crownHeight: Float = 0.43
    let cp = cos(pitch), sp = sin(pitch)
    let rotX = simd_float3x3(
      SIMD3<Float>(1, 0, 0),
      SIMD3<Float>(0, cp, sp),
      SIMD3<Float>(0, -sp, cp))

    for hemi in 0..<2 {
      let signY: Float = hemi == 0 ? 1.0 : -1.0
      let base = UInt32(vertices.count)
      let apexP = center + (rotX * SIMD3<Float>(0, signY * crownHeight, 0)) * scale
      let apexN = simd_normalize(rotX * SIMD3<Float>(0, signY, 0))
      vertices.append(
        StarseaToyVertex(
          position: SIMD4<Float>(apexP.x, apexP.y, apexP.z, 1),
          normal: SIMD4<Float>(apexN.x, apexN.y, apexN.z, 0),
          colorAndGlow: color))

      for ring in 1...rings {
        let rho = Float(ring) / Float(rings)
        for sec in 0...sectors {
          let theta = (Float(sec) / Float(sectors)) * (Float.pi * 2.0)
          let eval = evaluatePlumpStarPoint(
            rho: rho, theta: theta, signY: signY, crownHeight: crownHeight)
          let ln = evaluatePlumpStarNormal(
            rho: rho, theta: theta, signY: signY, crownHeight: crownHeight)
          let wp = center + (rotX * eval.pos) * scale
          let wn = simd_normalize(rotX * ln)
          vertices.append(
            StarseaToyVertex(
              position: SIMD4<Float>(wp.x, wp.y, wp.z, 1),
              normal: SIMD4<Float>(wn.x, wn.y, wn.z, 0),
              colorAndGlow: color))
        }
      }

      let stride = UInt32(sectors + 1)
      for sec in 0..<UInt32(sectors) {
        if signY > 0 {
          indices.append(contentsOf: [base, base + 1 + sec, base + 2 + sec])
        } else {
          indices.append(contentsOf: [base, base + 2 + sec, base + 1 + sec])
        }
      }
      for ring in 0..<(rings - 1) {
        let r0 = base + 1 + UInt32(ring) * stride
        let r1 = r0 + stride
        for sec in 0..<UInt32(sectors) {
          let a = r0 + sec
          let b = a + 1
          let c = r1 + sec
          let d = c + 1
          if signY > 0 {
            indices.append(contentsOf: [a, c, b, b, c, d])
          } else {
            indices.append(contentsOf: [a, b, c, b, d, c])
          }
        }
      }
    }
  }

  private static func appendBox(
    center: SIMD3<Float>,
    size: SIMD3<Float>,
    yaw: Float,
    color: SIMD4<Float>,
    tag: Float,
    vertices: inout [StarseaSceneVertex],
    indices: inout [UInt32]
  ) {
    let h = size * 0.5
    let cy = cos(yaw), sy = sin(yaw)
    func rot(_ v: SIMD3<Float>) -> SIMD3<Float> {
      SIMD3<Float>(v.x * cy + v.z * sy, v.y, -v.x * sy + v.z * cy)
    }
    let faces: [(SIMD3<Float>, [SIMD3<Float>])] = [
      ([0, 0, 1], [[-h.x, -h.y, h.z], [h.x, -h.y, h.z], [h.x, h.y, h.z], [-h.x, h.y, h.z]]),
      ([0, 0, -1], [[h.x, -h.y, -h.z], [-h.x, -h.y, -h.z], [-h.x, h.y, -h.z], [h.x, h.y, -h.z]]),
      ([1, 0, 0], [[h.x, -h.y, h.z], [h.x, -h.y, -h.z], [h.x, h.y, -h.z], [h.x, h.y, h.z]]),
      ([-1, 0, 0], [[-h.x, -h.y, -h.z], [-h.x, -h.y, h.z], [-h.x, h.y, h.z], [-h.x, h.y, -h.z]]),
      ([0, 1, 0], [[-h.x, h.y, h.z], [h.x, h.y, h.z], [h.x, h.y, -h.z], [-h.x, h.y, -h.z]]),
      ([0, -1, 0], [[-h.x, -h.y, -h.z], [h.x, -h.y, -h.z], [h.x, -h.y, h.z], [-h.x, -h.y, h.z]]),
    ]
    for (nLocal, corners) in faces {
      let base = UInt32(vertices.count)
      let n = rot(nLocal)
      for c in corners {
        let p = center + rot(c)
        vertices.append(
          StarseaSceneVertex(
            positionAndTag: SIMD4<Float>(p.x, p.y, p.z, tag),
            normalAndParam: SIMD4<Float>(n.x, n.y, n.z, 0.0),
            color: color))
      }
      indices.append(contentsOf: [base, base + 1, base + 2, base, base + 2, base + 3])
    }
  }

  private static func appendCylinder(
    base: SIMD3<Float>,
    height: Float,
    radiusBottom: Float,
    radiusTop: Float,
    segments: Int,
    color: SIMD4<Float>,
    tag: Float,
    vertices: inout [StarseaSceneVertex],
    indices: inout [UInt32]
  ) {
    let startIdx = UInt32(vertices.count)
    let slopeY = (radiusBottom - radiusTop) / max(height, 0.001)
    for i in 0...segments {
      let ang = (Float(i) / Float(segments)) * (Float.pi * 2.0)
      let ca = cos(ang), sa = sin(ang)
      let n = simd_normalize(SIMD3<Float>(ca, slopeY, sa))
      let p0 = base + SIMD3<Float>(ca * radiusBottom, 0, sa * radiusBottom)
      let p1 = base + SIMD3<Float>(ca * radiusTop, height, sa * radiusTop)
      vertices.append(
        StarseaSceneVertex(
          positionAndTag: SIMD4<Float>(p0.x, p0.y, p0.z, tag),
          normalAndParam: SIMD4<Float>(n.x, n.y, n.z, 0.0),
          color: color))
      vertices.append(
        StarseaSceneVertex(
          positionAndTag: SIMD4<Float>(p1.x, p1.y, p1.z, tag),
          normalAndParam: SIMD4<Float>(n.x, n.y, n.z, 1.0),
          color: color))
    }
    for i in 0..<UInt32(segments) {
      let a = startIdx + i * 2
      let b = a + 1
      let c = a + 2
      let d = a + 3
      indices.append(contentsOf: [a, c, b, b, c, d])
    }
    if radiusTop > 0.01 {
      let topCenterIdx = UInt32(vertices.count)
      vertices.append(
        StarseaSceneVertex(
          positionAndTag: SIMD4<Float>(base.x, base.y + height, base.z, tag),
          normalAndParam: SIMD4<Float>(0, 1, 0, 1.0),
          color: color))
      for i in 0...segments {
        let ang = (Float(i) / Float(segments)) * (Float.pi * 2.0)
        let p = base + SIMD3<Float>(cos(ang) * radiusTop, height, sin(ang) * radiusTop)
        vertices.append(
          StarseaSceneVertex(
            positionAndTag: SIMD4<Float>(p.x, p.y, p.z, tag),
            normalAndParam: SIMD4<Float>(0, 1, 0, 1.0),
            color: color))
      }
      for i in 0..<UInt32(segments) {
        indices.append(contentsOf: [topCenterIdx, topCenterIdx + 2 + i, topCenterIdx + 1 + i])
      }
    }
  }

  private static func appendSphere(
    center: SIMD3<Float>,
    radius: Float,
    scale: SIMD3<Float>,
    segments: Int,
    color: SIMD4<Float>,
    tag: Float,
    vertices: inout [StarseaSceneVertex],
    indices: inout [UInt32]
  ) {
    let latSegs = max(6, segments / 2)
    let lonSegs = max(8, segments)
    let baseIdx = UInt32(vertices.count)

    for lat in 0...latSegs {
      let phi = -Float.pi * 0.5 + (Float(lat) / Float(latSegs)) * Float.pi
      let cp = cos(phi), sp = sin(phi)
      for lon in 0...lonSegs {
        let theta = (Float(lon) / Float(lonSegs)) * (Float.pi * 2.0)
        let unit = SIMD3<Float>(cp * cos(theta), sp, cp * sin(theta))
        let p = center + unit * (radius * scale)
        let n = simd_normalize(unit / max(scale, SIMD3<Float>(repeating: 0.01)))
        vertices.append(
          StarseaSceneVertex(
            positionAndTag: SIMD4<Float>(p.x, p.y, p.z, tag),
            normalAndParam: SIMD4<Float>(n.x, n.y, n.z, Float(lat) / Float(latSegs)),
            color: color))
      }
    }
    let stride = UInt32(lonSegs + 1)
    for lat in 0..<UInt32(latSegs) {
      for lon in 0..<UInt32(lonSegs) {
        let a = baseIdx + lat * stride + lon
        let b = a + 1
        let c = a + stride
        let d = c + 1
        indices.append(contentsOf: [a, b, c, b, d, c])
      }
    }
  }

  // MARK: - Curio Geometry Helpers

  private static func appendToyCylinder(
    base: SIMD3<Float>,
    height: Float,
    rBottom: Float,
    rTop: Float,
    segments: Int,
    color: SIMD4<Float>,
    vertices: inout [StarseaToyVertex],
    indices: inout [UInt32]
  ) {
    let startIdx = UInt32(vertices.count)
    let slopeY = (rBottom - rTop) / max(height, 0.001)
    for i in 0...segments {
      let ang = (Float(i) / Float(segments)) * (Float.pi * 2.0)
      let ca = cos(ang), sa = sin(ang)
      let n = simd_normalize(SIMD3<Float>(ca, slopeY, sa))
      let p0 = base + SIMD3<Float>(ca * rBottom, 0, sa * rBottom)
      let p1 = base + SIMD3<Float>(ca * rTop, height, sa * rTop)
      vertices.append(
        StarseaToyVertex(
          position: SIMD4<Float>(p0.x, p0.y, p0.z, 1),
          normal: SIMD4<Float>(n.x, n.y, n.z, 0),
          colorAndGlow: color))
      vertices.append(
        StarseaToyVertex(
          position: SIMD4<Float>(p1.x, p1.y, p1.z, 1),
          normal: SIMD4<Float>(n.x, n.y, n.z, 0),
          colorAndGlow: color))
    }
    for i in 0..<UInt32(segments) {
      let a = startIdx + i * 2
      let b = a + 1
      let c = a + 2
      let d = a + 3
      indices.append(contentsOf: [a, c, b, b, c, d])
    }
  }

  private static func appendToySphere(
    center: SIMD3<Float>,
    radius: Float,
    scale: SIMD3<Float>,
    segments: Int,
    color: SIMD4<Float>,
    vertices: inout [StarseaToyVertex],
    indices: inout [UInt32]
  ) {
    let latSegs = max(6, segments / 2)
    let lonSegs = max(8, segments)
    let baseIdx = UInt32(vertices.count)
    for lat in 0...latSegs {
      let phi = -Float.pi * 0.5 + (Float(lat) / Float(latSegs)) * Float.pi
      let cp = cos(phi), sp = sin(phi)
      for lon in 0...lonSegs {
        let theta = (Float(lon) / Float(lonSegs)) * (Float.pi * 2.0)
        let unit = SIMD3<Float>(cp * cos(theta), sp, cp * sin(theta))
        let p = center + unit * (radius * scale)
        let n = simd_normalize(unit / max(scale, SIMD3<Float>(repeating: 0.01)))
        vertices.append(
          StarseaToyVertex(
            position: SIMD4<Float>(p.x, p.y, p.z, 1),
            normal: SIMD4<Float>(n.x, n.y, n.z, 0),
            colorAndGlow: color))
      }
    }
    let stride = UInt32(lonSegs + 1)
    for lat in 0..<UInt32(latSegs) {
      for lon in 0..<UInt32(lonSegs) {
        let a = baseIdx + lat * stride + lon
        let b = a + 1
        let c = a + stride
        let d = c + 1
        indices.append(contentsOf: [a, b, c, b, d, c])
      }
    }
  }

  private static func appendCurvedTube(
    points: [SIMD3<Float>],
    radiusStart: Float,
    radiusEnd: Float,
    radialSegments: Int,
    color: SIMD4<Float>,
    tag: Float,
    vertices: inout [StarseaSceneVertex],
    indices: inout [UInt32]
  ) {
    guard points.count >= 2 else { return }
    let baseIdx = UInt32(vertices.count)
    for (i, pt) in points.enumerated() {
      let t = Float(i) / Float(points.count - 1)
      let rad = radiusStart + (radiusEnd - radiusStart) * t
      let prev = points[max(0, i - 1)]
      let next = points[min(points.count - 1, i + 1)]
      var tangent = next - prev
      if simd_length_squared(tangent) < 1e-8 { tangent = SIMD3<Float>(0, 1, 0) }
      tangent = simd_normalize(tangent)
      let refAxis = abs(tangent.x) < 0.9 ? SIMD3<Float>(1, 0, 0) : SIMD3<Float>(0, 1, 0)
      let n1 = simd_normalize(simd_cross(tangent, refAxis))
      let n2 = simd_normalize(simd_cross(tangent, n1))
      for s in 0...radialSegments {
        let ang = (Float(s) / Float(radialSegments)) * (Float.pi * 2.0)
        let radialDir = n1 * cos(ang) + n2 * sin(ang)
        let p = pt + radialDir * rad
        vertices.append(
          StarseaSceneVertex(
            positionAndTag: SIMD4<Float>(p.x, p.y, p.z, tag),
            normalAndParam: SIMD4<Float>(radialDir.x, radialDir.y, radialDir.z, t),
            color: color))
      }
    }
    let stride = UInt32(radialSegments + 1)
    for i in 0..<UInt32(points.count - 1) {
      for s in 0..<UInt32(radialSegments) {
        let a = baseIdx + i * stride + s
        let b = a + 1
        let c = a + stride
        let d = c + 1
        indices.append(contentsOf: [a, b, c, b, d, c])
      }
    }
  }

  private static func uploadRawMesh<Vertex>(
    device: MTLDevice,
    raw: StarseaRawMesh<Vertex>
  ) throws -> StarseaBuiltMesh {
    let vBuf = try uploadArray(
      device: device, elements: raw.vertices, label: "\(raw.label) Vertices")
    let iBuf = try uploadArray(device: device, elements: raw.indices, label: "\(raw.label) Indices")
    return StarseaBuiltMesh(vertexBuffer: vBuf, indexBuffer: iBuf, indexCount: raw.indices.count)
  }

  private static func allocateDynamicBuffer<Element>(
    device: MTLDevice,
    count: Int,
    elementType: Element.Type,
    label: String
  ) throws -> MTLBuffer {
    let byteLength = max(count, 1) * MemoryLayout<Element>.stride
    guard let buf = device.makeBuffer(length: byteLength, options: .storageModeShared) else {
      throw StarseaSceneError.bufferAllocationFailed(label)
    }
    buf.label = label
    return buf
  }

  private static func uploadArray<Element>(
    device: MTLDevice,
    elements: [Element],
    label: String
  ) throws -> MTLBuffer {
    let buf: MTLBuffer? = elements.withUnsafeBytes { raw in
      guard let base = raw.baseAddress, raw.count > 0 else { return nil }
      return device.makeBuffer(bytes: base, length: raw.count, options: .storageModeShared)
    }
    guard let buf else {
      throw StarseaSceneError.bufferAllocationFailed(label)
    }
    buf.label = label
    return buf
  }
}
