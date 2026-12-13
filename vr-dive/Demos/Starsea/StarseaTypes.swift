import Foundation
import Metal
import simd

/// Visual palette preset for the Starsea Voyage demo, inspired by Petit Planet's
/// two Starsea map zones (Hexia H83 emerald-gold lagoon & Taffeh T31 sapphire night sea).
enum StarseaZoneTheme: String, CaseIterable, Identifiable {
  case hexia
  case taffeh

  var id: String { rawValue }

  var displayName: String {
    switch self {
    case .hexia:
      return "禾夏 H83 · 翠金星海"
    case .taffeh:
      return "塔法 T31 · 靛蓝星海"
    }
  }

  var shaderIndex: UInt32 {
    switch self {
    case .hexia: return 0
    case .taffeh: return 1
    }
  }
}

nonisolated enum StarseaNavigationConfig {
  /// Playable Starsea basin radius inside the surrounding 360° cloud horizon.
  static let basinRadius: Float = 245.0
  /// Base eye altitude above the local wave surface (seated/standing inside the boat).
  static let deckEyeHeight: Float = 1.55
  /// Lowest vertical camera adjustment relative to the boat deck (stays ~0.90m above water).
  static let minVerticalDelta: Float = -0.65
  /// Highest vertical camera adjustment relative to the boat deck (stays ~4.15m above water).
  static let maxVerticalDelta: Float = 2.60
  /// Giant glowing Crescent Moon Stop position in Starsea scene coordinates.
  static let moonStopCenter = SIMD3<Float>(-3.5, 0.0, -38.0)
  /// Calm turquoise lagoon radius around the Crescent Moon Stop.
  static let moonLagoonRadius: Float = 34.0

  /// 12 islets modeled after Petit Planet's Hexia Zone H83 Starsea Map around
  /// the central Crescent Moon Stop.
  static let islets: [StarseaIsletDescriptor] = [
    StarseaIsletDescriptor(
      index: 1, name: "树荫湖心露屿", centerXZ: SIMD2<Float>(-28, -72), radius: 9.2, kind: 0),
    StarseaIsletDescriptor(
      index: 2, name: "金秋麦浪之屿", centerXZ: SIMD2<Float>(36, -66), radius: 9.8, kind: 1),
    StarseaIsletDescriptor(
      index: 3, name: "灰矿晶石之屿", centerXZ: SIMD2<Float>(68, -20), radius: 9.2, kind: 2),
    StarseaIsletDescriptor(
      index: 4, name: "心海双滩之屿", centerXZ: SIMD2<Float>(50, 48), radius: 9.4, kind: 3),
    StarseaIsletDescriptor(
      index: 5, name: "夜竹幽林之屿", centerXZ: SIMD2<Float>(-10, 74), radius: 9.0, kind: 4),
    StarseaIsletDescriptor(
      index: 6, name: "田园风铃之屿", centerXZ: SIMD2<Float>(-56, 54), radius: 9.4, kind: 5),
    StarseaIsletDescriptor(
      index: 7, name: "星潮礁石之屿", centerXZ: SIMD2<Float>(-76, 6), radius: 9.8, kind: 2),
    StarseaIsletDescriptor(
      index: 8, name: "海滨果林之屿", centerXZ: SIMD2<Float>(-60, -40), radius: 8.8, kind: 0),
    StarseaIsletDescriptor(
      index: 9, name: "湖岸小屋之屿", centerXZ: SIMD2<Float>(-66, -124), radius: 11.2, kind: 6),
    StarseaIsletDescriptor(
      index: 10, name: "繁花秘境之屿", centerXZ: SIMD2<Float>(80, -128), radius: 11.4, kind: 5),
    StarseaIsletDescriptor(
      index: 11, name: "畔水风车之屿", centerXZ: SIMD2<Float>(132, -46), radius: 10.8, kind: 1),
    StarseaIsletDescriptor(
      index: 12, name: "芳草灌木之屿", centerXZ: SIMD2<Float>(98, 108), radius: 10.4, kind: 4),
  ]

  /// Smoothly resolves boat horizontal coordinates in Starsea scene space so the skiff glides
  /// naturally along island beaches & the Crescent Moon horn without clipping inside terrain domes.
  static func resolveBoatPosition(_ rawXZ: SIMD2<Float>) -> SIMD2<Float> {
    var xz = rawXZ

    // 1. Solid outer horn core of the Giant Crescent Moon (still allows entering the glowing inner cove & dock!)
    let moonHornCore = SIMD2<Float>(moonStopCenter.x - 4.8, moonStopCenter.z + 1.8)
    let moonKeepOut: Float = 7.6
    let dMoonVec = xz - moonHornCore
    let dMoon = simd_length(dMoonVec)
    if dMoon < moonKeepOut {
      let dir = dMoon > 1e-4 ? (dMoonVec / dMoon) : SIMD2<Float>(1, 0)
      xz = moonHornCore + dir * moonKeepOut
    }

    // 2. Smooth tangential slide around all 12 islet sandy shorelines (keeps bow ~0.5m off the beach/pier)
    for islet in islets {
      let keepOut = islet.radius * 1.16 + 2.25
      let diff = xz - islet.centerXZ
      let dist = simd_length(diff)
      if dist < keepOut {
        let dir = dist > 1e-4 ? (diff / dist) : SIMD2<Float>(0, 1)
        xz = islet.centerXZ + dir * keepOut
      }
    }

    // 3. Cloud-ringed Starsea basin boundary
    let radial = simd_length(xz)
    if radial > basinRadius {
      xz *= basinRadius / max(radial, 0.001)
    }
    return xz
  }
}

/// Named Starsea landmark / islet used both for scene layout and for the live
/// proximity readout in the control window.
nonisolated struct StarseaIsletDescriptor {
  let index: Int
  let name: String
  let centerXZ: SIMD2<Float>
  let radius: Float
  let kind: Int
}

/// 3D Axis-Aligned Bounding Box in Starsea scene space for Quadtree & landmark frustum culling.
nonisolated struct StarseaAABB {
  var min: SIMD3<Float>
  var max: SIMD3<Float>

  func horizontalDistance(to pointXZ: SIMD2<Float>) -> Float {
    let dx = Swift.max(Swift.max(min.x - pointXZ.x, 0.0), pointXZ.x - max.x)
    let dz = Swift.max(Swift.max(min.z - pointXZ.y, 0.0), pointXZ.y - max.z)
    return hypot(dx, dz)
  }

  func expandedHorizontally(by margin: Float, minY: Float? = nil, maxY: Float? = nil) -> StarseaAABB {
    StarseaAABB(
      min: SIMD3<Float>(min.x - margin, minY ?? min.y, min.z - margin),
      max: SIMD3<Float>(max.x + margin, maxY ?? max.y, max.z + margin))
  }
}

/// Exact analytical cosmic-swell height shared between Swift boat kinematics
/// and Metal ocean / floating-star / floating-toy shaders.
nonisolated func starseaWaveHeight(
  xz: SIMD2<Float>,
  time: Float,
  moonCenterXZ: SIMD2<Float> = SIMD2<Float>(
    StarseaNavigationConfig.moonStopCenter.x,
    StarseaNavigationConfig.moonStopCenter.z)
) -> Float {
  let swellA = 0.34 * sin(xz.x * 0.072 + xz.y * 0.046 + time * 0.78)
  let swellB = 0.24 * cos(xz.x * 0.041 - xz.y * 0.079 + time * 0.62)
  let rippleA = 0.12 * sin((xz.x - xz.y) * 0.132 - time * 1.06)
  let rippleB = 0.06 * cos((xz.x + xz.y * 0.72) * 0.225 + time * 1.42)
  let distToMoon = simd_length(xz - moonCenterXZ)
  let t = min(max((distToMoon - 8.0) / 18.0, 0.0), 1.0)
  let smoothCalm = t * t * (3.0 - 2.0 * t)
  let calmFactor: Float = 0.38 + 0.62 * smoothCalm
  return (swellA + swellB + rippleA + rippleB) * calmFactor
}

/// Shared CPU/GPU uniform block (160 bytes, 16-byte aligned, matches `StarseaUniforms` in Metal).
nonisolated struct StarseaUniforms {
  var viewCount: UInt32
  var themeIndex: UInt32
  var time: Float
  var boatSignedSpeed: Float

  /// xyz = camera position in Starsea scene space, w = eye clearance above water.
  var cameraScene: SIMD4<Float>
  /// xyz = boat origin on wave surface in Starsea scene space, w = boat heading yaw.
  var boatPositionAndYaw: SIMD4<Float>
  /// xy = horizontal unit forward vector, z = signed speed, w = wake intensity (0...1.6).
  var boatForwardAndWake: SIMD4<Float>
  /// xy = horizontal unit right vector, z = hull pitch (rad), w = hull roll/bank (rad).
  var boatRightAndTilt: SIMD4<Float>
  /// xyz = Giant Crescent Moon Stop center, w = lagoon glow radius.
  var moonPositionAndRadius: SIMD4<Float>
  /// Transforms Starsea scene positions into Compositor world space.
  var sceneToWorld: simd_float4x4
}

/// 48-byte scene vertex (`3 × SIMD4<Float>`) used for islets, Crescent Moon Stop, and boat.
nonisolated struct StarseaSceneVertex {
  /// xyz = position (scene space, or boat-local when w is 1.0 / 1.5), w = materialTag.
  var positionAndTag: SIMD4<Float>
  /// xyz = unit normal, w = material parameter (e.g. crescent inner-rim gradient or ridge glow).
  var normalAndParam: SIMD4<Float>
  /// rgb = linear albedo, a = roughness / glow weight.
  var color: SIMD4<Float>
}

/// 16-byte adaptive ocean grid vertex.
nonisolated struct StarseaWaterVertex {
  /// xy = camera-relative XZ offset, z = normalized radial factor (0...1), w = reserved.
  var offsetAndRadial: SIMD4<Float>
}

/// 32-byte unit plump 5-pointed lucky-star mesh vertex.
nonisolated struct StarseaStarVertex {
  /// xyz = local 3D plump star position, w = signed dome & ridge factor.
  var positionAndDome: SIMD4<Float>
  /// xyz = smooth surface normal, w = normalized arm radius (0 at center, 1 at star rim).
  var normalAndArm: SIMD4<Float>
}

/// 48-byte per-instance 3D floating star data (used for Near Tier-0 & prominent Mid Tier-1 tiles).
nonisolated struct StarseaStarInstance {
  /// x, z = Starsea horizontal position, y = float offset above wave, w = star radius scale.
  var positionAndScale: SIMD4<Float>
  /// rgb = linear star color, w = kind (0 = regular plump star, 1 = blinking Spirit Star).
  var colorAndKind: SIMD4<Float>
  /// x = phase offset, y = spin speed, z = tilt angle (or blink period), w = gentle drift amplitude.
  var animParams: SIMD4<Float>
}

/// 32-byte analytic anti-aliased & distance-softened 5-pointed star sprite instance
/// (used for small mid-tile stars and all Far Tier-2 soft-focus star-river tiles: 2 tris/star!).
nonisolated struct StarseaSoftStarInstance {
  /// x, z = Starsea horizontal position, y = float offset above wave, w = billboard radius.
  var positionAndSize: SIMD4<Float>
  /// rgb = linear star color, w = phase in [0, 2pi) (+16.0 flag for soft far-field cluster bokeh).
  var colorAndPhase: SIMD4<Float>
}

/// 48-byte curio mesh vertex.
nonisolated struct StarseaToyVertex {
  var position: SIMD4<Float>
  var normal: SIMD4<Float>
  /// rgb = linear color, w = emissive weight (0 = matte wood/paper, >0 = glowing core).
  var colorAndGlow: SIMD4<Float>
}

/// 32-byte per-instance floating curio transform & bobbing phase.
nonisolated struct StarseaToyInstance {
  /// x, z = Starsea horizontal position, y = float waterline offset, w = uniform scale.
  var positionAndScale: SIMD4<Float>
  /// x = base yaw, y = bobbing phase, z = gentle spin/drift seed, w = curio kind.
  var yawAndPhase: SIMD4<Float>
}

/// 32-byte additive starlight halo / lagoon firefly mote instance.
nonisolated struct StarseaGlowInstance {
  /// xyz = base scene position, w = billboard radius.
  var positionAndSize: SIMD4<Float>
  /// rgb = linear glow color, w = mode (0 = water-riding halo, 1 = Moon backdrop, 2 = lagoon mote).
  var colorAndMode: SIMD4<Float>
}
