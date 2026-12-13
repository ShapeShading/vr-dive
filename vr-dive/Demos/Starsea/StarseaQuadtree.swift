import Foundation
import simd

/// Discrete world-space LOD tier assigned to each `16m × 16m` Starsea Quadtree leaf parcel ("地块").
/// Because LOD belongs to fixed world-space blocks with anchor deadzone + enter/exit hysteresis,
/// nudging the boat or shaking the head never creates a sliding circular sharpness boundary.
nonisolated enum StarseaTileLOD: UInt8 {
  /// Near high-clarity parcel (~0–24m): rich 3D watertight rounded 5-pointed stars, curios,
  /// optical halos, and crisp analytic liquid micro-ripples.
  case nearHigh = 0
  /// Mid transition parcel (~24–52m): 3D compact stars for prominent hero stars + analytic
  /// screen-derivative anti-aliased 5-pointed SDF sprites for fine carpet stars.
  case midBalanced = 1
  /// Far soft-focus parcel (>52m): zero 3D star meshes; consolidated soft-blurred 5-pointed star
  /// & bokeh river sprites (2 tris each) + velvety ocean shading for locked 90Hz Vision Pro headroom.
  case farSoft = 2

  var targetClarity: Float {
    switch self {
    case .nearHigh: return 1.0
    case .midBalanced: return 0.42
    case .farSoft: return 0.0
    }
  }
}

/// Stereo clip-space frustum culling helper supporting Reverse-Z (`z in [0, w]`).
nonisolated enum StarseaFrustum {
  enum Overlap {
    case outside
    case intersecting
    case fullyInside
  }

  /// Evaluates a 3D AABB against one or more stereo `clipFromScene` (`VP * sceneToWorld`) matrices.
  static func classify(bounds: StarseaAABB, clipFromScene: [simd_float4x4]) -> Overlap {
    guard !clipFromScene.isEmpty else { return .fullyInside }

    let corners: [SIMD4<Float>] = [
      SIMD4<Float>(bounds.min.x, bounds.min.y, bounds.min.z, 1),
      SIMD4<Float>(bounds.max.x, bounds.min.y, bounds.min.z, 1),
      SIMD4<Float>(bounds.min.x, bounds.max.y, bounds.min.z, 1),
      SIMD4<Float>(bounds.max.x, bounds.max.y, bounds.min.z, 1),
      SIMD4<Float>(bounds.min.x, bounds.min.y, bounds.max.z, 1),
      SIMD4<Float>(bounds.max.x, bounds.min.y, bounds.max.z, 1),
      SIMD4<Float>(bounds.min.x, bounds.max.y, bounds.max.z, 1),
      SIMD4<Float>(bounds.max.x, bounds.max.y, bounds.max.z, 1),
    ]

    var visibleInAnyEye = false
    var fullyInsideAtLeastOneEye = false

    for matrix in clipFromScene {
      var outLeft = 0
      var outRight = 0
      var outBottom = 0
      var outTop = 0
      var outNear = 0
      var outFar = 0
      var anyOut = false

      for c in corners {
        let clip = matrix * c
        let w = clip.w
        if clip.x < -w { outLeft += 1; anyOut = true }
        if clip.x > w { outRight += 1; anyOut = true }
        if clip.y < -w { outBottom += 1; anyOut = true }
        if clip.y > w { outTop += 1; anyOut = true }
        // Reverse-Z: near plane maps to z == w, far plane maps to z == 0
        if clip.z > w { outNear += 1; anyOut = true }
        if clip.z < 0 || w <= 0 { outFar += 1; anyOut = true }
      }

      let outsideThisEye =
        outLeft == 8 || outRight == 8 || outBottom == 8
        || outTop == 8 || outNear == 8 || outFar == 8
      if !outsideThisEye {
        visibleInAnyEye = true
      }
      if !anyOut {
        fullyInsideAtLeastOneEye = true
      }
    }

    if !visibleInAnyEye {
      return .outside
    }
    return fullyInsideAtLeastOneEye ? .fullyInside : .intersecting
  }

  static func isVisible(bounds: StarseaAABB, clipFromScene: [simd_float4x4]) -> Bool {
    classify(bounds: bounds, clipFromScene: clipFromScene) != .outside
  }
}

/// 5-Level Hierarchical Spatial Quadtree over the `512m × 512m` (`[-256, +256]^2`) Starsea basin,
/// partitioning the ocean into `32 × 32 = 1,024` fixed `16m × 16m` world-space tiles ("地块").
///
/// Key guarantees:
/// 1. **Zero Sliding Circle**: Tile LODs only re-evaluate when the player moves `>= 5.0 m` from
///    the locked anchor, and each `16m × 16m` parcel uses `9–12 m` enter/exit hysteresis.
/// 2. **Fast Hierarchical Stereo Culling**: Prunes off-screen quadrants top-down while keeping a
///    360° `22 m` near-boat guard zone so fast head-shaking never clips foreground stars.
/// 3. **Zero Per-Frame Heap Allocation**: Traverses a flat 1,365-node struct tree into pre-sized buffers.
nonisolated final class StarseaQuadtree {
  static let worldMin: Float = -256.0
  static let worldMax: Float = 256.0
  static let worldSpan: Float = 512.0
  static let maxLevel: Int = 5
  static let gridSide: Int = 32
  static let leafCount: Int = gridSide * gridSide  // 1,024 parcels of 16m x 16m
  static let tileSize: Float = worldSpan / Float(gridSide)  // 16.0m

  /// Player must sail >= 5.0m (10m diameter deadzone) from the last anchor before any parcel LOD is reconsidered!
  static let anchorDeadzoneRadius: Float = 5.0
  /// Hysteresis thresholds (distance from anchor to parcel's 16m x 16m AABB nearest boundary).
  /// Because `12.5m < 16.0m` (one parcel width), we never promote two full rings at once, while
  /// guaranteeing parcels ahead promote >= 7.5–12.5m before the boat reaches them (~18–28m near range)!
  static let nearEnterDistance: Float = 12.5
  static let nearExitDistance: Float = 21.5
  static let midEnterDistance: Float = 32.0
  static let midExitDistance: Float = 44.0

  /// 360-degree unconditional retention radius around the boat for zero-lag head turns.
  static let headTurnGuardRadius: Float = 22.0
  /// Extra AABB padding for frustum culling (absorbs wave lift, star halos & stereo parallax).
  static let frustumGuardPadding: Float = 8.0

  private struct Node {
    let bounds: StarseaAABB
    /// -1 for internal nodes; `0..<1024` (`tz * 32 + tx`) for Level-5 leaf parcels.
    let leafIndex: Int
    let children: SIMD4<Int32>
  }

  private var nodes: [Node] = []
  private(set) var leafBounds: [StarseaAABB]
  private(set) var leafLODs: [StarseaTileLOD]
  private(set) var leafClarity: [Float]
  /// Packed `256 × SIMD4<Float>` (`1,024` floats = `4,096` bytes) streamed into triple-buffered MTLBuffers.
  private(set) var packedClarity: [SIMD4<Float>]
  private(set) var lodAnchorXZ: SIMD2<Float>?
  private(set) var visibleLeafIndices: [Int] = []

  init() {
    self.leafBounds = Array(
      repeating: StarseaAABB(min: .zero, max: .zero), count: Self.leafCount)
    self.leafLODs = Array(repeating: .farSoft, count: Self.leafCount)
    self.leafClarity = Array(repeating: 0.0, count: Self.leafCount)
    self.packedClarity = Array(repeating: .zero, count: Self.leafCount / 4)
    self.visibleLeafIndices.reserveCapacity(Self.leafCount)
    self.nodes.reserveCapacity(1_365)

    _ = buildNode(
      level: 0,
      maxLevel: Self.maxLevel,
      x0: 0,
      z0: 0,
      spanCells: Self.gridSide)
  }

  static func leafIndex(forXZ xz: SIMD2<Float>) -> Int {
    let fx = (xz.x - worldMin) / tileSize
    let fz = (xz.y - worldMin) / tileSize
    let tx = min(max(Int(floor(fx)), 0), gridSide - 1)
    let tz = min(max(Int(floor(fz)), 0), gridSide - 1)
    return tz * gridSide + tx
  }

  func reset() {
    lodAnchorXZ = nil
    for i in 0..<Self.leafCount {
      leafLODs[i] = .farSoft
      leafClarity[i] = 0.0
    }
    syncPackedClarity()
  }

  /// Updates discrete parcel LODs (with 5.0m anchor deadzone + 9–12m hysteresis), eases per-parcel
  /// clarity values smoothly, and performs hierarchical stereo frustum culling.
  /// Returns `(nearCount, midCount, farCount)` among the currently visible leaf parcels.
  @discardableResult
  func update(
    cameraXZ: SIMD2<Float>,
    deltaTime: Float,
    clipFromScene: [simd_float4x4]
  ) -> (nearTiles: Int, midTiles: Int, farTiles: Int) {
    let isInitialSnap: Bool
    let shouldReevaluateLOD: Bool

    if let anchor = lodAnchorXZ {
      isInitialSnap = false
      shouldReevaluateLOD = simd_distance(cameraXZ, anchor) >= Self.anchorDeadzoneRadius
    } else {
      isInitialSnap = true
      shouldReevaluateLOD = true
    }

    if shouldReevaluateLOD {
      let newAnchor: SIMD2<Float>
      if isInitialSnap {
        newAnchor = SIMD2<Float>(
          round(cameraXZ.x / 8.0) * 8.0,
          round(cameraXZ.y / 8.0) * 8.0)
      } else {
        newAnchor = cameraXZ
      }
      lodAnchorXZ = newAnchor

      for i in 0..<Self.leafCount {
        let d = leafBounds[i].horizontalDistance(to: newAnchor)
        let prev = leafLODs[i]
        let next: StarseaTileLOD

        if isInitialSnap {
          if d <= Self.nearEnterDistance {
            next = .nearHigh
          } else if d <= Self.midEnterDistance + 2.0 {
            next = .midBalanced
          } else {
            next = .farSoft
          }
        } else {
          switch prev {
          case .nearHigh:
            if d <= Self.nearExitDistance {
              next = .nearHigh
            } else if d <= Self.midExitDistance {
              next = .midBalanced
            } else {
              next = .farSoft
            }
          case .midBalanced:
            if d <= Self.nearEnterDistance {
              next = .nearHigh
            } else if d <= Self.midExitDistance {
              next = .midBalanced
            } else {
              next = .farSoft
            }
          case .farSoft:
            if d <= Self.nearEnterDistance {
              next = .nearHigh
            } else if d <= Self.midEnterDistance {
              next = .midBalanced
            } else {
              next = .farSoft
            }
          }
        }
        leafLODs[i] = next
        if isInitialSnap {
          leafClarity[i] = next.targetClarity
        }
      }
    }

    if !isInitialSnap {
      let step = min(1.0, max(deltaTime, 0.0) * 2.6)
      for i in 0..<Self.leafCount {
        let target = leafLODs[i].targetClarity
        let cur = leafClarity[i]
        if abs(target - cur) > 1e-4 {
          leafClarity[i] = cur + (target - cur) * step
        } else {
          leafClarity[i] = target
        }
      }
    }
    syncPackedClarity()

    visibleLeafIndices.removeAll(keepingCapacity: true)
    if !nodes.isEmpty {
      cullNode(nodeIndex: 0, cameraXZ: cameraXZ, clipFromScene: clipFromScene)
    }

    var nearCount = 0
    var midCount = 0
    var farCount = 0
    for idx in visibleLeafIndices {
      switch leafLODs[idx] {
      case .nearHigh: nearCount += 1
      case .midBalanced: midCount += 1
      case .farSoft: farCount += 1
      }
    }
    return (nearCount, midCount, farCount)
  }

  // MARK: - Private Tree Construction & Traversal

  private func buildNode(
    level: Int,
    maxLevel: Int,
    x0: Int,
    z0: Int,
    spanCells: Int
  ) -> Int {
    let minX = Self.worldMin + Float(x0) * Self.tileSize
    let minZ = Self.worldMin + Float(z0) * Self.tileSize
    let spanM = Float(spanCells) * Self.tileSize
    let aabb = StarseaAABB(
      min: SIMD3<Float>(minX, -2.5, minZ),
      max: SIMD3<Float>(minX + spanM, 6.5, minZ + spanM))

    let myIndex = nodes.count
    if level == maxLevel {
      let leafIdx = z0 * Self.gridSide + x0
      leafBounds[leafIdx] = aabb
      nodes.append(
        Node(bounds: aabb, leafIndex: leafIdx, children: SIMD4<Int32>(repeating: -1)))
      return myIndex
    }

    nodes.append(
      Node(bounds: aabb, leafIndex: -1, children: SIMD4<Int32>(repeating: -1)))

    let half = spanCells / 2
    let c0 = Int32(buildNode(level: level + 1, maxLevel: maxLevel, x0: x0, z0: z0, spanCells: half))
    let c1 = Int32(buildNode(level: level + 1, maxLevel: maxLevel, x0: x0 + half, z0: z0, spanCells: half))
    let c2 = Int32(buildNode(level: level + 1, maxLevel: maxLevel, x0: x0, z0: z0 + half, spanCells: half))
    let c3 = Int32(buildNode(level: level + 1, maxLevel: maxLevel, x0: x0 + half, z0: z0 + half, spanCells: half))

    nodes[myIndex] = Node(
      bounds: aabb,
      leafIndex: -1,
      children: SIMD4<Int32>(c0, c1, c2, c3))
    return myIndex
  }

  private func cullNode(
    nodeIndex: Int,
    cameraXZ: SIMD2<Float>,
    clipFromScene: [simd_float4x4]
  ) {
    let node = nodes[nodeIndex]
    let dNear = node.bounds.horizontalDistance(to: cameraXZ)
    if dNear > 280.0 {
      return
    }

    if node.leafIndex >= 0 {
      if dNear <= Self.headTurnGuardRadius {
        visibleLeafIndices.append(node.leafIndex)
        return
      }
      let padded = node.bounds.expandedHorizontally(by: Self.frustumGuardPadding, minY: -4.0, maxY: 14.0)
      if StarseaFrustum.isVisible(bounds: padded, clipFromScene: clipFromScene) {
        visibleLeafIndices.append(node.leafIndex)
      }
      return
    }

    if dNear > Self.headTurnGuardRadius {
      let padded = node.bounds.expandedHorizontally(by: Self.frustumGuardPadding, minY: -4.0, maxY: 14.0)
      switch StarseaFrustum.classify(bounds: padded, clipFromScene: clipFromScene) {
      case .outside:
        return
      case .fullyInside:
        acceptAllLeaves(nodeIndex: nodeIndex, cameraXZ: cameraXZ)
        return
      case .intersecting:
        break
      }
    }

    cullNode(nodeIndex: Int(node.children[0]), cameraXZ: cameraXZ, clipFromScene: clipFromScene)
    cullNode(nodeIndex: Int(node.children[1]), cameraXZ: cameraXZ, clipFromScene: clipFromScene)
    cullNode(nodeIndex: Int(node.children[2]), cameraXZ: cameraXZ, clipFromScene: clipFromScene)
    cullNode(nodeIndex: Int(node.children[3]), cameraXZ: cameraXZ, clipFromScene: clipFromScene)
  }

  private func acceptAllLeaves(nodeIndex: Int, cameraXZ: SIMD2<Float>) {
    let node = nodes[nodeIndex]
    if node.bounds.horizontalDistance(to: cameraXZ) > 280.0 {
      return
    }
    if node.leafIndex >= 0 {
      visibleLeafIndices.append(node.leafIndex)
      return
    }
    acceptAllLeaves(nodeIndex: Int(node.children[0]), cameraXZ: cameraXZ)
    acceptAllLeaves(nodeIndex: Int(node.children[1]), cameraXZ: cameraXZ)
    acceptAllLeaves(nodeIndex: Int(node.children[2]), cameraXZ: cameraXZ)
    acceptAllLeaves(nodeIndex: Int(node.children[3]), cameraXZ: cameraXZ)
  }

  private func syncPackedClarity() {
    for i in 0..<(Self.leafCount / 4) {
      let base = i * 4
      packedClarity[i] = SIMD4<Float>(
        leafClarity[base],
        leafClarity[base + 1],
        leafClarity[base + 2],
        leafClarity[base + 3])
    }
  }
}
