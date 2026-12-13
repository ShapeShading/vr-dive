import Foundation
import Metal
import simd

/// Immersive Vision Pro recreation of Petit Planet's ("星布谷地") Starsea ("星海")
/// voyage, accelerated for locked 90 Hz stereo rendering via:
/// 1. 5-level Spatial Quadtree (`32 × 32 = 1,024` fixed `16m × 16m` world-space parcels) with
///    stereo frustum culling, 5.0m anchor deadzone, and 9–12m hysteresis (no sliding clarity ring).
/// 2. 4× Hardware Memoryless MSAA + shader `fwidth` derivative anti-aliasing for crisp near stars.
/// 3. 100% true 3D foreground stars (`500` / `180` / `120` tris), 10-facet pseudo-3D mid SDF stars,
///    and soft-focus distant bokeh sprites (2 tris each), cutting stereo triangles ~21–41×.
final class StarseaRenderer: VisualPatternController {
  let identifier: VisualPatternKind = .starsea
  let preferredClearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
  let preferredRasterSampleCount: Int

  var statusSink: ((String) -> Void)?

  private weak var gameManager: GameManager?
  private let scene: StarseaBuiltScene
  private let quadtree = StarseaQuadtree()

  private let skyPipeline: MTLRenderPipelineState
  private let scenePipeline: MTLRenderPipelineState
  private let waterPipeline: MTLRenderPipelineState
  private let starPipeline: MTLRenderPipelineState
  private let softStarPipeline: MTLRenderPipelineState
  private let toyPipeline: MTLRenderPipelineState
  private let glowPipeline: MTLRenderPipelineState

  private let opaqueDepthState: MTLDepthStencilState
  private let softDepthReadOnlyState: MTLDepthStencilState

  private var zoneTheme: StarseaZoneTheme = .hexia
  private var animationTime: Float = 0
  private var lastSimulationTime: Float?
  private var lastFrameTimestamp: Float?
  private var frameRingSlot: Int = 0
  private var visibleTileFlags = [Bool](repeating: false, count: StarseaQuadtree.leafCount)
  private var isletUseLowLOD = [Bool](repeating: false, count: StarseaNavigationConfig.islets.count)

  // Boat & near-boat camera state
  private var baselineRawEyeY: Float?
  private var lastBoatXZ: SIMD2<Float>?
  private var boatYaw: Float = 0
  private var lastControllerYaw: Float = 0
  private var smoothedSignedSpeed: Float = 0
  private var smoothedWakeIntensity: Float = 0.22
  private var smoothedRollBank: Float = 0
  private var lastStatusPublishTime: Float = -10
  private var lastTileStats: (nearTiles: Int, midTiles: Int, farTiles: Int) = (0, 0, 0)

  init(
    device: MTLDevice,
    library: MTLLibrary,
    maxViewCount: Int,
    gameManager: GameManager? = nil
  ) throws {
    self.gameManager = gameManager
    self.scene = try StarseaSceneBuilder.buildAll(device: device)

    let sampleCount = MultisampleSupport.resolvedSampleCount(for: device, requested: 4)
    self.preferredRasterSampleCount = sampleCount

    let viewAmpCount = max(maxViewCount, 1)
    self.skyPipeline = try Self.makePipeline(
      device: device,
      library: library,
      vertex: "starseaSkyVertex",
      fragment: "starseaSkyFragment",
      maxViewCount: viewAmpCount,
      sampleCount: sampleCount,
      blendMode: .opaque)
    self.scenePipeline = try Self.makePipeline(
      device: device,
      library: library,
      vertex: "starseaSceneVertex",
      fragment: "starseaSceneFragment",
      maxViewCount: viewAmpCount,
      sampleCount: sampleCount,
      blendMode: .opaque)
    self.waterPipeline = try Self.makePipeline(
      device: device,
      library: library,
      vertex: "starseaWaterVertex",
      fragment: "starseaWaterFragment",
      maxViewCount: viewAmpCount,
      sampleCount: sampleCount,
      blendMode: .opaque)
    self.starPipeline = try Self.makePipeline(
      device: device,
      library: library,
      vertex: "starseaStarVertex",
      fragment: "starseaStarFragment",
      maxViewCount: viewAmpCount,
      sampleCount: sampleCount,
      blendMode: .opaque)
    self.softStarPipeline = try Self.makePipeline(
      device: device,
      library: library,
      vertex: "starseaSoftStarVertex",
      fragment: "starseaSoftStarFragment",
      maxViewCount: viewAmpCount,
      sampleCount: sampleCount,
      blendMode: .premultipliedAlpha)
    self.toyPipeline = try Self.makePipeline(
      device: device,
      library: library,
      vertex: "starseaToyVertex",
      fragment: "starseaToyFragment",
      maxViewCount: viewAmpCount,
      sampleCount: sampleCount,
      blendMode: .opaque)
    self.glowPipeline = try Self.makePipeline(
      device: device,
      library: library,
      vertex: "starseaGlowVertex",
      fragment: "starseaGlowFragment",
      maxViewCount: viewAmpCount,
      sampleCount: sampleCount,
      blendMode: .additive)

    let opaqueDesc = MTLDepthStencilDescriptor()
    opaqueDesc.depthCompareFunction = .greater
    opaqueDesc.isDepthWriteEnabled = true
    self.opaqueDepthState = device.makeDepthStencilState(descriptor: opaqueDesc)!

    let softDesc = MTLDepthStencilDescriptor()
    softDesc.depthCompareFunction = .greater
    softDesc.isDepthWriteEnabled = false
    self.softDepthReadOnlyState = device.makeDepthStencilState(descriptor: softDesc)!
  }

  func synchronizeState(_ context: PatternSimulationContext) {
    zoneTheme = context.starseaZoneTheme
  }

  func updateSimulation(_ context: PatternSimulationContext) {
    defer { lastSimulationTime = context.time }
    guard let lastSimulationTime else { return }
    let dt = max(0, min(context.time - lastSimulationTime, 1.0 / 20.0))
    animationTime += dt * max(context.speedMultiplier, 0)
  }

  func resetToInitialState() {
    animationTime = 0
    lastSimulationTime = nil
    lastFrameTimestamp = nil
    baselineRawEyeY = nil
    lastBoatXZ = nil
    boatYaw = 0
    lastControllerYaw = gameManager?.effectiveNavigationYaw() ?? 0
    smoothedSignedSpeed = 0
    smoothedWakeIntensity = 0.22
    smoothedRollBank = 0
    for i in 0..<isletUseLowLOD.count { isletUseLowLOD[i] = false }
    quadtree.reset()
  }

  func encodeFrame(encoder: MTLRenderCommandEncoder, context: PatternRenderContext) {
    context.applyViewConfiguration(on: encoder)

    let nav = context.patternNavigationTransform
    let navInverse = simd_inverse(nav)

    let eyeWorldMid = averageEyePosition(from: context.viewData.viewToWorldTransforms)
    let rawSceneEye4 = nav * SIMD4<Float>(eyeWorldMid.x, eyeWorldMid.y, eyeWorldMid.z, 1.0)
    let rawSceneEye = SIMD3<Float>(rawSceneEye4.x, rawSceneEye4.y, rawSceneEye4.z)

    if baselineRawEyeY == nil {
      baselineRawEyeY = rawSceneEye.y
      lastControllerYaw = gameManager?.effectiveNavigationYaw() ?? 0
    }

    let frameDt: Float
    if let prev = lastFrameTimestamp {
      frameDt = max(1.0 / 240.0, min(context.time - prev, 0.1))
    } else {
      frameDt = 1.0 / 90.0
    }
    lastFrameTimestamp = context.time

    let playerXZ = StarseaNavigationConfig.resolveBoatPosition(
      SIMD2<Float>(rawSceneEye.x, rawSceneEye.z))

    let controllerYaw = gameManager?.effectiveNavigationYaw() ?? boatYaw
    let controllerYawDelta = Self.wrapAngle(controllerYaw - lastControllerYaw)
    lastControllerYaw = controllerYaw
    boatYaw = Self.wrapAngle(boatYaw + controllerYawDelta)

    var currentFwd = SIMD2<Float>(-sin(boatYaw), -cos(boatYaw))
    var instantSignedSpeed: Float = 0
    if let prevXZ = lastBoatXZ {
      let deltaXZ = playerXZ - prevXZ
      let moveDist = simd_length(deltaXZ)
      let speed = moveDist / max(frameDt, 0.001)
      if moveDist > 0.002 {
        let velDir = deltaXZ / moveDist
        let alignment = simd_dot(velDir, currentFwd)
        instantSignedSpeed = speed * (alignment >= -0.22 ? 1.0 : -1.0)
        if speed > 0.25 && alignment > 0.15 {
          let desiredYaw = atan2(-velDir.x, -velDir.y)
          let yawDiff = Self.wrapAngle(desiredYaw - boatYaw)
          let steerBlend = min(1.0, frameDt * 3.8)
          boatYaw = Self.wrapAngle(boatYaw + yawDiff * steerBlend)
          currentFwd = SIMD2<Float>(-sin(boatYaw), -cos(boatYaw))
        }
      }
    }
    lastBoatXZ = playerXZ

    let speedLerp = min(1.0, frameDt * 7.5)
    smoothedSignedSpeed += (instantSignedSpeed - smoothedSignedSpeed) * speedLerp
    let targetWake = min(1.45, 0.20 + abs(smoothedSignedSpeed) * 0.14)
    smoothedWakeIntensity += (targetWake - smoothedWakeIntensity) * min(1.0, frameDt * 4.5)

    let yawRate = controllerYawDelta / max(frameDt, 0.004)
    let targetBank = max(-0.14, min(0.14, -yawRate * 0.055))
    smoothedRollBank += (targetBank - smoothedRollBank) * min(1.0, frameDt * 6.0)

    let boatFwd = SIMD2<Float>(-sin(boatYaw), -cos(boatYaw))
    let boatRight = SIMD2<Float>(cos(boatYaw), -sin(boatYaw))
    let boatCenterXZ = playerXZ + boatFwd * 0.32

    let hBow = starseaWaveHeight(xz: boatCenterXZ + boatFwd * 1.65, time: animationTime)
    let hMid = starseaWaveHeight(xz: boatCenterXZ, time: animationTime)
    let hStern = starseaWaveHeight(xz: boatCenterXZ - boatFwd * 1.50, time: animationTime)
    let hPort = starseaWaveHeight(xz: boatCenterXZ - boatRight * 0.75, time: animationTime)
    let hStbd = starseaWaveHeight(xz: boatCenterXZ + boatRight * 0.75, time: animationTime)

    let boatWaterY = (hBow + hMid * 2.0 + hStern) * 0.25
    let wavePitch = atan2(hBow - hStern, 3.15) * 0.65
      + max(-0.04, min(0.06, smoothedSignedSpeed * 0.005))
    let waveRoll = atan2(hPort - hStbd, 1.50) * 0.62 + smoothedRollBank

    let rawDeltaY = rawSceneEye.y - (baselineRawEyeY ?? rawSceneEye.y)
    let clampedDeltaY = min(
      max(rawDeltaY, StarseaNavigationConfig.minVerticalDelta),
      StarseaNavigationConfig.maxVerticalDelta)
    let eyeClearance = StarseaNavigationConfig.deckEyeHeight + clampedDeltaY
    let cameraSceneY = boatWaterY + eyeClearance
    let verticalShift = rawSceneEye.y - cameraSceneY

    var shiftMatrix = matrix_identity_float4x4
    shiftMatrix.columns.3 = SIMD4<Float>(
      rawSceneEye.x - playerXZ.x,
      verticalShift,
      rawSceneEye.z - playerXZ.y,
      1.0)
    let sceneToWorld = navInverse * shiftMatrix

    let moonCenter = StarseaNavigationConfig.moonStopCenter
    var uniforms = StarseaUniforms(
      viewCount: UInt32(max(context.viewData.viewCount, 1)),
      themeIndex: zoneTheme.shaderIndex,
      time: animationTime,
      boatSignedSpeed: smoothedSignedSpeed,
      cameraScene: SIMD4<Float>(playerXZ.x, cameraSceneY, playerXZ.y, eyeClearance),
      boatPositionAndYaw: SIMD4<Float>(boatCenterXZ.x, boatWaterY, boatCenterXZ.y, boatYaw),
      boatForwardAndWake: SIMD4<Float>(
        boatFwd.x, boatFwd.y, smoothedSignedSpeed, smoothedWakeIntensity),
      boatRightAndTilt: SIMD4<Float>(boatRight.x, boatRight.y, wavePitch, waveRoll),
      moonPositionAndRadius: SIMD4<Float>(
        moonCenter.x, moonCenter.y, moonCenter.z, StarseaNavigationConfig.moonLagoonRadius),
      sceneToWorld: sceneToWorld
    )

    var vpMatrices = context.viewData.viewProjectionMatrices
    if vpMatrices.isEmpty {
      vpMatrices = [matrix_identity_float4x4]
    }

    encodeAllPasses(
      encoder: encoder,
      uniforms: &uniforms,
      viewProjectionMatrices: vpMatrices,
      deltaTime: frameDt)

    publishLiveStatus(playerXZ: playerXZ, eyeClearance: eyeClearance, now: context.time)
  }

  /// Multi-pass Quadtree-culled GPU draw sequence.
  func encodeAllPasses(
    encoder: MTLRenderCommandEncoder,
    uniforms: inout StarseaUniforms,
    viewProjectionMatrices: [simd_float4x4],
    deltaTime: Float = 1.0 / 90.0
  ) {
    let uniformStride = MemoryLayout<StarseaUniforms>.stride
    let cameraXZ = SIMD2<Float>(uniforms.cameraScene.x, uniforms.cameraScene.z)
    let clipFromScene = viewProjectionMatrices.map { $0 * uniforms.sceneToWorld }

    // 0. Update 5-level Spatial Quadtree (stereo frustum culling + parcel-locked hysteresis LOD)
    lastTileStats = quadtree.update(
      cameraXZ: cameraXZ,
      deltaTime: deltaTime,
      clipFromScene: clipFromScene)

    for i in 0..<StarseaQuadtree.leafCount {
      visibleTileFlags[i] = false
    }

    // Stream visible Quadtree tile instances into the current triple-buffer ring slot
    let slot = frameRingSlot
    frameRingSlot = (frameRingSlot + 1) % StarseaBuiltScene.maxFramesInFlight

    let highStarBuf = scene.highStarRingBuffers[slot]
    let compactStarBuf = scene.compactStarRingBuffers[slot]
    let microStarBuf = scene.microStarRingBuffers[slot]
    let softStarBuf = scene.softStarRingBuffers[slot]
    let glowBuf = scene.glowRingBuffers[slot]
    let clarityBuf = scene.clarityRingBuffers[slot]

    let highDst = highStarBuf.contents().assumingMemoryBound(to: StarseaStarInstance.self)
    let compactDst = compactStarBuf.contents().assumingMemoryBound(to: StarseaStarInstance.self)
    let microDst = microStarBuf.contents().assumingMemoryBound(to: StarseaStarInstance.self)
    let softDst = softStarBuf.contents().assumingMemoryBound(to: StarseaSoftStarInstance.self)
    let glowDst = glowBuf.contents().assumingMemoryBound(to: StarseaGlowInstance.self)
    let clarityDst = clarityBuf.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    _ = Self.copySlice(quadtree.packedClarity, to: clarityDst, offset: 0)

    var highCount = 0
    var compactCount = 0
    var microCount = 0
    var softCount = 0
    var glowCount = 0

    for tileIdx in quadtree.visibleLeafIndices {
      visibleTileFlags[tileIdx] = true
      let bucket = scene.tileBuckets[tileIdx]
      let lod = quadtree.leafLODs[tileIdx]

      switch lod {
      case .nearHigh:
        highCount = Self.copySlice(bucket.nearHigh3D, to: highDst, offset: highCount)
        compactCount = Self.copySlice(bucket.nearCompact3D, to: compactDst, offset: compactCount)
        microCount = Self.copySlice(bucket.nearMicro3D, to: microDst, offset: microCount)
        glowCount = Self.copySlice(bucket.nearGlows, to: glowDst, offset: glowCount)

      case .midBalanced:
        compactCount = Self.copySlice(bucket.midCompact3D, to: compactDst, offset: compactCount)
        softCount = Self.copySlice(bucket.midSoftSprites, to: softDst, offset: softCount)
        glowCount = Self.copySlice(bucket.midGlows, to: glowDst, offset: glowCount)

      case .farSoft:
        softCount = Self.copySlice(bucket.farSoftSprites, to: softDst, offset: softCount)
      }
    }

    let moonVisible = StarseaFrustum.isVisible(
      bounds: scene.crescentMoonStop.bounds.expandedHorizontally(by: 14.0),
      clipFromScene: clipFromScene)
    if moonVisible {
      glowCount = Self.copySlice(scene.globalLagoonGlows, to: glowDst, offset: glowCount)
    }

    func bindVP(index: Int) {
      viewProjectionMatrices.withUnsafeBytes { bytes in
        if let base = bytes.baseAddress, bytes.count > 0 {
          encoder.setVertexBytes(base, length: bytes.count, index: index)
        }
      }
    }

    func bindTileClarityFragment(index: Int) {
      encoder.setFragmentBuffer(clarityBuf, offset: 0, index: index)
    }

    func bindTileClarityVertex(index: Int) {
      encoder.setVertexBuffer(clarityBuf, offset: 0, index: index)
    }

    // 1. Celestial Sky Dome & 360° Horizon Cloud Bank
    encoder.pushDebugGroup("Starsea Sky Dome")
    encoder.setRenderPipelineState(skyPipeline)
    encoder.setDepthStencilState(opaqueDepthState)
    encoder.setCullMode(.none)
    encoder.setVertexBuffer(scene.skyDome.vertexBuffer, offset: 0, index: 0)
    encoder.setVertexBytes(&uniforms, length: uniformStride, index: 1)
    bindVP(index: 2)
    encoder.setFragmentBytes(&uniforms, length: uniformStride, index: 0)
    encoder.drawIndexedPrimitives(
      type: .triangle,
      indexCount: scene.skyDome.indexCount,
      indexType: .uint32,
      indexBuffer: scene.skyDome.indexBuffer,
      indexBufferOffset: 0)
    encoder.popDebugGroup()

    // 2. Frustum-Culled World Landmarks, Dual-LOD Islets & Player Boat
    encoder.pushDebugGroup("Starsea Landmarks & Boat")
    encoder.setRenderPipelineState(scenePipeline)
    encoder.setDepthStencilState(opaqueDepthState)
    encoder.setCullMode(.none)
    encoder.setVertexBytes(&uniforms, length: uniformStride, index: 1)
    bindVP(index: 2)
    encoder.setFragmentBytes(&uniforms, length: uniformStride, index: 0)

    encoder.setVertexBuffer(scene.skyHorizonBackdrop.vertexBuffer, offset: 0, index: 0)
    encoder.drawIndexedPrimitives(
      type: .triangle,
      indexCount: scene.skyHorizonBackdrop.indexCount,
      indexType: .uint32,
      indexBuffer: scene.skyHorizonBackdrop.indexBuffer,
      indexBufferOffset: 0)

    if moonVisible {
      let m = scene.crescentMoonStop.mesh
      encoder.setVertexBuffer(m.vertexBuffer, offset: 0, index: 0)
      encoder.drawIndexedPrimitives(
        type: .triangle,
        indexCount: m.indexCount,
        indexType: .uint32,
        indexBuffer: m.indexBuffer,
        indexBufferOffset: 0)
    }

    for (iIdx, islet) in scene.isletLODs.enumerated() {
      let padded = islet.bounds.expandedHorizontally(by: 6.0)
      guard StarseaFrustum.isVisible(bounds: padded, clipFromScene: clipFromScene) else {
        continue
      }
      // Independent islet hysteresis (`122m` enter high / `138m` exit to low) keeps mid-to-far
      // islands (up to ~130m, e.g. Islet #10 in IMG_0456) rich with full multi-puff groves & landmarks!
      let distToEdge = max(0.0, simd_distance(cameraXZ, islet.centerXZ) - islet.radius)
      let prevLow = (iIdx < isletUseLowLOD.count) ? isletUseLowLOD[iIdx] : false
      let useLow: Bool
      if prevLow {
        useLow = distToEdge > 122.0
      } else {
        useLow = distToEdge > 138.0
      }
      if iIdx < isletUseLowLOD.count { isletUseLowLOD[iIdx] = useLow }
      let mesh = useLow ? islet.lowMesh : islet.highMesh
      encoder.setVertexBuffer(mesh.vertexBuffer, offset: 0, index: 0)
      encoder.drawIndexedPrimitives(
        type: .triangle,
        indexCount: mesh.indexCount,
        indexType: .uint32,
        indexBuffer: mesh.indexBuffer,
        indexBufferOffset: 0)
    }

    encoder.setVertexBuffer(scene.playerBoat.vertexBuffer, offset: 0, index: 0)
    encoder.drawIndexedPrimitives(
      type: .triangle,
      indexCount: scene.playerBoat.indexCount,
      indexType: .uint32,
      indexBuffer: scene.playerBoat.indexBuffer,
      indexBufferOffset: 0)
    encoder.popDebugGroup()

    // 3. Luminous Starsea Ocean Surface (driven by world-space Quadtree tile clarity map!)
    encoder.pushDebugGroup("Starsea Ocean Surface")
    encoder.setRenderPipelineState(waterPipeline)
    encoder.setDepthStencilState(opaqueDepthState)
    encoder.setCullMode(.none)
    encoder.setVertexBuffer(scene.oceanGrid.vertexBuffer, offset: 0, index: 0)
    encoder.setVertexBytes(&uniforms, length: uniformStride, index: 1)
    bindVP(index: 2)
    encoder.setFragmentBytes(&uniforms, length: uniformStride, index: 0)
    bindTileClarityFragment(index: 1)
    encoder.drawIndexedPrimitives(
      type: .triangle,
      indexCount: scene.oceanGrid.indexCount,
      indexType: .uint32,
      indexBuffer: scene.oceanGrid.indexBuffer,
      indexBufferOffset: 0)
    encoder.popDebugGroup()

    // 4a. Near & Mid Quadtree Tiles: True Watertight 3D Plump 5-Pointed Stars (High + Compact + Micro)
    if highCount > 0 || compactCount > 0 || microCount > 0 {
      encoder.pushDebugGroup("Starsea Quadtree 3D Stars")
      encoder.setRenderPipelineState(starPipeline)
      encoder.setDepthStencilState(opaqueDepthState)
      encoder.setFrontFacing(.counterClockwise)
      encoder.setCullMode(.back)
      encoder.setVertexBytes(&uniforms, length: uniformStride, index: 2)
      bindVP(index: 3)
      encoder.setFragmentBytes(&uniforms, length: uniformStride, index: 0)

      if highCount > 0 {
        encoder.setVertexBuffer(scene.plumpStarMeshHigh.vertexBuffer, offset: 0, index: 0)
        encoder.setVertexBuffer(highStarBuf, offset: 0, index: 1)
        encoder.drawIndexedPrimitives(
          type: .triangle,
          indexCount: scene.plumpStarMeshHigh.indexCount,
          indexType: .uint32,
          indexBuffer: scene.plumpStarMeshHigh.indexBuffer,
          indexBufferOffset: 0,
          instanceCount: highCount)
      }

      if compactCount > 0 {
        encoder.setVertexBuffer(scene.plumpStarMeshCompact.vertexBuffer, offset: 0, index: 0)
        encoder.setVertexBuffer(compactStarBuf, offset: 0, index: 1)
        encoder.drawIndexedPrimitives(
          type: .triangle,
          indexCount: scene.plumpStarMeshCompact.indexCount,
          indexType: .uint32,
          indexBuffer: scene.plumpStarMeshCompact.indexBuffer,
          indexBufferOffset: 0,
          instanceCount: compactCount)
      }

      if microCount > 0 {
        encoder.setVertexBuffer(scene.plumpStarMeshMicro.vertexBuffer, offset: 0, index: 0)
        encoder.setVertexBuffer(microStarBuf, offset: 0, index: 1)
        encoder.drawIndexedPrimitives(
          type: .triangle,
          indexCount: scene.plumpStarMeshMicro.indexCount,
          indexType: .uint32,
          indexBuffer: scene.plumpStarMeshMicro.indexBuffer,
          indexBufferOffset: 0,
          instanceCount: microCount)
      }
      encoder.popDebugGroup()
    }

    // 5. Near & Mid Quadtree Tiles: Handcrafted Floating Sea Curios
    encoder.pushDebugGroup("Starsea Quadtree Curios")
    encoder.setRenderPipelineState(toyPipeline)
    encoder.setDepthStencilState(opaqueDepthState)
    encoder.setCullMode(.none)
    encoder.setVertexBytes(&uniforms, length: uniformStride, index: 2)
    bindVP(index: 3)
    encoder.setFragmentBytes(&uniforms, length: uniformStride, index: 0)
    for group in scene.toyGroups {
      let curioBuf = group.ringBuffers[slot]
      let dst = curioBuf.contents().assumingMemoryBound(to: StarseaToyInstance.self)
      var count = 0
      for (i, inst) in group.instances.enumerated() {
        let tIdx = group.tileIndices[i]
        if visibleTileFlags[tIdx] && quadtree.leafLODs[tIdx] != .farSoft {
          dst[count] = inst
          count += 1
        }
      }
      if count > 0 {
        encoder.setVertexBuffer(group.mesh.vertexBuffer, offset: 0, index: 0)
        encoder.setVertexBuffer(curioBuf, offset: 0, index: 1)
        encoder.drawIndexedPrimitives(
          type: .triangle,
          indexCount: group.mesh.indexCount,
          indexType: .uint32,
          indexBuffer: group.mesh.indexBuffer,
          indexBufferOffset: 0,
          instanceCount: count)
      }
    }
    encoder.popDebugGroup()

    // 4b. Mid & Far Quadtree Tiles: Analytic Anti-Aliased & Softly Defocused 5-Pointed Star Sprites
    if softCount > 0 {
      encoder.pushDebugGroup("Starsea Soft-Focus Far Stars")
      encoder.setRenderPipelineState(softStarPipeline)
      encoder.setDepthStencilState(softDepthReadOnlyState)
      encoder.setCullMode(.none)
      encoder.setVertexBuffer(softStarBuf, offset: 0, index: 0)
      encoder.setVertexBytes(&uniforms, length: uniformStride, index: 1)
      bindVP(index: 2)
      bindTileClarityVertex(index: 3)
      encoder.setFragmentBytes(&uniforms, length: uniformStride, index: 0)
      encoder.drawPrimitives(
        type: .triangle,
        vertexStart: 0,
        vertexCount: 6,
        instanceCount: softCount)
      encoder.popDebugGroup()
    }

    // 6. Near/Mid Optical Starlight Bloom Halos & Lagoon Stardust
    if glowCount > 0 {
      encoder.pushDebugGroup("Starsea Starlight Glow")
      encoder.setRenderPipelineState(glowPipeline)
      encoder.setDepthStencilState(softDepthReadOnlyState)
      encoder.setCullMode(.none)
      encoder.setVertexBuffer(glowBuf, offset: 0, index: 0)
      encoder.setVertexBytes(&uniforms, length: uniformStride, index: 1)
      bindVP(index: 2)
      encoder.drawPrimitives(
        type: .triangle,
        vertexStart: 0,
        vertexCount: 6,
        instanceCount: glowCount)
      encoder.popDebugGroup()
    }
  }

  // MARK: - Helpers

  @inline(__always)
  private static func copySlice<T>(
    _ src: [T],
    to dst: UnsafeMutablePointer<T>,
    offset: Int
  ) -> Int {
    let count = src.count
    guard count > 0 else { return offset }
    src.withUnsafeBufferPointer { buf in
      if let base = buf.baseAddress {
        dst.advanced(by: offset).update(from: base, count: count)
      }
    }
    return offset + count
  }

  private func averageEyePosition(from transforms: [simd_float4x4]) -> SIMD3<Float> {
    guard !transforms.isEmpty else { return .zero }
    var sum = SIMD3<Float>.zero
    for t in transforms {
      sum += SIMD3<Float>(t.columns.3.x, t.columns.3.y, t.columns.3.z)
    }
    return sum / Float(transforms.count)
  }

  private func publishLiveStatus(playerXZ: SIMD2<Float>, eyeClearance: Float, now: Float) {
    guard let statusSink, now - lastStatusPublishTime >= 0.35 else { return }
    lastStatusPublishTime = now

    let moonXZ = SIMD2<Float>(
      StarseaNavigationConfig.moonStopCenter.x,
      StarseaNavigationConfig.moonStopCenter.z)
    var nearestName = "月亮驿站"
    var nearestDist = max(0, simd_length(playerXZ - moonXZ) - 6.0)

    for islet in StarseaSceneBuilder.islets {
      let d = max(0, simd_length(playerXZ - islet.centerXZ) - islet.radius)
      if d < nearestDist {
        nearestDist = d
        nearestName = "#\(islet.index) \(islet.name)"
      }
    }

    let speedText = String(format: "%.1f m/s", abs(smoothedSignedSpeed))
    let heightText = String(format: "%.2f m", eyeClearance)
    let distText = String(format: "%.0f m", nearestDist)
    let msaaText = preferredRasterSampleCount > 1 ? "\(preferredRasterSampleCount)xMSAA" : "1x"
    statusSink(
      "\(zoneTheme.displayName) · 船速 \(speedText) · 离海 \(heightText) · 四叉树地块(近\(lastTileStats.nearTiles)/中\(lastTileStats.midTiles)/远\(lastTileStats.farTiles) · \(msaaText)) · 最近：\(nearestName)（\(distText)）"
    )
  }

  private static func wrapAngle(_ angle: Float) -> Float {
    var v = fmod(angle, Float.pi * 2.0)
    if v > Float.pi { v -= Float.pi * 2.0 }
    if v < -Float.pi { v += Float.pi * 2.0 }
    return v
  }

  private enum PipelineBlendMode {
    case opaque
    case premultipliedAlpha
    case additive
  }

  private static func makePipeline(
    device: MTLDevice,
    library: MTLLibrary,
    vertex: String,
    fragment: String,
    maxViewCount: Int,
    sampleCount: Int,
    blendMode: PipelineBlendMode
  ) throws -> MTLRenderPipelineState {
    guard let vFn = library.makeFunction(name: vertex) else {
      throw NSError(
        domain: "StarseaRenderer",
        code: 1,
        userInfo: [NSLocalizedDescriptionKey: "Missing vertex shader \(vertex)"])
    }
    guard let fFn = library.makeFunction(name: fragment) else {
      throw NSError(
        domain: "StarseaRenderer",
        code: 2,
        userInfo: [NSLocalizedDescriptionKey: "Missing fragment shader \(fragment)"])
    }

    let desc = MTLRenderPipelineDescriptor()
    desc.vertexFunction = vFn
    desc.fragmentFunction = fFn
    desc.rasterSampleCount = max(sampleCount, 1)
    desc.colorAttachments[0].pixelFormat = .rgba16Float
    desc.depthAttachmentPixelFormat = .depth32Float
    desc.maxVertexAmplificationCount = max(maxViewCount, 1)

    if let att = desc.colorAttachments[0] {
      switch blendMode {
      case .opaque:
        att.isBlendingEnabled = false
      case .premultipliedAlpha:
        att.isBlendingEnabled = true
        att.rgbBlendOperation = .add
        att.alphaBlendOperation = .add
        att.sourceRGBBlendFactor = .one
        att.destinationRGBBlendFactor = .oneMinusSourceAlpha
        att.sourceAlphaBlendFactor = .one
        att.destinationAlphaBlendFactor = .oneMinusSourceAlpha
      case .additive:
        att.isBlendingEnabled = true
        att.rgbBlendOperation = .add
        att.alphaBlendOperation = .add
        att.sourceRGBBlendFactor = .one
        att.destinationRGBBlendFactor = .one
        att.sourceAlphaBlendFactor = .one
        att.destinationAlphaBlendFactor = .oneMinusSourceAlpha
      }
    }

    return try device.makeRenderPipelineState(descriptor: desc)
  }
}
