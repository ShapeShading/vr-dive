import Metal
import simd

final class AizawaRenderer: VisualPatternController {
  let identifier: VisualPatternKind = .aizawaAttractor
  let preferredClearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
  let preferredRasterSampleCount: Int

  private let objectPipelineState: MTLRenderPipelineState
  private let depthStencilState: MTLDepthStencilState
  private let meshVertexBuffer: MTLBuffer
  private let meshIndexBuffer: MTLBuffer
  private let meshIndexCount: Int
  private let trajectoryRingBuffer: MTLBuffer
  private let trajectoryEngine: AttractorTrajectoryEngine
  private let particleCount: Int
  private let maxViewCount: Int

  init(device: MTLDevice, library: MTLLibrary, particleCount: Int, maxViewCount: Int) throws {
    self.particleCount = max(1, particleCount)
    self.maxViewCount = max(1, maxViewCount)
    let sampleCount = MultisampleSupport.resolvedSampleCount(for: device, requested: 4)
    self.preferredRasterSampleCount = sampleCount

    objectPipelineState = try AizawaRenderer.makeObjectPipelineState(
      device: device,
      library: library,
      maxViewCount: self.maxViewCount,
      sampleCount: sampleCount
    )
    depthStencilState = AizawaRenderer.makeDepthStencilState(device: device)

    let geometry = MeshGeometryFactory.makeStreamlinedCrystal(device: device)
    meshVertexBuffer = geometry.vertexBuffer
    meshIndexBuffer = geometry.indexBuffer
    meshIndexCount = geometry.indexCount

    let config = AttractorSystemConfig.aizawa(
      a: 0.95,
      b: 0.7,
      c: 0.6,
      d: 3.5,
      e: 0.25,
      f: 0.1,
      worldScale: 4.8
    )
    let ringNodeCount = config.streamCount * config.ringCapacity
    guard
      let ringBuffer = device.makeBuffer(
        length: MemoryLayout<AttractorRingNode>.stride * ringNodeCount,
        options: [.storageModeShared]
      )
    else {
      throw NSError(domain: "AizawaRenderer", code: -1)
    }
    trajectoryRingBuffer = ringBuffer
    let ringPtr = ringBuffer.contents().bindMemory(
      to: AttractorRingNode.self,
      capacity: ringNodeCount
    )
    trajectoryEngine = AttractorTrajectoryEngine(
      config: config,
      totalParticles: self.particleCount,
      initialStorage: ringPtr
    )
  }

  func updateSimulation(_ context: PatternSimulationContext) {
    let ringPtr = trajectoryRingBuffer.contents().bindMemory(
      to: AttractorRingNode.self,
      capacity: trajectoryEngine.totalRingNodeCount
    )
    trajectoryEngine.update(
      currentTime: context.time,
      speedMultiplier: context.speedMultiplier,
      storage: ringPtr
    )
  }

  func resetToInitialState() {
    let ringPtr = trajectoryRingBuffer.contents().bindMemory(
      to: AttractorRingNode.self,
      capacity: trajectoryEngine.totalRingNodeCount
    )
    trajectoryEngine.reset(into: ringPtr)
  }

  func encodeFrame(encoder: MTLRenderCommandEncoder, context: PatternRenderContext) {
    encoder.setRenderPipelineState(objectPipelineState)
    encoder.setDepthStencilState(depthStencilState)
    encoder.setCullMode(.back)
    encoder.setFrontFacing(.counterClockwise)

    encoder.setVertexBuffer(meshVertexBuffer, offset: 0, index: 0)
    encoder.setVertexBuffer(trajectoryRingBuffer, offset: 0, index: 1)

    context.applyViewConfiguration(on: encoder)

    let viewCount = max(context.viewData.viewCount, 1)
    var uniforms = trajectoryEngine.makeStreamUniforms(
      time: context.time,
      layerCount: viewCount
    )

    let navTransform = context.patternNavigationTransform
    var viewMatrices = context.viewData.viewProjectionMatrices.map { $0 * navTransform }
    if viewMatrices.isEmpty {
      viewMatrices = [navTransform]
    }

    let invNav = navTransform.inverse
    var eyePositions: [SIMD4<Float>] = context.viewData.viewToWorldTransforms.map { viewToWorld in
      let worldEye = viewToWorld.columns.3
      let localEye = invNav * SIMD4<Float>(worldEye.x, worldEye.y, worldEye.z, 1.0)
      return SIMD4<Float>(localEye.x, localEye.y, localEye.z, 1.0)
    }
    if eyePositions.isEmpty {
      let localEye = invNav * SIMD4<Float>(0.0, 0.0, 0.4, 1.0)
      eyePositions = [SIMD4<Float>(localEye.x, localEye.y, localEye.z, 1.0)]
    }

    encoder.setVertexBytes(
      &uniforms,
      length: MemoryLayout<AttractorStreamUniforms>.stride,
      index: 2
    )
    viewMatrices.withUnsafeBytes {
      if let baseAddress = $0.baseAddress, $0.count > 0 {
        encoder.setVertexBytes(baseAddress, length: $0.count, index: 3)
      }
    }
    eyePositions.withUnsafeBytes {
      if let baseAddress = $0.baseAddress, $0.count > 0 {
        encoder.setVertexBytes(baseAddress, length: $0.count, index: 4)
      }
    }
    encoder.setFragmentBytes(
      &uniforms,
      length: MemoryLayout<AttractorStreamUniforms>.stride,
      index: 0
    )

    encoder.drawIndexedPrimitives(
      type: .triangle,
      indexCount: meshIndexCount,
      indexType: .uint16,
      indexBuffer: meshIndexBuffer,
      indexBufferOffset: 0,
      instanceCount: particleCount
    )
  }
}

extension AizawaRenderer {
  fileprivate static func makeObjectPipelineState(
    device: MTLDevice,
    library: MTLLibrary,
    maxViewCount: Int,
    sampleCount: Int
  ) throws -> MTLRenderPipelineState {
    let descriptor = MTLRenderPipelineDescriptor()
    descriptor.vertexFunction = library.makeFunction(name: "aizawaVertexShader")
    descriptor.fragmentFunction = library.makeFunction(name: "aizawaFragmentShader")
    descriptor.colorAttachments[0].pixelFormat = .rgba16Float
    descriptor.colorAttachments[0].isBlendingEnabled = false
    descriptor.depthAttachmentPixelFormat = .depth32Float
    descriptor.rasterSampleCount = max(sampleCount, 1)
    descriptor.inputPrimitiveTopology = .triangle

    let vertexDescriptor = MTLVertexDescriptor()
    vertexDescriptor.attributes[0].format = .float3
    vertexDescriptor.attributes[0].offset = 0
    vertexDescriptor.attributes[0].bufferIndex = 0
    vertexDescriptor.attributes[1].format = .float3
    vertexDescriptor.attributes[1].offset = MemoryLayout<SIMD3<Float>>.stride
    vertexDescriptor.attributes[1].bufferIndex = 0
    vertexDescriptor.layouts[0].stride = MemoryLayout<MeshVertex>.stride
    descriptor.vertexDescriptor = vertexDescriptor
    descriptor.maxVertexAmplificationCount = max(maxViewCount, 1)

    return try device.makeRenderPipelineState(descriptor: descriptor)
  }

  fileprivate static func makeDepthStencilState(device: MTLDevice) -> MTLDepthStencilState {
    let descriptor = MTLDepthStencilDescriptor()
    descriptor.depthCompareFunction = .greater
    descriptor.isDepthWriteEnabled = true
    return device.makeDepthStencilState(descriptor: descriptor)!
  }
}
