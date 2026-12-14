import Metal
import simd

/// 64-byte 16-byte-aligned uniform block shared with `MobiusDiskShaders.metal`.
struct MobiusDiskUniforms {
  var time: Float
  var flowPhase: Float
  var mobiusPhase: Float
  var baseScale: Float

  var layerCount: UInt32
  var ringCount: UInt32
  var innerRingParticles: UInt32
  var ringParticleStep: UInt32

  var innerRadius: Float
  var radialStep: Float
  var conformalScale: Float
  var accentScaleMultiplier: Float

  var sceneOffsetX: Float
  var sceneOffsetY: Float
  var sceneOffsetZ: Float
  var diskTilt: Float
}

final class MobiusDiskRenderer: VisualPatternController {
  let identifier: VisualPatternKind = .mobiusDisk
  let preferredClearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
  let preferredRasterSampleCount: Int

  private let pipelineState: MTLRenderPipelineState
  private let depthStencilState: MTLDepthStencilState
  private let meshVertexBuffer: MTLBuffer
  private let meshIndexBuffer: MTLBuffer
  private let meshIndexCount: Int
  private let maxViewCount: Int

  // 52 concentric rings: N_k = 64 + 16 * k => uniform 37.7 mm resting spacing across all 52 rings!
  // Total particles = sum_{k=0}^{51} (64 + 16*k) = 8 * 52 * 59 = 24,544 exact.
  static let ringCount: Int = 52
  static let innerRingParticles: Int = 64
  static let ringParticleStep: Int = 16
  static let totalParticles: Int = 8 * ringCount * (ringCount + 7)

  private let particleFlowRate: Float = 0.11  // base angular circulation cycles/sec
  private let mobiusMorphRate: Float = 0.24   // 3D SO+(4,1) conformal Möbius evolution rate

  private var flowPhase: Float = 0.0
  private var mobiusPhase: Float = 0.0
  private var lastSimulationTime: Float?

  init(device: MTLDevice, library: MTLLibrary, maxViewCount: Int) throws {
    self.maxViewCount = max(1, maxViewCount)
    let sampleCount = MultisampleSupport.resolvedSampleCount(for: device, requested: 4)
    self.preferredRasterSampleCount = sampleCount

    pipelineState = try MobiusDiskRenderer.makePipelineState(
      device: device,
      library: library,
      maxViewCount: self.maxViewCount,
      sampleCount: sampleCount
    )
    depthStencilState = MobiusDiskRenderer.makeDepthStencilState(device: device)

    let geometry = MeshGeometryFactory.makeStreamlinedCrystal(device: device)
    meshVertexBuffer = geometry.vertexBuffer
    meshIndexBuffer = geometry.indexBuffer
    meshIndexCount = geometry.indexCount
  }

  func updateSimulation(_ context: PatternSimulationContext) {
    guard let lastTime = lastSimulationTime else {
      lastSimulationTime = context.time
      return
    }
    lastSimulationTime = context.time
    let dt = min(max(context.time - lastTime, 0.0), 1.0 / 20.0)
    guard dt > 0 else { return }

    let speed = max(context.speedMultiplier, 0.0)
    flowPhase = fmod(flowPhase + dt * particleFlowRate * speed, 1024.0)
    mobiusPhase = fmod(mobiusPhase + dt * mobiusMorphRate * speed, Float.pi * 400.0)
  }

  func resetToInitialState() {
    flowPhase = 0.0
    mobiusPhase = 0.0
    lastSimulationTime = nil
  }

  func encodeFrame(encoder: MTLRenderCommandEncoder, context: PatternRenderContext) {
    encoder.setRenderPipelineState(pipelineState)
    encoder.setDepthStencilState(depthStencilState)
    encoder.setCullMode(.back)
    encoder.setFrontFacing(.counterClockwise)

    encoder.setVertexBuffer(meshVertexBuffer, offset: 0, index: 0)
    context.applyViewConfiguration(on: encoder)

    let viewCount = max(context.viewData.viewCount, 1)
    var uniforms = MobiusDiskUniforms(
      time: context.time,
      flowPhase: flowPhase,
      mobiusPhase: mobiusPhase,
      baseScale: 0.022,
      layerCount: UInt32(viewCount),
      ringCount: UInt32(Self.ringCount),
      innerRingParticles: UInt32(Self.innerRingParticles),
      ringParticleStep: UInt32(Self.ringParticleStep),
      innerRadius: 0.384,
      radialStep: 0.096,
      conformalScale: 3.65,
      accentScaleMultiplier: 1.48,
      sceneOffsetX: 0.0,
      sceneOffsetY: 1.55,
      sceneOffsetZ: -6.6,
      diskTilt: 0.48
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

    encoder.setVertexBytes(&uniforms, length: MemoryLayout<MobiusDiskUniforms>.stride, index: 1)
    viewMatrices.withUnsafeBytes {
      if let baseAddress = $0.baseAddress, $0.count > 0 {
        encoder.setVertexBytes(baseAddress, length: $0.count, index: 2)
      }
    }
    eyePositions.withUnsafeBytes {
      if let baseAddress = $0.baseAddress, $0.count > 0 {
        encoder.setVertexBytes(baseAddress, length: $0.count, index: 3)
      }
    }
    encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MobiusDiskUniforms>.stride, index: 0)

    encoder.drawIndexedPrimitives(
      type: .triangle,
      indexCount: meshIndexCount,
      indexType: .uint16,
      indexBuffer: meshIndexBuffer,
      indexBufferOffset: 0,
      instanceCount: Self.totalParticles
    )
  }
}

extension MobiusDiskRenderer {
  fileprivate static func makePipelineState(
    device: MTLDevice,
    library: MTLLibrary,
    maxViewCount: Int,
    sampleCount: Int
  ) throws -> MTLRenderPipelineState {
    let descriptor = MTLRenderPipelineDescriptor()
    descriptor.vertexFunction = library.makeFunction(name: "mobiusDiskVertex")
    descriptor.fragmentFunction = library.makeFunction(name: "mobiusDiskFragment")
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
