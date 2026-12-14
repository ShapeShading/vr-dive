import Metal
import simd

/// 64-byte 16-byte-aligned uniform block shared with `EnneperMinimalShaders.metal`.
struct EnneperMinimalUniforms {
  var time: Float
  var flowPhase: Float
  var bonnetPhase: Float
  var baseScale: Float

  var layerCount: UInt32
  var seamLoopCount: UInt32
  var radialLoopCount: UInt32
  var particlesPerCurve: UInt32

  var worldScale: Float
  var accentScaleMultiplier: Float
  var sceneOffsetX: Float
  var sceneOffsetY: Float

  var sceneOffsetZ: Float
  var tiltAngle: Float
  var yawRatePhase: Float
  var reserved0: Float = 0
}

final class EnneperMinimalRenderer: VisualPatternController {
  let identifier: VisualPatternKind = .enneperMinimal
  let preferredClearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
  let preferredRasterSampleCount: Int

  private let pipelineState: MTLRenderPipelineState
  private let depthStencilState: MTLDepthStencilState
  private let meshVertexBuffer: MTLBuffer
  private let meshIndexBuffer: MTLBuffer
  private let meshIndexCount: Int
  private let maxViewCount: Int

  // Order-2 Weierstrass-Bonnet Associate Minimal Surface (H == 0 everywhere, 6 saddle arches):
  // 32 closed 6-wave minimal seam rings + 30 closed radial-petal geodesic loops
  // = 62 curves x 420 particles = 26,040 particles
  static let seamLoopCount: Int = 32
  static let radialLoopCount: Int = 30
  static let totalCurves: Int = seamLoopCount + radialLoopCount
  static let particlesPerCurve: Int = 420
  static let totalParticles: Int = totalCurves * particlesPerCurve

  private let particleFlowRate: Float = 0.115  // swift crystal circulation along minimal seam loops & ribs
  private let bonnetBendRate: Float = 0.075    // slow isometric Weierstrass-Bonnet bending (zero stretching!)
  private let slowYawRate: Float = 0.032

  private var flowPhase: Float = 0.0
  private var bonnetPhase: Float = 0.0
  private var yawPhase: Float = 0.0
  private var lastSimulationTime: Float?

  init(device: MTLDevice, library: MTLLibrary, maxViewCount: Int) throws {
    self.maxViewCount = max(1, maxViewCount)
    let sampleCount = MultisampleSupport.resolvedSampleCount(for: device, requested: 4)
    self.preferredRasterSampleCount = sampleCount

    pipelineState = try EnneperMinimalRenderer.makePipelineState(
      device: device,
      library: library,
      maxViewCount: self.maxViewCount,
      sampleCount: sampleCount
    )
    depthStencilState = EnneperMinimalRenderer.makeDepthStencilState(device: device)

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
    bonnetPhase = fmod(bonnetPhase + dt * bonnetBendRate * speed, Float.pi * 400.0)
    yawPhase = fmod(yawPhase + dt * slowYawRate * speed, Float.pi * 400.0)
  }

  func resetToInitialState() {
    flowPhase = 0.0
    bonnetPhase = 0.0
    yawPhase = 0.0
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
    var uniforms = EnneperMinimalUniforms(
      time: context.time,
      flowPhase: flowPhase,
      bonnetPhase: bonnetPhase,
      baseScale: 0.022,
      layerCount: UInt32(viewCount),
      seamLoopCount: UInt32(Self.seamLoopCount),
      radialLoopCount: UInt32(Self.radialLoopCount),
      particlesPerCurve: UInt32(Self.particlesPerCurve),
      worldScale: 6.10,
      accentScaleMultiplier: 1.48,
      sceneOffsetX: 0.0,
      sceneOffsetY: 1.65,
      sceneOffsetZ: -6.5,
      tiltAngle: 0.54,
      yawRatePhase: yawPhase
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

    encoder.setVertexBytes(&uniforms, length: MemoryLayout<EnneperMinimalUniforms>.stride, index: 1)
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
    encoder.setFragmentBytes(&uniforms, length: MemoryLayout<EnneperMinimalUniforms>.stride, index: 0)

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

extension EnneperMinimalRenderer {
  fileprivate static func makePipelineState(
    device: MTLDevice,
    library: MTLLibrary,
    maxViewCount: Int,
    sampleCount: Int
  ) throws -> MTLRenderPipelineState {
    let descriptor = MTLRenderPipelineDescriptor()
    descriptor.vertexFunction = library.makeFunction(name: "enneperMinimalVertex")
    descriptor.fragmentFunction = library.makeFunction(name: "enneperMinimalFragment")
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
