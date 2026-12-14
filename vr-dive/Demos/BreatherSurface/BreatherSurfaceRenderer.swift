import Metal
import simd

/// 64-byte 16-byte-aligned uniform block shared with `BreatherSurfaceShaders.metal`.
struct BreatherSurfaceUniforms {
  var time: Float
  var flowPhase: Float
  var morphPhase: Float
  var baseScale: Float

  var layerCount: UInt32
  var ribCurveCount: UInt32
  var meridianCurveCount: UInt32
  var particlesPerCurve: UInt32

  var worldScale: Float
  var accentScaleMultiplier: Float
  var sceneOffsetX: Float
  var sceneOffsetY: Float

  var sceneOffsetZ: Float
  var yawAngle: Float
  var pitchAngle: Float
  var reserved0: Float = 0
}

final class BreatherSurfaceRenderer: VisualPatternController {
  let identifier: VisualPatternKind = .breatherSurface
  let preferredClearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
  let preferredRasterSampleCount: Int

  private let pipelineState: MTLRenderPipelineState
  private let depthStencilState: MTLDepthStencilState
  private let meshVertexBuffer: MTLBuffer
  private let meshIndexBuffer: MTLBuffer
  private let meshIndexCount: Int
  private let maxViewCount: Int

  // 36 closed 6-lobed star-cathedral transverse ribs + 24 helical longitudinal meridians = 60 curves x 480 = 28,800 particles
  static let ribCurveCount: Int = 36
  static let meridianCurveCount: Int = 24
  static let particlesPerCurve: Int = 480
  static let totalParticles: Int = (ribCurveCount + meridianCurveCount) * particlesPerCurve

  private let particleFlowRate: Float = 0.085  // fast particle circulation along ribs & meridians
  private let surfaceMorphRate: Float = 0.16   // slow Bäcklund breather wave & helical torsion drift

  private var flowPhase: Float = 0.0
  private var morphPhase: Float = 0.0
  private var lastSimulationTime: Float?

  init(device: MTLDevice, library: MTLLibrary, maxViewCount: Int) throws {
    self.maxViewCount = max(1, maxViewCount)
    let sampleCount = MultisampleSupport.resolvedSampleCount(for: device, requested: 4)
    self.preferredRasterSampleCount = sampleCount

    pipelineState = try BreatherSurfaceRenderer.makePipelineState(
      device: device,
      library: library,
      maxViewCount: self.maxViewCount,
      sampleCount: sampleCount
    )
    depthStencilState = BreatherSurfaceRenderer.makeDepthStencilState(device: device)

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
    morphPhase = fmod(morphPhase + dt * surfaceMorphRate * speed, Float.pi * 400.0)
  }

  func resetToInitialState() {
    flowPhase = 0.0
    morphPhase = 0.0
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
    var uniforms = BreatherSurfaceUniforms(
      time: context.time,
      flowPhase: flowPhase,
      morphPhase: morphPhase,
      baseScale: 0.022,
      layerCount: UInt32(viewCount),
      ribCurveCount: UInt32(Self.ribCurveCount),
      meridianCurveCount: UInt32(Self.meridianCurveCount),
      particlesPerCurve: UInt32(Self.particlesPerCurve),
      worldScale: 1.68,
      accentScaleMultiplier: 1.48,
      sceneOffsetX: 0.0,
      sceneOffsetY: 1.65,
      sceneOffsetZ: -6.8,
      yawAngle: 0.52,
      pitchAngle: 0.18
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

    encoder.setVertexBytes(&uniforms, length: MemoryLayout<BreatherSurfaceUniforms>.stride, index: 1)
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
    encoder.setFragmentBytes(&uniforms, length: MemoryLayout<BreatherSurfaceUniforms>.stride, index: 0)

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

extension BreatherSurfaceRenderer {
  fileprivate static func makePipelineState(
    device: MTLDevice,
    library: MTLLibrary,
    maxViewCount: Int,
    sampleCount: Int
  ) throws -> MTLRenderPipelineState {
    let descriptor = MTLRenderPipelineDescriptor()
    descriptor.vertexFunction = library.makeFunction(name: "breatherSurfaceVertex")
    descriptor.fragmentFunction = library.makeFunction(name: "breatherSurfaceFragment")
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
