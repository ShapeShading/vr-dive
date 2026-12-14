import Metal
import simd

/// 64-byte 16-byte-aligned uniform block shared with `BianchiPinkallShaders.metal`.
struct BianchiPinkallUniforms {
  var time: Float
  var flowPhase: Float
  var morphPhase: Float
  var baseScale: Float

  var layerCount: UInt32
  var fiberCount: UInt32
  var petalRingCount: UInt32
  var particlesPerCurve: UInt32

  var worldScale: Float
  var accentScaleMultiplier: Float
  var sceneOffsetX: Float
  var sceneOffsetY: Float

  var sceneOffsetZ: Float
  var tiltAngle: Float
  var petalCount: Float
  var reserved0: Float = 0
}

final class BianchiPinkallRenderer: VisualPatternController {
  let identifier: VisualPatternKind = .bianchiPinkallTorus
  let preferredClearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
  let preferredRasterSampleCount: Int

  private let pipelineState: MTLRenderPipelineState
  private let depthStencilState: MTLDepthStencilState
  private let meshVertexBuffer: MTLBuffer
  private let meshIndexBuffer: MTLBuffer
  private let meshIndexCount: Int
  private let maxViewCount: Int

  // 48 pairwise-disjoint Villarceau Hopf fiber circles + 18 4-petal holonomy cross-section rings
  // = 66 closed curves x 420 particles = 27,720 particles
  static let fiberCount: Int = 48
  static let petalRingCount: Int = 18
  static let totalCurves: Int = fiberCount + petalRingCount
  static let particlesPerCurve: Int = 420
  static let totalParticles: Int = totalCurves * particlesPerCurve

  private let particleFlowRate: Float = 0.130  // ~0.82 rad/s swift flow along fibers & flower rings
  private let morphRate: Float = 0.052         // ~15.7x slower S^2 flower wave & 4D SO(4) breathing

  private var flowPhase: Float = 0.0
  private var morphPhase: Float = 0.0
  private var lastSimulationTime: Float?

  init(device: MTLDevice, library: MTLLibrary, maxViewCount: Int) throws {
    self.maxViewCount = max(1, maxViewCount)
    let sampleCount = MultisampleSupport.resolvedSampleCount(for: device, requested: 4)
    self.preferredRasterSampleCount = sampleCount

    pipelineState = try BianchiPinkallRenderer.makePipelineState(
      device: device,
      library: library,
      maxViewCount: self.maxViewCount,
      sampleCount: sampleCount
    )
    depthStencilState = BianchiPinkallRenderer.makeDepthStencilState(device: device)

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
    morphPhase = fmod(morphPhase + dt * morphRate * speed, Float.pi * 400.0)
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
    var uniforms = BianchiPinkallUniforms(
      time: context.time,
      flowPhase: flowPhase,
      morphPhase: morphPhase,
      baseScale: 0.022,
      layerCount: UInt32(viewCount),
      fiberCount: UInt32(Self.fiberCount),
      petalRingCount: UInt32(Self.petalRingCount),
      particlesPerCurve: UInt32(Self.particlesPerCurve),
      worldScale: 3.25,
      accentScaleMultiplier: 1.48,
      sceneOffsetX: 0.0,
      sceneOffsetY: 1.68,
      sceneOffsetZ: -6.4,
      tiltAngle: 0.52,
      petalCount: 5.0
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

    encoder.setVertexBytes(&uniforms, length: MemoryLayout<BianchiPinkallUniforms>.stride, index: 1)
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
    encoder.setFragmentBytes(&uniforms, length: MemoryLayout<BianchiPinkallUniforms>.stride, index: 0)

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

extension BianchiPinkallRenderer {
  fileprivate static func makePipelineState(
    device: MTLDevice,
    library: MTLLibrary,
    maxViewCount: Int,
    sampleCount: Int
  ) throws -> MTLRenderPipelineState {
    let descriptor = MTLRenderPipelineDescriptor()
    descriptor.vertexFunction = library.makeFunction(name: "bianchiPinkallVertex")
    descriptor.fragmentFunction = library.makeFunction(name: "bianchiPinkallFragment")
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
