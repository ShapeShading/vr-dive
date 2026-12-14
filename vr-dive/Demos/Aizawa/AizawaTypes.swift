import simd

/// Retained for compatibility with `SimoneOrbit3DRenderer`.
struct AizawaParticleState {
  var positionAndScale: SIMD4<Float>
  var seedAndPhase: SIMD4<Float>
}
