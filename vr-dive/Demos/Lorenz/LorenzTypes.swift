import simd

struct LorenzParticleState {
  var positionAndScale: SIMD4<Float>
  var seedAndPhase: SIMD4<Float>
}
