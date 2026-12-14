import simd

struct FourWingParticleState {
  var positionAndScale: SIMD4<Float>
  var seedAndPhase: SIMD4<Float>
}
