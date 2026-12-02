// RUN: npu-opt %s --split-input-file --verify-diagnostics

func.func @bad_type(%x: tensor<3x131xbf16>) -> tensor<3x131xbf16> {
  // expected-error@+1 {{requires matching positive static FP32 input/output shapes}}
  %y = tvela.silu %x : tensor<3x131xbf16> -> tensor<3x131xbf16>
  return %y : tensor<3x131xbf16>
}
// -----
func.func @implicit_broadcast(%x: tensor<3x131xf32>, %rhs: tensor<131xf32>) -> tensor<3x131xf32> {
  // expected-error@+1 {{requires same-shape elementwise operands; broadcasting must be explicit}}
  %y = tvela.add %x, %rhs : tensor<3x131xf32>, tensor<131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}
// -----
func.func @bad_epsilon(%x: tensor<3x131xf32>, %w: tensor<131xf32>) -> tensor<3x131xf32> {
  // expected-error@+1 {{requires a finite positive epsilon}}
  %y = tvela.rms_norm %x, %w {epsilon = -1.0e-5 : f32} : tensor<3x131xf32>, tensor<131xf32> -> tensor<3x131xf32>
  return %y : tensor<3x131xf32>
}
// -----
func.func @bad_rotary_width(%x: tensor<3x127xf32>, %cos: tensor<127xf32>, %sin: tensor<127xf32>) -> tensor<3x127xf32> {
  // expected-error@+1 {{RoPE requires an even last dimension}}
  %y = tvela.rope %x, %cos, %sin {interleaved = true} : tensor<3x127xf32>, tensor<127xf32>, tensor<127xf32> -> tensor<3x127xf32>
  return %y : tensor<3x127xf32>
}
// -----
func.func @bad_gather_indices(%x: tensor<3x128xf32>, %indices: tensor<128xf32>) -> tensor<3x128xf32> {
  // expected-error@+1 {{requires FP32 operands (permute indices use raw i32)}}
  %y = tvela.permute %x, %indices : tensor<3x128xf32>, tensor<128xf32> -> tensor<3x128xf32>
  return %y : tensor<3x128xf32>
}
// -----
func.func @bad_channels(%x: tensor<1x3x131xf32>, %p: tensor<4xf32>) -> tensor<1x3x131xf32> {
  // expected-error@+1 {{requires N,C,... input and C-element parameters}}
  %y = tvela.batch_norm %x, %p, %p, %p, %p {epsilon = 1.0e-5 : f32} : tensor<1x3x131xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32> -> tensor<1x3x131xf32>
  return %y : tensor<1x3x131xf32>
}
// -----
func.func @bf16_resident_result(%x: tensor<16x16xf32>) -> tensor<16x16xbf16> {
  // expected-error@+1 {{(a host output may be BF16)}}
  %y = tvela.silu %x {memory = 1 : i64, block_fused, buffer_id = 0 : i64} : tensor<16x16xf32> -> tensor<16x16xbf16>
  return %y : tensor<16x16xbf16>
}
