# Torch-MLIR F-Vela frontend

이 디렉터리는 F-Vela 전용 PyTorch custom operation을 `LINALG_ON_TENSORS`까지 보존하는 build-time frontend다.

```text
torch.tvela.vfrope_q15_chunk -> tvela.vfrope_q15_chunk
torch.tvela.ternary_matmul   -> tvela.ternary_matmul
torch.tvela.attention        -> tvela.attention
aten.scaled_dot_product_attention / matmul-softmax-matmul -> tvela.scaled_dot_product_attention
PyTorch / custom VPU ops     -> tvela.softmax, tvela.rms_norm, tvela.rope, ...
```

기본 torch-mlir는 사용자 정의 연산을 나타내는 `torch.operator`를 Linalg backend contract에서 허용하지 않는다. 이 패치는 위 operation을 검증해 textual T-Vela operation으로 바꾸고, 나머지 Torch operation은 정상적인 Linalg/Tensor/Arith 경로로 내린다.

## Textual MLIR 경계

patched torch-mlir가 출력한 textual mixed Linalg/T-Vela MLIR을 T-Vela compiler toolchain 입력으로 사용한다.

| Component | Pinned revision |
|---|---|
| PyTorch | `2.14.0.dev20260731` |
| torch-mlir | `69a686fa3c1c68bc4b1bfedb754eaebb4ce22407` |

정확한 버전은 `versions.lock`에 작성되어 있다.

## Setup

```sh
toolchains/torch-mlir-fvela/setup.sh
```

`setup.sh`는 `.deps/torch-mlir` checkout을 pinned revision으로 되돌린 뒤 `patches/*.patch`를 순서대로 적용하고 빌드한다. 패치에는 T-Vela 연산 보존, Chipyard attention 지원, 구형 glibc sysroot의 `assert` 매크로 호환 수정이 포함된다.

Chipyard attention 예제의 `Makefile`에서 frontend Python, `PYTHONPATH`, C++ 런타임 경로를 설정한다. `FRONTEND_PYTHON`과 `CXX_RUNTIME_DIR` Make 변수로 경로를 지정할 수 있다.

`patches/0003-preserve-bf16-fusion-rounding.patch`는 module의
`tvela.preserve_bf16_rounding` 속성이 설정되면 BF16 중간 반올림을 지우는
weighted RMSNorm/SwiGLU/RoPE fusion을 적용하지 않는다. frontend가 이 속성을 받으면 FP32 연산은 계속 결합할 수 있다.
