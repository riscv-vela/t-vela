// RUN: npu-opt %s --convert-linalg-to-gemmini='target=1x16' -o %t.gemmini.mlir
// RUN: FileCheck %s --check-prefix=SEMANTIC --implicit-check-not=gemmini.intr. --implicit-check-not=llvm.riscv. --implicit-check-not=tvela.attention < %t.gemmini.mlir
// RUN: npu-opt %t.gemmini.mlir --expand-strided-metadata --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' -o %t.accelerator.mlir
// RUN: FileCheck %s --check-prefix=LOWER --implicit-check-not=gemmini.tile_matmul --implicit-check-not=gemmini.attention --implicit-check-not=gemmini.vpu_ --implicit-check-not=gemmini.profile_ < %t.accelerator.mlir

// The first conversion preserves whole attention; only lower-gemmini may
// choose tiles, schedule QK/PV/VPU commands and allocate profiler captures.
func.func @attention_stages(%q: memref<1x16xbf16>, %k: memref<17x16xbf16>, %v: memref<17x16xbf16>, %out: memref<1x16xf32>) {
  tvela.attention_buffer %q, %k, %v, %out {target = "1x16", query_base = 16 : i64, scale = 0.25 : f32, profiler_flags = 15 : i64, trace_capacity = 24 : i64} : memref<1x16xbf16>, memref<17x16xbf16>, memref<17x16xbf16>, memref<1x16xf32>
  return
}

// SEMANTIC-LABEL: func.func @attention_stages
// SEMANTIC: gemmini.attention {{.*}}profiler_flags = 15 : i64{{.*}}query_base = 16 : i64{{.*}}target = "1x16"
// SEMANTIC-NOT: gemmini.tile_matmul
// SEMANTIC-NOT: gemmini.profile_

// LOWER: llvm.func @llvm.readcyclecounter
// LOWER: gemmini.intr.chipyard_
// LOWER: gemmini.intr.chipyard_vpu_fence
// LOWER: llvm.call @printf
