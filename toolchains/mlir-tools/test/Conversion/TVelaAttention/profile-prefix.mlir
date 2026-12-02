// RUN: npu-opt %s --convert-linalg-to-gemmini='target=1x16 fa-q-rows=16 fa-kv-rows=16 fa-profile-kv-prefix=3' -o %t.mlir
// RUN: FileCheck %s --check-prefix=PREFIX < %t.mlir
// RUN: npu-opt %t.mlir --expand-strided-metadata --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' | FileCheck %s --check-prefix=LOWER
// RUN: not npu-opt %s --convert-linalg-to-gemmini='target=1x16 fa-q-rows=16 fa-kv-rows=16 fa-profile-kv-prefix=6' --expand-strided-metadata --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' 2>&1 | FileCheck %s --check-prefix=INVALID
// RUN: npu-opt %s --convert-linalg-to-gemmini='target=1x16 fa-q-rows=16 fa-kv-rows=16 fa-profile-kv-prefix=3 fa-pipelined=false' --expand-strided-metadata --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' | FileCheck %s --check-prefix=NONPIPE

func.func @prefix(%q: memref<32x16xbf16>, %kv: memref<128x16xbf16>, %out: memref<32x16xf32>) {
  tvela.attention_buffer %q, %kv, %kv, %out {target = "1x16", query_base = 80 : i64, scale = 0.25 : f32, profiler_flags = 2 : i64, trace_capacity = 192 : i64} : memref<32x16xbf16>, memref<128x16xbf16>, memref<128x16xbf16>, memref<32x16xf32>
  return
}
// PREFIX: gemmini.attention {{.*}}profile_kv_prefix = 3 : i64
// PREFIX-NOT: gemmini.tile_matmul
// PREFIX-NOT: gemmini.profile_
// LOWER: TVELA_CAPTURE q_start=0 q_rows=%lu kv_blocks=%lu complete=1 numerical_check=skipped
// LOWER: llvm.call @exit
// INVALID: FA profile prefix requires tracing and a positive KV count smaller than the first query block's KV count
// NONPIPE: TVELA_CAPTURE q_start=0 q_rows=%lu kv_blocks=%lu complete=1 numerical_check=skipped
// NONPIPE-COUNT-6: gemmini.intr.chipyard_loop_ws"(
// NONPIPE-NOT: gemmini.intr.chipyard_loop_ws"(
// NONPIPE: gemmini.intr.chipyard_vpu_fence"(
