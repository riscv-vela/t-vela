// RUN: npu-opt %s --split-input-file --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32 vpu-bf16-store=true' | FileCheck %s
// RUN: npu-opt %s --split-input-file --lower-gemmini='target=4x8 dim=8 addr_len=32 acc_rows=8192 bank_rows=4096 elem_t=bf16 acc_t=f32 vpu-bf16-store=true' | FileCheck %s --check-prefix=SHARED
// RUN: npu-opt %s --split-input-file --lower-gemmini='target=1x16 dim=16 addr_len=32 acc_rows=4096 bank_rows=2048 elem_t=bf16 acc_t=f32' --verify-diagnostics

// H_STORE_V funct1 bit 1 writes BF16 host elements (funct1=2 1-D, 3 2-D),
// rounding each FP32 lane like Gemmini's full_C=false move-out. The host
// offset register counts two-byte elements, so element offsets are unchanged.
// C_SET_STRIDE rd=1 (word 109) sets the BF16 row stride after rd=0 (word 45)
// sets the shared FP32 stride. Targets without vpu-bf16-store reject BF16.

// CHECK-LABEL: llvm.func @vpu_store_words
// CHECK: %[[FP32:.*]] = llvm.mlir.constant(51306 : i64)
// CHECK: gemmini.intr.chipyard_vpu_store"(%[[FP32]],
// CHECK: %[[BF16:.*]] = llvm.mlir.constant(8439914 : i64)
// CHECK: gemmini.intr.chipyard_vpu_store"(%[[BF16]],
func.func @vpu_store_words() {
  gemmini.vpu_store {vector = 1 : i64, offset = 2 : i64, host = 3 : i64}
  // expected-error@+1 {{BF16 host store requires a target with vpu-bf16-store}}
  gemmini.vpu_store {vector = 1 : i64, offset = 2 : i64, host = 3 : i64, bf16 = true} // expected-error {{failed to legalize operation 'gemmini.vpu_store'}}
  return
}

// -----

// ACC move-out: the VPU replay keeps its element offsets and waits on the
// matmul's event (bit 35) with funct1=2. On 4x8 a VLEN is two tiles: one
// 2-D command per row moves the even tiles (rows from GP2) and one the odd
// tiles (GP3) with funct1=3, host rows 2 x DIM BF16 elements apart
// (C_SET_STRIDE 32 bytes).
// CHECK-LABEL: llvm.func @acc_store_bf16
// CHECK: %[[STORE:.*]] = llvm.mlir.constant(34368128042 : i64)
// CHECK: gemmini.intr.chipyard_vpu_store"(%[[STORE]],
// SHARED-LABEL: llvm.func @acc_store_bf16
// SHARED: %[[STRIDE:.*]] = llvm.mlir.constant(34359738413 : i64)
// SHARED-NEXT: %[[BYTES:.*]] = llvm.mlir.constant(32 : i64)
// SHARED-NEXT: gemmini.intr.chipyard_vpu_set_stride"(%[[STRIDE]], %[[BYTES]],
// SHARED: %[[EVEN:.*]] = llvm.mlir.constant(34372846634 : i64)
// SHARED: gemmini.intr.chipyard_vpu_store"(%[[EVEN]],
// SHARED: %[[ODD:.*]] = llvm.mlir.constant(34373108778 : i64)
// SHARED: gemmini.intr.chipyard_vpu_store"(%[[ODD]],
func.func @acc_store_bf16(%a: memref<16x16xbf16>, %b: memref<16x40xbf16>, %out: memref<16x40xbf16>) {
  %c = memref.alloca() {buffer_id = 0 : i64} : memref<16x40xf32, 1>
  gemmini.matmul %a, %b, %c {transpose_rhs = false, memory = 1 : i64} : memref<16x16xbf16>, memref<16x40xbf16>, memref<16x40xf32, 1>
  // expected-error@+1 {{BF16 host output requires a target with vpu-bf16-store}}
  gemmini.store %c, %out : memref<16x40xf32, 1>, memref<16x40xbf16> // expected-error {{failed to legalize operation 'gemmini.store'}}
  return
}

// -----

// CHECK-LABEL: llvm.func @silu_bf16
// CHECK: %[[FP32ROW:.*]] = llvm.mlir.constant(512 : i64)
// CHECK-NEXT: %[[RD0:.*]] = llvm.mlir.constant(45 : i64)
// CHECK-NEXT: gemmini.intr.chipyard_vpu_set_stride"(%[[RD0]], %[[FP32ROW]],
// CHECK: %[[BF16ROW:.*]] = llvm.mlir.constant(256 : i64)
// CHECK-NEXT: %[[RD1:.*]] = llvm.mlir.constant(109 : i64)
// CHECK-NEXT: gemmini.intr.chipyard_vpu_set_stride"(%[[RD1]], %[[BF16ROW]],
// Store word: 0x2a | result GP3 << 6 | offset GP15 << 10 | H2 << 14 |
// rows GP11 << 18 | 2-D << 22 | BF16 2 << 22 = 15514858.
// CHECK: %[[STORE:.*]] = llvm.mlir.constant(15514858 : i64)
// CHECK-NEXT: gemmini.intr.chipyard_vpu_store"(%[[STORE]],
// SHARED-LABEL: llvm.func @silu_bf16
// SHARED: llvm.mlir.constant(109 : i64)
// SHARED: llvm.mlir.constant(15514858 : i64)
func.func @silu_bf16(%x: memref<3x131xf32>, %y: memref<3x131xbf16>) {
  // expected-error@+1 {{BF16 host output requires a target with vpu-bf16-store}}
  gemmini.vpu_silu %x, %y : memref<3x131xf32>, memref<3x131xbf16> // expected-error {{failed to legalize operation 'gemmini.vpu_silu'}}
  return
}

// -----

// The two rows run in a VPU hardware loop (no CPU loop): the host bases
// stay at row 0 and the row's element offset GP12 advances by 200 (800 FP32
// input bytes, 400 BF16 output bytes through each transfer's element size):
// 0x22 | 12 << 6 | 12 << 10 | 200 << 14 = 3289890.
// CHECK-LABEL: llvm.func @rms_norm_bf16
// CHECK-NOT: llvm.cond_br
// CHECK: llvm.mlir.constant(109 : i64)
// CHECK: "gemmini.intr.chipyard_vpu_loop_start"
// CHECK: llvm.mlir.constant(14192874 : i64)
// CHECK: llvm.mlir.constant(3289890 : i64)
// CHECK: "gemmini.intr.chipyard_vpu_loop_end"
// CHECK-NOT: llvm.cond_br
// CHECK: llvm.return
func.func @rms_norm_bf16(%x: memref<2x200xf32>, %w: memref<200xf32>, %y: memref<2x200xbf16>) {
  // expected-error@+1 {{BF16 host output requires a target with vpu-bf16-store}}
  gemmini.vpu_rms_norm %x, %w, %y {epsilon = 1.0e-05 : f32} : memref<2x200xf32>, memref<200xf32>, memref<2x200xbf16> // expected-error {{failed to legalize operation 'gemmini.vpu_rms_norm'}}
  return
}

// -----

// CHECK-LABEL: llvm.func @rope_bf16
// CHECK: %[[BF16ROW:.*]] = llvm.mlir.constant(64 : i64)
// CHECK-NEXT: %[[RD1:.*]] = llvm.mlir.constant(109 : i64)
// CHECK-NEXT: gemmini.intr.chipyard_vpu_set_stride"(%[[RD1]], %[[BF16ROW]],
// CHECK: llvm.mlir.constant(14997738 : i64)
func.func @rope_bf16(%x: memref<4x32xf32>, %c: memref<32xf32>, %s: memref<32xf32>, %y: memref<4x32xbf16>) {
  // expected-error@+1 {{BF16 host output requires a target with vpu-bf16-store}}
  gemmini.vpu_rope %x, %c, %s, %y {interleaved = false} : memref<4x32xf32>, memref<32xf32>, memref<32xf32>, memref<4x32xbf16> // expected-error {{failed to legalize operation 'gemmini.vpu_rope'}}
  return
}

// -----

// CHECK-LABEL: llvm.func @softmax_bf16
// CHECK: llvm.mlir.constant(109 : i64)
// CHECK: llvm.mlir.constant(14192874 : i64)
func.func @softmax_bf16(%x: memref<4x300xf32>, %y: memref<4x300xbf16>) {
  // expected-error@+1 {{BF16 host output requires a target with vpu-bf16-store}}
  gemmini.vpu_softmax %x, %y : memref<4x300xf32>, memref<4x300xbf16> // expected-error {{failed to legalize operation 'gemmini.vpu_softmax'}}
  return
}

// -----

// Per-row angles (prefill positions) repeat every 8 rows (one head): the 8
// angle rows load once (one 2-D prefetch per table: 0x29 | table << 6 |
// 11 << 10 | (table + 1) << 14 | 9 << 18 | 1 << 22) and each batch is one
// head whose rows advance through them. The 8 batches run as batch 0, a VPU
// hardware loop over 3 (odd, even) pairs (row offsets advance by register
// increments) and the last batch: 4 batch programs (8 slides), each issued
// once by the CPU, and no CPU loop (it was one batch per row: 64 batches).
// CHECK-LABEL: llvm.func @rope_rows
// CHECK-NOT: llvm.cond_br
// CHECK: llvm.mlir.constant(6581289 : i64)
// CHECK: llvm.mlir.constant(6597737 : i64)
// CHECK-COUNT-8: "gemmini.intr.chipyard_vpu_slide"
// CHECK-NOT: "gemmini.intr.chipyard_vpu_slide"
// CHECK-NOT: llvm.cond_br
// CHECK: llvm.return
func.func @rope_rows(%x: memref<1x8x8x64xf32>, %c: memref<1x1x8x64xf32>, %s: memref<1x1x8x64xf32>, %y: memref<1x8x8x64xbf16>) {
  // expected-error@+1 {{BF16 host output requires a target with vpu-bf16-store}}
  gemmini.vpu_rope %x, %c, %s, %y {interleaved = false} : memref<1x8x8x64xf32>, memref<1x1x8x64xf32>, memref<1x1x8x64xf32>, memref<1x8x8x64xbf16> // expected-error {{failed to legalize operation 'gemmini.vpu_rope'}}
  return
}

// -----

// V columns of a fused QKV result (8 tokens x 4 heads, head-major view) into
// KV-cache rows (one 8-row run per head at position 16): one VPU program with
// no CPU loop. Each head's 8 rows move as one 2-D prefetch (shared stride:
// QKV row) and one 2-D BF16 store (store stride: cache row); a hardware loop
// over 2 head pairs advances the offsets by register increments (head 64
// columns in, 4096 cache elements out), so 2 prefetches and 2 stores are
// issued once instead of 32 per-row programs.
// CHECK-LABEL: llvm.func @v_rows_to_cache
// CHECK-NOT: llvm.cond_br
// CHECK: "gemmini.intr.chipyard_vpu_loop_start"
// CHECK-COUNT-2: "gemmini.intr.chipyard_vpu_prefetch"
// CHECK-COUNT-2: "gemmini.intr.chipyard_vpu_store"
// CHECK: "gemmini.intr.chipyard_vpu_loop_end"
// CHECK-NOT: "gemmini.intr.chipyard_vpu_prefetch"
// CHECK-NOT: llvm.cond_br
// CHECK: llvm.return
// SHARED-LABEL: llvm.func @v_rows_to_cache
// SHARED-NOT: llvm.cond_br
// SHARED-COUNT-2: "gemmini.intr.chipyard_vpu_prefetch"
// SHARED-COUNT-2: "gemmini.intr.chipyard_vpu_store"
// SHARED-NOT: "gemmini.intr.chipyard_vpu_prefetch"
func.func @v_rows_to_cache(%qkv: memref<8x512xf32>, %cache: memref<1x4x64x64xbf16>) {
  %v = memref.subview %qkv[0, 256] [8, 256] [1, 1] : memref<8x512xf32> to memref<8x256xf32, strided<[512, 1], offset: 256>>
  %e = memref.expand_shape %v [[0], [1, 2]] : memref<8x256xf32, strided<[512, 1], offset: 256>> into memref<8x4x64xf32, strided<[512, 64, 1], offset: 256>>
  %t = memref.transpose %e (d0, d1, d2) -> (d1, d0, d2) : memref<8x4x64xf32, strided<[512, 64, 1], offset: 256>> to memref<4x8x64xf32, strided<[64, 512, 1], offset: 256>>
  %rows = memref.subview %cache[0, 0, 16, 0] [1, 4, 8, 64] [1, 1, 1, 1] : memref<1x4x64x64xbf16> to memref<4x8x64xbf16, strided<[4096, 64, 1], offset: 1024>>
  // expected-error@+1 {{BF16 host output requires a target with vpu-bf16-store}}
  gemmini.vpu_copy %t, %rows : memref<4x8x64xf32, strided<[64, 512, 1], offset: 256>>, memref<4x8x64xbf16, strided<[4096, 64, 1], offset: 1024>> // expected-error {{failed to legalize operation 'gemmini.vpu_copy'}}
  return
}
