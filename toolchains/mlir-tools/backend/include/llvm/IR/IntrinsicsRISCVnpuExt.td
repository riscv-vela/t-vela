//===- IntrinsicsRISCVnpuExt.td -----------------------------------------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
// 
// This is the costum intrinsic definition file of RISC-V npu extension.
//
//===----------------------------------------------------------------------===//
// Chipyard instruction intrinsics retain conservative DMA and ordering effects.
// Their final immediate argument selects the physical accelerator engine.
let TargetPrefix = "riscv" in
def int_riscv_chipyard_config_ex : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_config_st : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_config_ld : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_flush : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_loop_ws : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_loop_ws_config_bounds : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_loop_ws_config_addrs_ab : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_loop_ws_config_addrs_dc : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_loop_ws_config_strides_ab : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_loop_ws_config_strides_dc : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_profile_trace : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_loop_ws_config_partition : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_loop_ws_config_spad : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_loop_ws_config_page_offsets : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_config_acc_bank : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_profile_counter : Intrinsic<[llvm_i64_ty], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_vector_add_vv : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_vector_add_vf : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_vector_sub_vv : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_vector_sub_vf : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_vector_mul_vv : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_vector_mul_vf : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_vector_exp : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_vector_reciprocal : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_reduce_sum : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_reduce_max : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_scalar_add : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_scalar_sub : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_scalar_max : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_scalar_mul : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_scalar_exp : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_scalar_reciprocal : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_scalar_sqrt : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_load_state : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_store_state : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_add_immediate : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_prefetch : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_store : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_loop_param : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_set_stride : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_write_mask : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_loop_start : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_loop_end : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_gather : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_slide : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_loop_calc : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_vector_max_vf : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_vector_min_vf : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_set_vector_stride : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_write_gp : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_write_fp : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_write_host : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_set_length : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_wait : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_clear_status : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_fence : Intrinsic<[llvm_i64_ty], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_chipyard_vpu_read_counter : Intrinsic<[llvm_i64_ty], [llvm_i64_ty, llvm_i64_ty, llvm_i64_ty], [IntrHasSideEffects, ImmArg<ArgIndex<2>>]>;

let TargetPrefix = "riscv" in
def int_riscv_mvin : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty],[]>;

let TargetPrefix = "riscv" in
def int_riscv_mvin2 : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty],[]>;

let TargetPrefix = "riscv" in
def int_riscv_mvin3 : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty],[]>;

let TargetPrefix = "riscv" in
def int_riscv_mvout : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_flush : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_config_ld : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_config_st : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_config_ex : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_config_norm : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_preload : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_compute_preloaded : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_compute_accumulated : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_loop_ws_config_bounds : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_loop_ws_config_addrs_ab : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_loop_ws_config_addrs_dc : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_loop_ws_config_strides_ab : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_loop_ws_config_strides_dc : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_loop_ws : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_loop_conv_ws : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_loop_conv_ws_config1 : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_loop_conv_ws_config2 : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_loop_conv_ws_config3 : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_loop_conv_ws_config4 : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_loop_conv_ws_config5 : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;

let TargetPrefix = "riscv" in 
def int_riscv_loop_conv_ws_config6 : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], []>;
