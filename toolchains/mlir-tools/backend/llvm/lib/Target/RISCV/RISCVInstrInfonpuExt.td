//===- RISCVInstrInfonpuExt.td ------------------------------------------===//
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
// This is the instruction information file of RISC-V npu extension.
//
//===----------------------------------------------------------------------===//

include "llvm/IR/IntrinsicsRISCVnpuExt.td"

// Target-specific instructions use the same RVInstR and Pat definitions below.
foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_CONFIG_EX_E#engine
      : RVInstR<0b0000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2), "chipyard.config.ex.e"#engine,
                "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates = [HasnpuExt,
                    IsRV64] in def : Pat<(int_riscv_chipyard_config_ex GPR:$rs1,
                                             GPR:$rs2, engine),
                                         (!cast<Instruction>(
                                              "CHIPYARD_CONFIG_EX_E"#engine)
                                                 GPR:$rs1,
                                             GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_CONFIG_ST_E#engine
      : RVInstR<0b0000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2), "chipyard.config.st.e"#engine,
                "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates = [HasnpuExt,
                    IsRV64] in def : Pat<(int_riscv_chipyard_config_st GPR:$rs1,
                                             GPR:$rs2, engine),
                                         (!cast<Instruction>(
                                              "CHIPYARD_CONFIG_ST_E"#engine)
                                                 GPR:$rs1,
                                             GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_CONFIG_LD_E#engine
      : RVInstR<0b0000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2), "chipyard.config.ld.e"#engine,
                "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates = [HasnpuExt,
                    IsRV64] in def : Pat<(int_riscv_chipyard_config_ld GPR:$rs1,
                                             GPR:$rs2, engine),
                                         (!cast<Instruction>(
                                              "CHIPYARD_CONFIG_LD_E"#engine)
                                                 GPR:$rs1,
                                             GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_FLUSH_E#engine
      : RVInstR<0b0000111, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2), "chipyard.flush.e"#engine,
                "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates = [HasnpuExt,
                    IsRV64] in def : Pat<(int_riscv_chipyard_flush GPR:$rs1,
                                             GPR:$rs2, engine),
                                         (!cast<Instruction>(
                                              "CHIPYARD_FLUSH_E"#engine)
                                                 GPR:$rs1,
                                             GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_LOOP_WS_E#engine
      : RVInstR<0b0001000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2), "chipyard.loop.ws.e"#engine,
                "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates = [HasnpuExt,
                    IsRV64] in def : Pat<(int_riscv_chipyard_loop_ws GPR:$rs1,
                                             GPR:$rs2, engine),
                                         (!cast<Instruction>(
                                              "CHIPYARD_LOOP_WS_E"#engine)
                                                 GPR:$rs1,
                                             GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_LOOP_WS_CONFIG_BOUNDS_E#engine
      : RVInstR<0b0001001, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.loop.ws.config.bounds.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_loop_ws_config_bounds GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_LOOP_WS_CONFIG_BOUNDS_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_LOOP_WS_CONFIG_ADDRS_AB_E#engine
      : RVInstR<0b0001010, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.loop.ws.config.addrs.ab.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_loop_ws_config_addrs_ab GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_LOOP_WS_CONFIG_ADDRS_AB_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_LOOP_WS_CONFIG_ADDRS_DC_E#engine
      : RVInstR<0b0001011, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.loop.ws.config.addrs.dc.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_loop_ws_config_addrs_dc GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_LOOP_WS_CONFIG_ADDRS_DC_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_LOOP_WS_CONFIG_STRIDES_AB_E#engine
      : RVInstR<0b0001100, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.loop.ws.config.strides.ab.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_loop_ws_config_strides_ab GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_LOOP_WS_CONFIG_STRIDES_AB_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_LOOP_WS_CONFIG_STRIDES_DC_E#engine
      : RVInstR<0b0001101, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.loop.ws.config.strides.dc.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_loop_ws_config_strides_dc GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_LOOP_WS_CONFIG_STRIDES_DC_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_PROFILE_TRACE_E#engine
      : RVInstR<0b0010111, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.profile.trace.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_profile_trace GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_PROFILE_TRACE_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_LOOP_WS_CONFIG_PARTITION_E#engine
      : RVInstR<0b0011000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.loop.ws.config.partition.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_loop_ws_config_partition GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_LOOP_WS_CONFIG_PARTITION_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_LOOP_WS_CONFIG_SPAD_E#engine
      : RVInstR<0b0011001, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.loop.ws.config.spad.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_loop_ws_config_spad GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_LOOP_WS_CONFIG_SPAD_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_LOOP_WS_CONFIG_PAGE_OFFSETS_E#engine
      : RVInstR<0b0011100, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.loop.ws.config.page.offsets.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_loop_ws_config_page_offsets GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>("CHIPYARD_LOOP_WS_CONFIG_PAGE_"
                                                "OFFSETS_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_CONFIG_ACC_BANK_E#engine
      : RVInstR<0b0011101, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.config.acc.bank.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_config_acc_bank GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_CONFIG_ACC_BANK_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_PROFILE_COUNTER_E#engine
      : RVInstR<0b1111110, 0b111, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs GPR:$rd), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.profile.counter.e"#engine, "$rd, $rs1, $rs2"> {}
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_profile_counter GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_PROFILE_COUNTER_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_VPU_VECTOR_ADD_VV_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.vector.add.vv.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_vector_add_vv GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_VECTOR_ADD_VV_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_VPU_VECTOR_ADD_VF_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.vector.add.vf.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_vector_add_vf GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_VECTOR_ADD_VF_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_VPU_VECTOR_SUB_VV_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.vector.sub.vv.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_vector_sub_vv GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_VECTOR_SUB_VV_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_VPU_VECTOR_SUB_VF_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.vector.sub.vf.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_vector_sub_vf GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_VECTOR_SUB_VF_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_VPU_VECTOR_MUL_VV_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.vector.mul.vv.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_vector_mul_vv GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_VECTOR_MUL_VV_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_VPU_VECTOR_MUL_VF_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.vector.mul.vf.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_vector_mul_vf GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_VECTOR_MUL_VF_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_VECTOR_EXP_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.vector.exp.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_vector_exp GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_VECTOR_EXP_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_VPU_VECTOR_RECIPROCAL_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.vector.reciprocal.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_vector_reciprocal GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_VECTOR_RECIPROCAL_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_REDUCE_SUM_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.reduce.sum.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_reduce_sum GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_REDUCE_SUM_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_REDUCE_MAX_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.reduce.max.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_reduce_max GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_REDUCE_MAX_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_SCALAR_ADD_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.scalar.add.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_scalar_add GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_SCALAR_ADD_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_SCALAR_SUB_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.scalar.sub.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_scalar_sub GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_SCALAR_SUB_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_SCALAR_MAX_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.scalar.max.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_scalar_max GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_SCALAR_MAX_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_SCALAR_MUL_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.scalar.mul.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_scalar_mul GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_SCALAR_MUL_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_SCALAR_EXP_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.scalar.exp.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_scalar_exp GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_SCALAR_EXP_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_VPU_SCALAR_RECIPROCAL_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.scalar.reciprocal.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_scalar_reciprocal GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_SCALAR_RECIPROCAL_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_SCALAR_SQRT_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.scalar.sqrt.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_scalar_sqrt GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_SCALAR_SQRT_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_LOAD_STATE_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.load.state.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_load_state GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_LOAD_STATE_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_STORE_STATE_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.store.state.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_store_state GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_STORE_STATE_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_VPU_ADD_IMMEDIATE_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.add.immediate.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_add_immediate GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_ADD_IMMEDIATE_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_PREFETCH_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.prefetch.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_prefetch GPR:$rs1, GPR:$rs2,
                                engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_PREFETCH_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_STORE_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2), "chipyard.vpu.store.e"#engine,
                "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates = [HasnpuExt,
                    IsRV64] in def : Pat<(int_riscv_chipyard_vpu_store GPR:$rs1,
                                             GPR:$rs2, engine),
                                         (!cast<Instruction>(
                                              "CHIPYARD_VPU_STORE_E"#engine)
                                                 GPR:$rs1,
                                             GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_LOOP_PARAM_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.loop.param.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_loop_param GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_LOOP_PARAM_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_SET_STRIDE_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.set.stride.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_set_stride GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_SET_STRIDE_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_WRITE_MASK_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.write.mask.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_write_mask GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_WRITE_MASK_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_LOOP_START_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.loop.start.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_loop_start GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_LOOP_START_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_LOOP_END_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.loop.end.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_loop_end GPR:$rs1, GPR:$rs2,
                                engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_LOOP_END_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_GATHER_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.gather.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_gather GPR:$rs1, GPR:$rs2,
                                engine),
                            (!cast<Instruction>("CHIPYARD_VPU_GATHER_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_SLIDE_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2), "chipyard.vpu.slide.e"#engine,
                "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates = [HasnpuExt,
                    IsRV64] in def : Pat<(int_riscv_chipyard_vpu_slide GPR:$rs1,
                                             GPR:$rs2, engine),
                                         (!cast<Instruction>(
                                              "CHIPYARD_VPU_SLIDE_E"#engine)
                                                 GPR:$rs1,
                                             GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_LOOP_CALC_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.loop.calc.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_loop_calc GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_LOOP_CALC_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_VPU_VECTOR_MAX_VF_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.vector.max.vf.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_vector_max_vf GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_VECTOR_MAX_VF_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_VPU_VECTOR_MIN_VF_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.vector.min.vf.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_vector_min_vf GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_VECTOR_MIN_VF_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt,
                    IsRV64] in def CHIPYARD_VPU_SET_VECTOR_STRIDE_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.set.vector.stride.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_set_vector_stride GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_SET_VECTOR_STRIDE_E"#engine)
                                    GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_WRITE_GP_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.write.gp.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_write_gp GPR:$rs1, GPR:$rs2,
                                engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_WRITE_GP_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_WRITE_FP_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.write.fp.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_write_fp GPR:$rs1, GPR:$rs2,
                                engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_WRITE_FP_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_WRITE_HOST_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.write.host.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_write_host GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_WRITE_HOST_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_SET_LENGTH_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.set.length.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_set_length GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_SET_LENGTH_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_WAIT_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2), "chipyard.vpu.wait.e"#engine,
                "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates = [HasnpuExt,
                    IsRV64] in def : Pat<(int_riscv_chipyard_vpu_wait GPR:$rs1,
                                             GPR:$rs2, engine),
                                         (!cast<Instruction>(
                                              "CHIPYARD_VPU_WAIT_E"#engine)
                                                 GPR:$rs1,
                                             GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_CLEAR_STATUS_E#engine
      : RVInstR<0b1000000, 0b011, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.clear.status.e"#engine, "$rs1, $rs2"> {
    let rd = 0;
  }
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_clear_status GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_CLEAR_STATUS_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_FENCE_E#engine
      : RVInstR<0b1000000, 0b111, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs GPR:$rd), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.fence.e"#engine, "$rd, $rs1, $rs2"> {}
  let Predicates = [HasnpuExt,
                    IsRV64] in def : Pat<(int_riscv_chipyard_vpu_fence GPR:$rs1,
                                             GPR:$rs2, engine),
                                         (!cast<Instruction>(
                                              "CHIPYARD_VPU_FENCE_E"#engine)
                                                 GPR:$rs1,
                                             GPR:$rs2)>;
}

foreach engine = 0 -3 in {
  let hasSideEffects = 1, mayLoad = 1, mayStore = 1,
      Predicates = [HasnpuExt, IsRV64] in def CHIPYARD_VPU_READ_COUNTER_E#engine
      : RVInstR<0b1000000, 0b111, !cast<RISCVOpcode>("OPC_CUSTOM_"#engine),
                (outs GPR:$rd), (ins GPR:$rs1, GPR:$rs2),
                "chipyard.vpu.read.counter.e"#engine, "$rd, $rs1, $rs2"> {}
  let Predicates =
      [HasnpuExt,
       IsRV64] in def : Pat<(int_riscv_chipyard_vpu_read_counter GPR:$rs1,
                                GPR:$rs2, engine),
                            (!cast<Instruction>(
                                 "CHIPYARD_VPU_READ_COUNTER_E"#engine) GPR:$rs1,
                                GPR:$rs2)>;
}

// Gemmini defines different values as func7
// - https://github.com/ucb-bar/gemmini-rocc-tests/blob/e326e7c43457ff08669fe88edcaa395d846474d8/include/gemmini.h#L25

// Gemmini uses 0x3 (0b011) as func3
// - https://github.com/IBM/rocc-software/blob/fddb795a0b52e82f8f4ce9ead9b1428440a62ab0/src/xcustom.h#L147

// Gemmini uses OPC_CUSTOM_3
// - https://github.com/IBM/rocc-software/blob/fddb795a0b52e82f8f4ce9ead9b1428440a62ab0/src/xcustom.h#L123

let hasSideEffects = 1, mayLoad = 1, mayStore = 1, Predicates = [HasnpuExt] in
def MVIN : RVInstR<0b0000010, 0b011, OPC_CUSTOM_3, (outs),
                   (ins GPR:$rs1, GPR:$rs2), "mvin","$rs1, $rs2"> {
  let rd = 0;              
}

let hasSideEffects = 1, mayLoad = 1, mayStore = 1, Predicates = [HasnpuExt] in
def MVIN2 : RVInstR<0b0000001, 0b011, OPC_CUSTOM_3, (outs),
                   (ins GPR:$rs1, GPR:$rs2), "mvin2","$rs1, $rs2"> {
  let rd = 0;
}

let hasSideEffects = 1, mayLoad = 1, mayStore = 1, Predicates = [HasnpuExt] in
def MVIN3 : RVInstR<0b0001110, 0b011, OPC_CUSTOM_3, (outs),
                   (ins GPR:$rs1, GPR:$rs2), "mvin3","$rs1, $rs2"> {
  let rd = 0;
}

let hasSideEffects = 1, mayLoad = 1, mayStore = 1, Predicates = [HasnpuExt] in 
def MVOUT : RVInstR<0b0000011, 0b011, OPC_CUSTOM_3, (outs),
                    (ins GPR:$rs1, GPR:$rs2), "mvout","$rs1, $rs2">{
  let rd = 0;
}

let hasSideEffects = 1, mayLoad = 1, mayStore = 1, Predicates = [HasnpuExt] in 
def FLUSH : RVInstR<0b0000111, 0b011, OPC_CUSTOM_3, (outs),
                    (ins GPR:$rs1, GPR:$rs2), "flush", "$rs1"> {
  let rd = 0;
}

let Predicates = [HasnpuExt] in 
def CONFIG_LD : RVInstR<0b0000000, 0b011, OPC_CUSTOM_3, (outs),
                    (ins GPR:$rs1, GPR:$rs2), "config_ld", "$rs1, $rs2"> {
  let rd = 0;
}

let Predicates = [HasnpuExt] in 
def CONFIG_ST : RVInstR<0b0000000, 0b011, OPC_CUSTOM_3, (outs),
                    (ins GPR:$rs1, GPR:$rs2), "config_st", "$rs1, $rs2"> {
  let rd = 0;
}

let Predicates = [HasnpuExt] in 
def CONFIG_EX : RVInstR<0b0000000, 0b011, OPC_CUSTOM_3,(outs),
                    (ins GPR:$rs1, GPR:$rs2), "config_ex", "$rs1, $rs2"> {
  let rd = 0;
}

let Predicates = [HasnpuExt] in 
def CONFIG_NORM : RVInstR<0b0000000, 0b011, OPC_CUSTOM_3,(outs),
                    (ins GPR:$rs1, GPR:$rs2), "config_norm", "$rs1, $rs2"> {
  let rd = 0;
}

let hasSideEffects = 1, mayLoad = 1, mayStore =1, Predicates = [HasnpuExt] in 
def PRELOAD : RVInstR<0b0000110, 0b011,OPC_CUSTOM_3,(outs),
                    (ins GPR:$rs1, GPR:$rs2), "preload", "$rs1, $rs2">{
  let rd = 0;
}

let Predicates = [HasnpuExt] in 
def COMPUTE_PRELOADED : RVInstR<0b0000100, 0b011, OPC_CUSTOM_3, (outs),
                     (ins GPR:$rs1, GPR:$rs2), "compute_preloaded", "$rs1, $rs2">{
  let rd = 0;
}

let Predicates = [HasnpuExt] in 
def COMPUTE_ACCUMULATED : RVInstR<0b0000101, 0b011, OPC_CUSTOM_3, (outs),
                      (ins GPR:$rs1, GPR:$rs2), "compute_accumulated", "$rs1, $rs2"> {
  let rd = 0;
}

let Predicates = [HasnpuExt] in 
def LOOP_WS_CONFIG_BOUNDS : RVInstR<0b0001001, 0b011, OPC_CUSTOM_3,(outs),
                      (ins GPR:$rs1, GPR:$rs2), "loop_ws_config_bounds","$rs1, $rs2">{
  let rd = 0;
}

let Predicates = [HasnpuExt] in 
def LOOP_WS_CONFIG_ADDRS_AB : RVInstR<0b0001010, 0b011, OPC_CUSTOM_3, (outs),
                      (ins GPR:$rs1, GPR:$rs2), "loop_ws_config_addrs_ab", "$rs1, $rs2"> {
  let rd = 0;
} 

let Predicates = [HasnpuExt] in 
def LOOP_WS_CONFIG_ADDRS_DC : RVInstR<0b0001011, 0b011, OPC_CUSTOM_3, (outs), 
                      (ins GPR:$rs1, GPR:$rs2), "loop_ws_config_addrs_dc", "$rs1, $rs2"> {
  let rd = 0;
}

let Predicates = [HasnpuExt] in 
def LOOP_WS_CONFIG_STRIDES_AB : RVInstR<0b0001100, 0b011, OPC_CUSTOM_3,(outs), 
                       (ins GPR:$rs1, GPR:$rs2), "loop_ws_config_strides_ab", "$rs1, $rs2"> {
  let rd = 0;
}

let Predicates = [HasnpuExt] in 
def LOOP_WS_CONFIG_STRIDES_DC : RVInstR<0b0001101, 0b011, OPC_CUSTOM_3, (outs), 
                        (ins GPR:$rs1, GPR:$rs2), "loop_ws_config_strides_dc", "$rs1, $rs2"> {
  let rd = 0;
}

let Predicates = [HasnpuExt] in 
def LOOP_WS : RVInstR<0b0001000, 0b011, OPC_CUSTOM_3, (outs), 
                        (ins GPR:$rs1, GPR:$rs2), "loop_ws", "$rs1, $rs2"> {
    let rd = 0;
}

let hasSideEffects = 1, mayLoad = 1, mayStore =1, Predicates = [HasnpuExt] in 
def LOOP_CONV_WS : RVInstR<0b0001111, 0b011, OPC_CUSTOM_3, (outs), 
                        (ins GPR:$rs1, GPR:$rs2), "loop_conv_ws", "$rs1, $rs2"> {
    let rd = 0;
}

let Predicates = [HasnpuExt] in 
def LOOP_CONV_WS_CONFIG1 : RVInstR<0b0010000, 0b011, OPC_CUSTOM_3, (outs),
                        (ins GPR:$rs1, GPR:$rs2), "loop_conv_ws_config1", "$rs1, $rs2"> {
    let rd = 0;
}

let Predicates = [HasnpuExt] in 
def LOOP_CONV_WS_CONFIG2 : RVInstR<0b0010001, 0b011, OPC_CUSTOM_3, (outs),
                        (ins GPR:$rs1, GPR:$rs2), "loop_conv_ws_config2", "$rs1, $rs2"> {
    let rd = 0;
}

let Predicates = [HasnpuExt] in 
def LOOP_CONV_WS_CONFIG3 : RVInstR<0b0010010, 0b011, OPC_CUSTOM_3, (outs), 
                        (ins GPR:$rs1, GPR:$rs2), "loop_conv_ws_config3", "$rs1, $rs2"> {
    let rd = 0;
}

let Predicates = [HasnpuExt] in 
def LOOP_CONV_WS_CONFIG4 : RVInstR<0b0010011, 0b011, OPC_CUSTOM_3, (outs), 
                        (ins GPR:$rs1, GPR:$rs2), "loop_conv_ws_config4", "$rs1, $rs2"> {
    let rd = 0;
}

let Predicates = [HasnpuExt] in 
def LOOP_CONV_WS_CONFIG5 : RVInstR<0b0010100, 0b011, OPC_CUSTOM_3, (outs), 
                        (ins GPR:$rs1, GPR:$rs2), "loop_conv_ws_config5", "$rs1, $rs2"> {
    let rd = 0;
}

let Predicates = [HasnpuExt] in 
def LOOP_CONV_WS_CONFIG6 : RVInstR<0b0010101, 0b011, OPC_CUSTOM_3, (outs),
                        (ins GPR:$rs1, GPR:$rs2), "loop_conv_ws_config6", "$rs1, $rs2"> {
    let rd = 0;
}

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_mvin GPR:$rs1, GPR:$rs2), (MVIN GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in
def : Pat<(int_riscv_mvin2 GPR:$rs1, GPR:$rs2), (MVIN2 GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in
def : Pat<(int_riscv_mvin3 GPR:$rs1, GPR:$rs2), (MVIN3 GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_mvout GPR:$rs1, GPR:$rs2), (MVOUT GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in  
def : Pat<(int_riscv_flush GPR:$rs1, GPR:$rs2), (FLUSH GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_config_ld GPR:$rs1, GPR:$rs2), (CONFIG_LD GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_config_st GPR:$rs1, GPR:$rs2), (CONFIG_ST GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_config_ex GPR:$rs1, GPR:$rs2), (CONFIG_EX GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in
def : Pat<(int_riscv_config_norm GPR:$rs1, GPR:$rs2), (CONFIG_NORM GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_preload GPR:$rs1, GPR:$rs2), (PRELOAD GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_compute_preloaded GPR:$rs1, GPR:$rs2), (COMPUTE_PRELOADED GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_compute_accumulated GPR:$rs1, GPR:$rs2), (COMPUTE_ACCUMULATED GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_loop_ws_config_bounds GPR:$rs1, GPR:$rs2), (LOOP_WS_CONFIG_BOUNDS GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_loop_ws_config_addrs_ab GPR:$rs1, GPR:$rs2), (LOOP_WS_CONFIG_ADDRS_AB GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_loop_ws_config_addrs_dc GPR:$rs1, GPR:$rs2), (LOOP_WS_CONFIG_ADDRS_DC GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_loop_ws_config_strides_ab GPR:$rs1, GPR:$rs2), (LOOP_WS_CONFIG_STRIDES_AB GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_loop_ws_config_strides_dc GPR:$rs1, GPR:$rs2), (LOOP_WS_CONFIG_STRIDES_DC GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_loop_ws GPR:$rs1, GPR:$rs2), (LOOP_WS GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_loop_conv_ws GPR:$rs1, GPR:$rs2), (LOOP_CONV_WS GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_loop_conv_ws_config1 GPR:$rs1, GPR:$rs2), (LOOP_CONV_WS_CONFIG1 GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_loop_conv_ws_config2 GPR:$rs1, GPR:$rs2), (LOOP_CONV_WS_CONFIG2 GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_loop_conv_ws_config3 GPR:$rs1, GPR:$rs2), (LOOP_CONV_WS_CONFIG3 GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_loop_conv_ws_config4 GPR:$rs1, GPR:$rs2), (LOOP_CONV_WS_CONFIG4 GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_loop_conv_ws_config5 GPR:$rs1, GPR:$rs2), (LOOP_CONV_WS_CONFIG5 GPR:$rs1, GPR:$rs2)>;

let Predicates = [HasnpuExt] in 
def : Pat<(int_riscv_loop_conv_ws_config6 GPR:$rs1, GPR:$rs2), (LOOP_CONV_WS_CONFIG6 GPR:$rs1, GPR:$rs2)>;
