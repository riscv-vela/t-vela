//===- Transform.h - MLIR Dialect for RISC-V Gemmmini extension ---------===//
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

#ifndef GEMMINI_TRANSLATE_H
#define GEMMINI_TRANSLATE_H
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cstdint>
#include <string>
#define NO_ACTIVATION 0
#define RELU 1
#define LAYERNORM 2
#define IGELU 3
#define SOFTMAX 4
#define CONFIG_LD 1
#define CONFIG_ST 2
#define CONFIG_EX 0
#define CONFIG_BERT 3

#define GARBAGE_ADDR ((uint32_t)(-1))
#define OUTPUT_STATIONARY 0
#define WEIGHT_STATIONARY 1

#define MVIN_SCALE_IDENTITY 1.0
#define ACC_SCALE_IDENTITY 1.0
#define BANK_NUM 4
#define MAX_BYTES 64
#define HAS_FIRST_LAYER_OPTIMIZATIONS

typedef uint32_t acc_scale_t_bits;
typedef float acc_scale_t;
typedef uint32_t scale_t_bits;
typedef float scale_t;
typedef int32_t scale_acc_t;

namespace mlir {

class LLVMConversionTarget;
class LLVMTypeConverter;
class RewritePatternSet;
using OwningRewritePatternList = RewritePatternSet;

void populateGemminiAllocaPlacementPatterns(
    RewritePatternSet &patterns, int64_t dim, int64_t accRows,
    int64_t vpuStateEntries, int64_t bankRows, int64_t vpuSpadElements,
    const std::string &hardwareTarget);
void populateGemminiLegalizeForLLVMExportPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns, int64_t dim,
    int64_t addrLen, int64_t accRows, int64_t bankRows, size_t sizeOfElemT,
    size_t sizeOfAccT, int64_t vpuVlen, int64_t vpuSpadElements,
    int64_t vpuBankElements, int64_t vpuStateEntries, int64_t vpuLoopEntries,
    int64_t vpuLoopDepth, int64_t vpuDmaMaxRows, int64_t vpuChunkRows,
    bool vpuExternalMemory, const std::string &hardwareTarget,
    const std::string &elemType, const std::string &accType,
    bool matmulStepLoops = true);
void configureGemminiLegalizeForExportTarget(LLVMConversionTarget &target);
class ModuleOp;
// Before the host-boundary rewrites: records on each private function with
// only direct calls which pairs of entry arguments some call site may pass as
// overlapping memory (all other pairs are disjoint) and which may refer to a
// mutable global; other functions' arguments may alias each other (f(x, x))
// unless declared llvm.noalias.
void annotateGemminiArgumentAliases(ModuleOp module);
// After placement: a host FP32 buffer feeding only an FP32->BF16 conversion
// loop is written as BF16 by its producer (BF16 store / full_C=false).
void finalizeGemminiHostFormats(ModuleOp module);
// After format finalization: a private host buffer written whole by one
// accelerator producer and only copied elsewhere is written in place of the
// copy target directly (out-parameters, KV-cache row views).
void forwardGemminiHostCopies(ModuleOp module);
// A private buffer filled by a transpose of a host view and read only by
// VPU rearrangements becomes that view (memref.transpose); also run before
// placement, so a projection kept in ACC is read through the view.
void forwardGemminiTransposedInputs(ModuleOp module);
// Before placement: a CPU BF16 conversion of a column slice of a matmul
// result becomes a VPU copy, so the projection may stay in ACC.
void convertGemminiResultSlices(ModuleOp module);
inline constexpr llvm::StringLiteral kAttentionRegionAttr = "tvela.attention";
// Before the hardware lowering (lower-gemmini acc-mode-policy=region, the
// module's gemmini.acc_mode_policy): gemmini.acc_bank_mode at the boundaries
// of dense-only (plain) and VPU/ACC-resident (additive swizzle) execution
// regions where the required mode changes; nothing for other policies.
void planGemminiAccModes(ModuleOp module);
// After placement and format finalization: expand each decode attention into
// its execution-time KV-block loop of resident Gemmini/VPU operations.
LogicalResult expandGemminiDecodeAttention(ModuleOp module, int64_t dim,
                                           int64_t accRows, int64_t bankRows,
                                           StringRef target);
// After decode expansion: each placed gemmini.prefill_attention expanded into
// execution-time head, query-block and KV-block loops of its matmul/VPU
// operations (causal: fully masked KV blocks never issued).
LogicalResult expandGemminiPrefillAttention(ModuleOp module, int64_t dim,
                                            int64_t accRows, int64_t bankRows,
                                            StringRef target);
inline constexpr llvm::StringLiteral kPlanDumpAttr = "gemmini.plan_dump";
} // namespace mlir

#endif // GEMMINI_TRANSLATE_H
