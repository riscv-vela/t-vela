//====- LowerGemminiPass.cpp - Gemmini Dialect Lowering Pass  -------------===//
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
// This file defines Gemmini dialect lowering pass.
//
//===----------------------------------------------------------------------===//

#include "Gemmini/GemminiDialect.h"
#include "Gemmini/GemminiOps.h"
#include "Gemmini/Transform.h"
#include "CompactCommandPrograms.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <map>
#include <cmath>
#include <set>

using namespace mlir;
using namespace ::npu;

static bool attentionFlag(Operation *op, StringRef name) {
  for (Operation *scope = op; scope; scope = scope->getParentOp()) {
    if (auto value = scope->getAttrOfType<BoolAttr>(name)) return value.getValue();
    if (scope->hasAttr(name)) return true;
  }
  return false;
}

// PrintOpLowering refers to the toy.print op.
class PrintOpLowering : public ConversionPattern {
public:
  explicit PrintOpLowering(MLIRContext *context)
      : ConversionPattern(gemmini::PrintOp::getOperationName(), 1, context) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto context = rewriter.getContext();
    auto memRefType = llvm::cast<MemRefType>(*op->operand_type_begin());
    auto memRefShape = memRefType.getShape();
    Type memElementType = memRefType.getElementType();
    auto loc = op->getLoc();
    ModuleOp parentModule = op->getParentOfType<ModuleOp>();
    auto printfRef = getOrInsertPrintf(rewriter, parentModule);
    Value formatSpecifierCst;
    if (memElementType == rewriter.getF32Type() ||
        memElementType == rewriter.getF64Type()) {
      formatSpecifierCst = getOrCreateGlobalString(
          loc, rewriter, "frmt_spec", StringRef("%f \0", 4), parentModule);
    } else if (memElementType == rewriter.getI8Type() ||
               memElementType == rewriter.getI32Type()) {
      formatSpecifierCst = getOrCreateGlobalString(
          loc, rewriter, "frmt_spec", StringRef("%d \0", 4), parentModule);
    }
    Value newLineCst = getOrCreateGlobalString(
        loc, rewriter, "nl", StringRef("\n\0", 2), parentModule);
    SmallVector<Value, 4> loopIvs;
    for (unsigned i = 0, e = memRefShape.size(); i != e; ++i) {
      auto lowerBound = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      auto upperBound =
          rewriter.create<arith::ConstantIndexOp>(loc, memRefShape[i]);
      auto step = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      auto loop =
          rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
      for (Operation &nested : *loop.getBody())
        rewriter.eraseOp(&nested);
      loopIvs.push_back(loop.getInductionVar());

      rewriter.setInsertionPointToEnd(loop.getBody());

      if (i != e - 1)
        rewriter.create<LLVM::CallOp>(loc, getPrintfType(context), printfRef,
                                      newLineCst);
      rewriter.create<scf::YieldOp>(loc);
      rewriter.setInsertionPointToStart(loop.getBody());
    }

    auto printOp = cast<gemmini::PrintOp>(op);
    Value elementLoad =
        rewriter.create<memref::LoadOp>(loc, printOp.getInput(), loopIvs);
    if (elementLoad.getType() == rewriter.getF32Type())
      elementLoad = rewriter.create<mlir::LLVM::FPExtOp>(
          loc, rewriter.getF64Type(), elementLoad);
    else if (elementLoad.getType() == rewriter.getI8Type())
      elementLoad = rewriter.create<mlir::LLVM::SExtOp>(
          loc, rewriter.getI32Type(), elementLoad);
    rewriter.create<LLVM::CallOp>(
        loc, getPrintfType(context), printfRef,
        ArrayRef<Value>({formatSpecifierCst, elementLoad}));

    rewriter.eraseOp(op);
    return success();
  }

private:
  static LLVM::LLVMFunctionType getPrintfType(MLIRContext *context) {
    auto llvmI32Ty = IntegerType::get(context, 32);
    auto llvmPtr = LLVM::LLVMPointerType::get(context);
    return LLVM::LLVMFunctionType::get(llvmI32Ty, llvmPtr, true);
  }

  static FlatSymbolRefAttr getOrInsertPrintf(PatternRewriter &rewriter,
                                             ModuleOp module) {
    auto *context = module.getContext();
    if (module.lookupSymbol<LLVM::LLVMFuncOp>("printf"))
      return SymbolRefAttr::get(context, "printf");

    PatternRewriter::InsertionGuard insertGuard(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    rewriter.create<LLVM::LLVMFuncOp>(module.getLoc(), "printf",
                                      getPrintfType(context));
    return SymbolRefAttr::get(context, "printf");
  }

  static Value getOrCreateGlobalString(Location loc, OpBuilder &builder,
                                       StringRef name, StringRef value,
                                       ModuleOp module) {
    LLVM::GlobalOp global;
    if (!(global = module.lookupSymbol<LLVM::GlobalOp>(name))) {
      OpBuilder::InsertionGuard insertGuard(builder);
      builder.setInsertionPointToStart(module.getBody());
      auto type = LLVM::LLVMArrayType::get(
          IntegerType::get(builder.getContext(), 8), value.size());
      global = builder.create<LLVM::GlobalOp>(loc, type, true,
                                              LLVM::Linkage::Internal, name,
                                              builder.getStringAttr(value), 0);
    }

    Value globalPtr = builder.create<LLVM::AddressOfOp>(loc, global);
    Value cst0 = builder.create<LLVM::ConstantOp>(loc, builder.getI64Type(),
                                                  builder.getIndexAttr(0));
    return builder.create<LLVM::GEPOp>(
        loc, LLVM::LLVMPointerType::get(builder.getContext()), global.getType(),
        globalPtr, ArrayRef<Value>({cst0, cst0}));
  }
};

namespace {

class LowerGemminiToLLVMPass
    : public PassWrapper<LowerGemminiToLLVMPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerGemminiToLLVMPass)
  StringRef getArgument() const final { return "lower-gemmini"; }
  StringRef getDescription() const final {
    return "gemmini dialect lowering pass.";
  }
  LowerGemminiToLLVMPass() = default;
  LowerGemminiToLLVMPass(const LowerGemminiToLLVMPass &) {}

  Option<std::string> hardwareTarget{
      *this, "target", llvm::cl::desc("Optional Chipyard target: 1x16 or 4x8"),
      llvm::cl::init("")};
  Option<int64_t> dim{*this, "dim", llvm::cl::desc("Size of systolic array."),
                      llvm::cl::init(16)};
  Option<int64_t> addrLen{*this, "addr_len",
                          llvm::cl::desc("The length of address."),
                          llvm::cl::init(32)};
  Option<int64_t> accRows{*this, "acc_rows", llvm::cl::desc("The row of acc."),
                          llvm::cl::init(1024)};
  Option<int64_t> bankRows{*this, "bank_rows",
                           llvm::cl::desc("The row of the bank."),
                           llvm::cl::init(4096)};
  Option<int64_t> vpuVlen{*this, "vpu_vlen",
                          llvm::cl::desc("Maximum vector length in elements."),
                          llvm::cl::init(128)};
  Option<int64_t> vpuSpadElements{
      *this, "vpu_spad_elements",
      llvm::cl::desc("VPU vector memory capacity in elements."),
      llvm::cl::init(65536)};
  Option<int64_t> vpuBankElements{
      *this, "vpu_bank_elements",
      llvm::cl::desc("Elements per VPU vector memory bank."),
      llvm::cl::init(16384)};
  Option<int64_t> vpuStateEntries{
      *this, "vpu_state_entries",
      llvm::cl::desc("VPU floating-point state entries."),
      llvm::cl::init(2048)};
  Option<int64_t> vpuLoopEntries{
      *this, "vpu_loop_entries",
      llvm::cl::desc("VPU loop instruction buffer entries."),
      llvm::cl::init(256)};
  Option<int64_t> vpuLoopDepth{*this, "vpu_loop_depth",
                               llvm::cl::desc("VPU loop stack depth."),
                               llvm::cl::init(4)};

  Option<int64_t> vpuDmaMaxRows{
      *this, "vpu_dma_max_rows",
      llvm::cl::desc("Maximum rows in a VPU DMA descriptor"),
      llvm::cl::init(128)};
  Option<int64_t> vpuChunkRows{*this, "vpu_chunk_rows",
                               llvm::cl::desc("Nonlinear software chunk limit"),
                               llvm::cl::init(4194303)};
  Option<bool> vpuExternalMemory{
      *this, "vpu_external_memory",
      llvm::cl::desc("VPU uses external vector memory."), llvm::cl::init(true)};
  Option<int64_t> eventIds{
      *this, "event-ids",
      llvm::cl::desc("Gemmini/VPU registration event IDs of the target "
                     "hardware: 8 (three-bit ABI) or 16 (EventTracker "
                     "with ID bit 3)."),
      llvm::cl::init(8)};
  Option<bool> hostFormatsOnly{
      *this, "host-formats-only",
      llvm::cl::desc("Stop after placement, host-boundary rewrites and "
                     "decode-attention expansion, before CPU loops and LLVM "
                     "lowering (for inspection)"),
      llvm::cl::init(false)};
  Option<bool> matmulStepLoops{
      *this, "matmul-step-loops",
      llvm::cl::desc("Emit the uniform J tiles and middle K steps of host "
                     "matmul jobs as execution-time loops (false: fully "
                     "unrolled commands)"),
      llvm::cl::init(true)};
  Option<bool> vpuBf16Store{
      *this, "vpu-bf16-store",
      llvm::cl::desc("The target VPU supports BF16 host stores "
                     "(H_STORE_V funct1 bit 1, VPU_HAS_BF16_HOST_STORE)."),
      llvm::cl::init(false)};
  Option<bool> accAStride{
      *this, "acc-a-stride",
      llvm::cl::desc("The target LoopMatmul reads an ACC-resident A through "
                     "an explicit tile-row stride (LOOP_WS_CONFIG_BOUNDS "
                     "rs1[63:48], GEMMINI_LOOP_WS_ACC_A_STRIDE): ACC A "
                     "matmuls and attention PV take K steps"),
      llvm::cl::init(false)};
  Option<bool> prefillChain{
      *this, "prefill-chain",
      llvm::cl::desc("Chain the query-block units of a pipelined causal "
                     "prefill attention like decode units (the next QK_0 "
                     "after the last PV, no fence or initialization between "
                     "units); false: every unit fenced (the earlier order)"),
      llvm::cl::init(true)};
  Option<bool> prefillPvStore{
      *this, "prefill-pv-store",
      llvm::cl::desc("A pipelined prefill unit's output leaves through its "
                     "last PV's LOOP_WS (R' scales O and the probabilities "
                     "by 1/l first); false: O /= l and a VPU store"),
      llvm::cl::init(true)};
  Option<bool> attentionCPrograms{
      *this, "attention-c-programs",
      llvm::cl::desc("Attention VPU programs: omit dead first-alpha initialization, "
                     "combine final rescale/normalization as the C fold program"),
      llvm::cl::init(false)};
  Option<bool> decodePvStore{
      *this, "decode-pv-store",
      llvm::cl::desc("A pipelined decode unit's output leaves through its "
                     "last PV's LOOP_WS, as prefill-pv-store; false: O /= l "
                     "and a VPU store"),
      llvm::cl::init(true)};
  Option<bool> attentionCBoundaries{
      *this, "attention-c-boundaries",
      llvm::cl::desc("Continue compatible prefill/decode units as one block sequence; preserve the C boundary issue order."),
      llvm::cl::init(false)};
  Option<bool> compactCommandPrograms{
      *this, "compact-command-programs",
      llvm::cl::desc("Share repeated scheduled command packets using native helpers."),
      llvm::cl::init(false)};
  Option<int64_t> compactMinCommands{
      *this, "compact-min-commands", llvm::cl::init(256)};
  Option<bool> compactRoundtrip{
      *this, "compact-command-roundtrip",
      llvm::cl::desc("Validation: expand generated compact loops/helpers before code generation."),
      llvm::cl::init(false)};
  Option<bool> commandOperandPool{
      *this, "command-operand-pool",
      llvm::cl::desc("Load large constant command operands from a readonly pool near each use."),
      llvm::cl::init(false)};
  Option<std::string> accModePolicy{
      *this, "acc-mode-policy",
      llvm::cl::desc(
          "Shared 4x8 ACC bank mapping: region (plain for dense-only "
          "regions, additive swizzle wherever the VPU or a resident value "
          "uses the ACC, set at drained region boundaries), resident-add "
          "(every resident start sets the swizzle, never plain) or none (no "
          "setting: the reset mapping). Other targets have one mapping"),
      llvm::cl::init("region")};

  Option<std::string> elemType{*this, "elem_t",
                               llvm::cl::desc("The type of elem_t."),
                               llvm::cl::init("i8")};
  Option<std::string> accType{*this, "acc_t",
                              llvm::cl::desc("The type of acc_t."),
                              llvm::cl::init("i32")};

  // Override explicitly to allow conditional dialect dependence.
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect>();
    registry.insert<arith::ArithDialect>();
    registry.insert<memref::MemRefDialect>();
    registry.insert<scf::SCFDialect>();
    registry.insert<gemmini::GemminiDialect>();
    registry.insert<linalg::LinalgDialect>();
  }

  void runOnOperation() override;

private:
  LogicalResult lowerModule(ModuleOp module);
};
} // namespace

void LowerGemminiToLLVMPass::runOnOperation() {
  MLIRContext *context = &getContext();
  ModuleOp module = getOperation();
  if (eventIds != 8 && eventIds != 16) {
    module.emitError("event-ids must be 8 or 16");
    signalPassFailure();
    return;
  }
  if (accModePolicy != "region" && accModePolicy != "resident-add" &&
      accModePolicy != "none") {
    module.emitError("acc-mode-policy must be region, resident-add or none");
    signalPassFailure();
    return;
  }
  if (!hardwareTarget.empty() && hardwareTarget != "1x16" && hardwareTarget != "4x8") {
    module.emitError("target must be 1x16 or 4x8");
    return signalPassFailure();
  }
  module->setAttr("gemmini.acc_mode_policy",
                  StringAttr::get(context, hardwareTarget == "4x8"
                                               ? StringRef(accModePolicy)
                                               : StringRef("fixed")));
  module->setAttr("gemmini.event_ids",
                  IntegerAttr::get(IntegerType::get(context, 64), eventIds));
  if (vpuBf16Store)
    module->setAttr("gemmini.vpu_bf16_store", UnitAttr::get(context));
  if (accAStride)
    module->setAttr("gemmini.acc_a_stride", UnitAttr::get(context));
  module->setAttr("gemmini.vector_length",
                  IntegerAttr::get(IntegerType::get(context, 64), vpuVlen));
  if (failed(lowerModule(module)))
    signalPassFailure();
}

LogicalResult LowerGemminiToLLVMPass::lowerModule(ModuleOp module) {
  MLIRContext *context = &getContext();
  // The default elem_t is int8_t,
  // so the default size of elem_t is 1 type.
  size_t sizeOfElemT = sizeof(int8_t);
  if (elemType == "f32")
    sizeOfElemT = sizeof(float);
  else if (elemType == "bf16")
    sizeOfElemT = 2;
  // The default acc_t is int32_t,
  // so the default size of acc_t is 4 type.
  size_t sizeOfAccT = sizeof(int32_t);
  if (accType == "f32")
    sizeOfAccT = sizeof(float);
  LLVMTypeConverter converter(context);
  RewritePatternSet patterns(context);
  LLVMConversionTarget target(*context);
  forwardGemminiTransposedInputs(module);
  convertGemminiResultSlices(module);
  RewritePatternSet placementPatterns(context);
  populateGemminiAllocaPlacementPatterns(
      placementPatterns, dim, accRows, vpuStateEntries, bankRows,
      vpuSpadElements, hardwareTarget);
  if (failed(applyPatternsAndFoldGreedily(module, std::move(placementPatterns))))
    return failure();
  annotateGemminiArgumentAliases(module);
  finalizeGemminiHostFormats(module);
  forwardGemminiHostCopies(module);
  if (!prefillChain)
    module->setAttr("gemmini.prefill_fenced", UnitAttr::get(context));
  if (!prefillPvStore)
    module->setAttr("gemmini.prefill_vpu_store", UnitAttr::get(context));
  if (attentionCPrograms)
    module->setAttr("gemmini.attention_c_programs", UnitAttr::get(context));
  if (!decodePvStore)
    module->setAttr("gemmini.decode_vpu_store", UnitAttr::get(context));
  if (attentionCBoundaries) {
    module->setAttr("gemmini.attention_c_boundaries", UnitAttr::get(context));
    module->setAttr("gemmini.decode_stream_lookahead", UnitAttr::get(context));
  }
  // Decode attention keeps one placed operation until here; its KV-block
  // loop uses the scratch addresses and final output format.
  if (failed(expandGemminiDecodeAttention(module, dim, accRows, bankRows,
                                          hardwareTarget)))
    return failure();
  if (failed(expandGemminiPrefillAttention(module, dim, accRows, bankRows,
                                           hardwareTarget)))
    return failure();
  planGemminiAccModes(module);
  if (hostFormatsOnly)
    return success();
  OpPassManager hostLoops(ModuleOp::getOperationName());
  hostLoops.addPass(memref::createExpandStridedMetadataPass());
  hostLoops.addPass(createConvertLinalgToLoopsPass());
  arith::ArithExpandOpsPassOptions expand;
  expand.includeBf16 = true;
  hostLoops.addPass(arith::createArithExpandOpsPass(expand));
  if (failed(runPipeline(hostLoops, module)))
    return failure();
  configureGemminiLegalizeForExportTarget(target);
  // A lowering may build an scf.for (matmul J-tile loops); its terminator is
  // removed when the SCF-to-CF patterns lower the loop itself.
  target.addLegalOp<scf::YieldOp>();
  target.addIllegalOp<gemmini::MatmulOp, gemmini::VpuOnlineSoftmaxOp,
                      gemmini::VpuRescaleOp, gemmini::StoreOp,
                      gemmini::DecodeAttentionOp,
                      gemmini::PrefillAttentionOp>();
  populateGemminiLegalizeForLLVMExportPatterns(
      converter, patterns, dim, addrLen, accRows, bankRows, sizeOfElemT,
      sizeOfAccT, vpuVlen, vpuSpadElements, vpuBankElements, vpuStateEntries,
      vpuLoopEntries, vpuLoopDepth, vpuDmaMaxRows, vpuChunkRows,
      vpuExternalMemory, hardwareTarget, elemType, accType, matmulStepLoops);
  populateAffineToStdConversionPatterns(patterns);
  populateSCFToControlFlowConversionPatterns(patterns);
  mlir::arith::populateArithToLLVMConversionPatterns(converter, patterns);
  populateFinalizeMemRefToLLVMConversionPatterns(converter, patterns);
  cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
  populateFuncToLLVMConversionPatterns(converter, patterns);
  patterns.add<PrintOpLowering>(&getContext());
  if (failed(applyPartialConversion(module, target, std::move(patterns))))
    return failure();
  if (commandOperandPool || compactCommandPrograms) {
    // Keep accelerator commands and their ordering intact. Fold only the
    // CPU operand arithmetic, then materialize expensive i64 constants by
    // readonly loads instead of long immediate sequences / long live ranges.
    OpPassManager fold(ModuleOp::getOperationName());
    fold.addPass(createCanonicalizerPass());
    fold.addPass(createCSEPass());
    if (failed(runPipeline(fold, module))) return failure();
    if (compactCommandPrograms) {
      if (failed(compactGemminiCommandPrograms(module, compactMinCommands)))
        return failure();
      OpPassManager clean(ModuleOp::getOperationName());
      clean.addPass(createCanonicalizerPass());
      clean.addPass(createCSEPass());
      if (failed(runPipeline(clean, module))) return failure();
      if (failed(loopGemminiCommandPrograms(module, compactRoundtrip))) return failure();
      OpPassManager finalClean(ModuleOp::getOperationName());
      finalClean.addPass(createCanonicalizerPass());
      finalClean.addPass(createCSEPass());
      if (failed(runPipeline(finalClean, module))) return failure();
    }
    if (!commandOperandPool) return success();
    SmallVector<std::pair<Operation *, unsigned>> uses;
    SmallVector<int64_t> values;
    std::map<int64_t, unsigned> indices;
    module.walk([&](Operation *op) {
      if (!op->getName().getStringRef().starts_with("gemmini.intr.")) return;
      for (unsigned n = 0; n < std::min<unsigned>(2, op->getNumOperands()); ++n) {
        auto c = op->getOperand(n).getDefiningOp<LLVM::ConstantOp>();
        if (!c) continue;
        auto a = dyn_cast<IntegerAttr>(c.getValue());
        if (!a || !a.getType().isInteger(64)) continue;
        int64_t value = a.getInt();
        // Small immediates and 32-bit values are already cheap to build.
        if (value >= INT32_MIN && value <= INT32_MAX) continue;
        // Pure shifts are cheap when their one-bit seed is already live.
        uint64_t u = static_cast<uint64_t>(value);
        if (u && !(u & (u - 1))) continue;
        if (!indices.count(value)) {
          indices[value] = values.size(); values.push_back(value);
        }
        uses.push_back({op, n});
      }
    });
    if (!values.empty()) {
      OpBuilder b(module.getContext());
      auto i64 = b.getI64Type();
      auto ptr = LLVM::LLVMPointerType::get(module.getContext());
      SmallVector<LLVM::GlobalOp> pools;
      for (unsigned start = 0; start < values.size(); start += 240) {
        auto part = ArrayRef<int64_t>(values).slice(start, std::min<size_t>(240, values.size() - start));
        auto type = LLVM::LLVMArrayType::get(i64, part.size());
        auto data = DenseIntElementsAttr::get(RankedTensorType::get({int64_t(part.size())}, i64), part);
        b.setInsertionPointToStart(module.getBody());
        pools.push_back(b.create<LLVM::GlobalOp>(module.getLoc(), type, true,
            LLVM::Linkage::Internal, "__tvela_command_pool_" + std::to_string(pools.size()), data, 64));
      }
      // Bound operand reuse to a short command window. In particular the
      // event bits of adjacent VPU instructions are identical; small opcode
      // differences need one ADDI, not another dependent pool load. Keep
      // at most four recent values live, within one basic block, so this
      // cannot recreate the unbounded constant live ranges pooling avoids.
      struct RecentOperand { int64_t bits; Value value; unsigned command; };
      SmallVector<RecentOperand, 4> recent;
      Operation *lastCommand = nullptr;
      Block *lastBlock = nullptr;
      unsigned command = 0;
      for (auto [op, n] : uses) {
        const bool reuseOperands = attentionFlag(op, "gemmini.attention_c_boundaries");
        auto c = op->getOperand(n).getDefiningOp<LLVM::ConstantOp>();
        int64_t bits = cast<IntegerAttr>(c.getValue()).getInt();
        unsigned at = indices[bits];
        auto pool = pools[at / 240];
        b.setInsertionPoint(op);
        if (op != lastCommand) { ++command; lastCommand = op; }
        if (op->getBlock() != lastBlock) { recent.clear(); lastBlock = op->getBlock(); }
        llvm::erase_if(recent, [&](const RecentOperand &r) { return command - r.command > 8; });
        Value operand;
        if (reuseOperands) {
          for (const auto &r : llvm::reverse(recent)) {
            // Unsigned subtraction avoids overflow at the signed boundary.
            uint64_t delta = uint64_t(bits) - uint64_t(r.bits);
            if (delta > 2047 && delta < uint64_t(-2048)) continue;
            if (!delta) operand = r.value;
            else {
              Value offset = b.create<LLVM::ConstantOp>(op->getLoc(), i64, b.getI64IntegerAttr(int64_t(delta)));
              operand = b.create<LLVM::AddOp>(op->getLoc(), r.value, offset);
            }
            break;
          }
        }
        if (!operand) {
        Value base = b.create<LLVM::AddressOfOp>(op->getLoc(), pool);
        Value address = b.create<LLVM::GEPOp>(op->getLoc(), ptr, pool.getType(), base,
            ArrayRef<LLVM::GEPArg>{0, int32_t(at % 240)});
        auto load = b.create<LLVM::LoadOp>(op->getLoc(), i64, address);
        load.setVolatile_(true); load.setAlignment(8);
          operand = load;
        }
        op->setOperand(n, operand);
        if (reuseOperands) {
          llvm::erase_if(recent, [&](const RecentOperand &r) { return r.bits == bits; });
          if (recent.size() == 4) recent.erase(recent.begin());
          recent.push_back({bits, operand, command});
        }
      }
      module->setAttr("gemmini.command_pool_values", b.getI64IntegerAttr(values.size()));
    }
  }
  return success();
}
namespace mlir {
namespace npu {
void registerLowerGemminiPass() {
  PassRegistration<LowerGemminiToLLVMPass>();
}
} // namespace npu
} // namespace mlir
