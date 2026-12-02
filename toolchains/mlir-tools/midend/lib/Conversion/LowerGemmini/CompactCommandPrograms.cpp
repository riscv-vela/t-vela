//===----------------------------------------------------------------------===//
// Factor repeated command packets after scheduling. Each helper has one fixed
// opcode sequence; only nonconstant command operands become arguments. CPU
// memory operations, fences, profiling and commands returning values are hard
// boundaries. Thus calls neither change command order nor introduce a drain.
//===----------------------------------------------------------------------===//

#include "CompactCommandPrograms.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include <map>
#include <optional>

using namespace mlir;

namespace {
struct Packet {
  SmallVector<Operation *> commands;
  SmallVector<Value> parameters;
  std::string key;
};

static std::optional<int64_t> constant(Value value) {
  auto c = value.getDefiningOp<LLVM::ConstantOp>();
  if (!c) return std::nullopt;
  auto a = dyn_cast<IntegerAttr>(c.getValue());
  if (!a || !a.getType().isInteger(64)) return std::nullopt;
  return a.getInt();
}

static bool pure(Operation *op) {
  // Region-free arithmetic and pointer formation can stay at the call site.
  // Never move a load, even when MLIR considers it speculatable.
  return op->getNumRegions() == 0 && isMemoryEffectFree(op) &&
         !isa<LLVM::LoadOp, LLVM::CallOp, LLVM::InlineAsmOp>(op) &&
         !op->hasTrait<OpTrait::IsTerminator>();
}

static bool finish(Packet &p) {
  if (p.commands.size() < 8) return false;
  llvm::raw_string_ostream key(p.key);
  llvm::DenseMap<Value, unsigned> parameters;
  for (Operation *op : p.commands) {
    key << op->getName() << '[';
    op->getAttrDictionary().print(key);
    key << ']';
    for (Value value : op->getOperands()) {
      if (!value.getType().isInteger(64)) return false;
      if (auto bits = constant(value)) {
        key << 'c' << *bits << ';';
      } else {
        auto [it, fresh] = parameters.try_emplace(value, p.parameters.size());
        if (fresh) p.parameters.push_back(value);
        key << 'a' << it->second << ';';
      }
    }
    key << '/';
  }
  // Keep parameters in argument registers. Smaller packets with many live
  // operands do not repay call/stack traffic and remain in the original code.
  if (p.parameters.size() > 8) return false;
  // Every argument must be available at the first command. Pure definitions
  // between commands will be hoisted by the caller builder below.
  return true;
}

// The anchors are stationary commands/calls; only pure operands move. Cache
// their position relative to these anchors rather than repeatedly rebuilding
// MLIR's whole-block operation order after every individual operand move.
// Even positions name original operations. An operand hoisted before an
// anchor gets that anchor's position minus one. Pure operations with the same
// odd position need no ordering among themselves: queries always use a
// stationary anchor, and recursive hoisting preserves their dependencies.
class HoistOrder {
  llvm::DenseSet<Block *> indexed;
  llvm::DenseMap<Operation *, uint64_t> positions;

  void index(Block *block) {
    indexed.insert(block);
    uint64_t position = 2;
    for (Operation &op : *block) {
      positions[&op] = position;
      position += 2;
    }
  }

public:
  void hoist(Value value, Operation *before) {
    Operation *op = value.getDefiningOp();
    if (!op || op->getBlock() != before->getBlock()) return;
    Block *block = before->getBlock();
    if (!indexed.contains(block) || !positions.count(op) || !positions.count(before))
      index(block);
    assert(!pure(before) && "hoist anchor must remain stationary");
    if (positions[op] < positions[before]) return;
    assert(pure(op) && "packet operand defined by an intervening side effect");
    for (Value operand : op->getOperands()) hoist(operand, before);
    op->moveBefore(before);
    positions[op] = positions[before] - 1;
  }
};

// Linear expressions over invariant SSA values include descriptor strides.
// Arithmetic is modulo 2^64, matching the generated integer address operations.
struct Address {
  SmallVector<std::pair<Value, uint64_t>> terms;
  uint64_t offset = 0;
};

static Address combine(Address a, const Address &b, uint64_t scale = 1) {
  a.offset += scale * b.offset;
  for (auto [v, n] : b.terms) {
    auto it = llvm::find_if(a.terms, [&](auto term) { return term.first == v; });
    if (it == a.terms.end()) {
      if (scale * n != 0) a.terms.push_back({v, scale * n});
    } else {
      it->second += scale * n;
      if (!it->second) a.terms.erase(it);
    }
  }
  return a;
}

static Address address(Value value, unsigned depth = 0) {
  if (auto bits = constant(value)) return {{}, uint64_t(*bits)};
  if (depth < 16) {
    if (auto add = value.getDefiningOp<LLVM::AddOp>())
      return combine(address(add.getLhs(), depth + 1), address(add.getRhs(), depth + 1));
    if (auto sub = value.getDefiningOp<LLVM::SubOp>())
      return combine(address(sub.getLhs(), depth + 1), address(sub.getRhs(), depth + 1), uint64_t(-1));
    if (auto mul = value.getDefiningOp<LLVM::MulOp>()) {
      for (unsigned k : {0u, 1u})
        if (auto bits = constant(mul->getOperand(k)))
          return combine({}, address(mul->getOperand(1 - k), depth + 1), uint64_t(*bits));
    }
    if (auto cast = value.getDefiningOp<LLVM::PtrToIntOp>())
      return {{{cast.getArg(), 1}}, 0};
  }
  return {{{value, 1}}, 0};
}

static bool equal(const Address &a, const Address &b) {
  if (a.offset != b.offset || a.terms.size() != b.terms.size()) return false;
  for (auto [v, n] : a.terms) {
    auto it = llvm::find_if(b.terms, [&](auto term) { return term.first == v; });
    if (it == b.terms.end() || it->second != n) return false;
  }
  return true;
}

static bool issueCall(LLVM::CallOp call) {
  return call && call.getCallee() &&
         call.getCallee()->starts_with("__tvela_issue_") && !call->getNumResults();
}

static Value materialize(OpBuilder &b, Location loc, const Address &a) {
  auto i64 = b.getI64Type();
  auto c = [&](uint64_t n) -> Value {
    return b.create<LLVM::ConstantOp>(loc, i64, b.getI64IntegerAttr(int64_t(n)));
  };
  Value result;
  // Roots retain deterministic expression traversal order.
  for (auto [v, n] : a.terms) {
    Value term = isa<LLVM::LLVMPointerType>(v.getType()) ?
        b.create<LLVM::PtrToIntOp>(loc, i64, v).getResult() : v;
    if (n != 1) term = b.create<LLVM::MulOp>(loc, term, c(n));
    result = result ? b.create<LLVM::AddOp>(loc, result, term).getResult() : term;
  }
  if (!result) return c(a.offset);
  return a.offset ? b.create<LLVM::AddOp>(loc, result, c(a.offset)).getResult() : result;
}

static Value materialize(OpBuilder &b, Location loc, const Address &a,
                         const Address &stride, Value iteration) {
  Value base = materialize(b, loc, a);
  if (stride.terms.empty() && !stride.offset) return base;
  Value step = materialize(b, loc, stride);
  Value advance = b.create<LLVM::MulOp>(loc, step, iteration);
  return b.create<LLVM::AddOp>(loc, base, advance);
}

static void repeatCalls(MutableArrayRef<LLVM::CallOp> calls, int64_t &loops,
                        int64_t &saved, HoistOrder &order) {
  for (size_t first = 0; first + 2 < calls.size();) {
    size_t bestPeriod = 0, bestRepeats = 0, bestSaving = 0;
    SmallVector<SmallVector<Address>> bestArgs;
    SmallVector<SmallVector<Address>> bestStrides;
    // A bounded search covers parity/event rotations and P/D stage bundles.
    // It does not perform another scheduling search or change their order.
    for (size_t period = 1; period <= 32 && first + 3 * period <= calls.size(); ++period) {
      SmallVector<SmallVector<Address>> args(period);
      SmallVector<SmallVector<Address>> strides(period);
      bool ok = true;
      for (size_t j = 0; j < period && ok; ++j) {
        auto a = calls[first + j], b = calls[first + period + j];
        if (a.getCallee() != b.getCallee() || a->getNumOperands() != b->getNumOperands()) { ok = false; break; }
        for (auto [x, y] : llvm::zip(a->getOperands(), b->getOperands())) {
          Address ax = address(x), ay = address(y);
          args[j].push_back(ax); strides[j].push_back(combine(ay, ax, uint64_t(-1)));
        }
      }
      if (!ok) continue;
      size_t repeats = 2;
      while (first + (repeats + 1) * period <= calls.size()) {
        for (size_t j = 0; j < period && ok; ++j) {
          auto next = calls[first + repeats * period + j];
          if (next.getCallee() != calls[first + j].getCallee() ||
              next->getNumOperands() != args[j].size()) { ok = false; break; }
          for (auto [k, operand] : llvm::enumerate(next->getOperands())) {
            Address got = address(operand);
            if (!equal(got, combine(args[j][k], strides[j][k], repeats))) { ok = false; break; }
          }
        }
        if (!ok) break;
        ++repeats;
      }
      size_t saving = (repeats - 1) * period;
      if (repeats >= 3 && saving > bestSaving) {
        bestSaving = saving; bestPeriod = period; bestRepeats = repeats;
        bestArgs = std::move(args); bestStrides = std::move(strides);
      }
    }
    if (!bestPeriod) { ++first; continue; }
    Operation *begin = calls[first];
    for (auto *group : {&bestArgs, &bestStrides})
      for (auto &args : *group)
        for (Address &a : args)
          for (auto [v, n] : a.terms) order.hoist(v, begin);
    OpBuilder emit(begin);
    Location loc = begin->getLoc();
    Value zero = emit.create<arith::ConstantIntOp>(loc, 0, 64);
    Value end = emit.create<arith::ConstantIntOp>(loc, bestRepeats, 64);
    Value one = emit.create<arith::ConstantIntOp>(loc, 1, 64);
    auto loop = emit.create<scf::ForOp>(loc, zero, end, one);
    loop->setAttr("gemmini.compact_loop", emit.getUnitAttr());
    OpBuilder body = OpBuilder::atBlockBegin(loop.getBody());
    Value iteration = loop.getInductionVar();
    for (size_t j = 0; j < bestPeriod; ++j) {
      SmallVector<Value> arguments;
      for (size_t k = 0; k < bestArgs[j].size(); ++k)
        arguments.push_back(materialize(body, loc, bestArgs[j][k], bestStrides[j][k], iteration));
      body.create<LLVM::CallOp>(loc, TypeRange{}, *calls[first + j].getCallee(), arguments);
    }
    for (size_t j = 0; j < bestPeriod * bestRepeats; ++j) calls[first + j].erase();
    first += bestPeriod * bestRepeats;
    ++loops; saved += bestSaving;
  }
}
} // namespace

LogicalResult mlir::compactGemminiCommandPrograms(ModuleOp module,
                                                 int64_t minimum) {
  SmallVector<Packet> packets;
  module.walk([&](LLVM::LLVMFuncOp function) {
    if (function.isExternal() || function.getName().starts_with("__tvela_issue_"))
      return;
    int64_t count = 0;
    function.walk([&](Operation *op) {
      count += op->getName().getStringRef().starts_with("gemmini.intr.");
    });
    if (count < minimum) return;
    for (Block &block : function.getBody()) {
      Packet current;
      enum Kind { None, Vpu, Matrix } kind = None;
      unsigned depth = 0;
      for (Operation &operation : block) {
        Operation *op = &operation;
        StringRef name = op->getName().getStringRef();
        bool intr = name.starts_with("gemmini.intr.");
        bool start = name == "gemmini.intr.chipyard_vpu_loop_start";
        bool end = name == "gemmini.intr.chipyard_vpu_loop_end";
        if (kind == None) {
          if (start) { kind = Vpu; depth = 0; }
          else if (name == "gemmini.intr.chipyard_config_ex") kind = Matrix;
          else continue;
          current = Packet{};
        }
        if (!intr) {
          if (!pure(op)) { kind = None; current = Packet{}; depth = 0; }
          continue;
        }
        bool allowed = !op->getNumResults() &&
            (kind == Vpu ? name.starts_with("gemmini.intr.chipyard_vpu_") :
             name.starts_with("gemmini.intr.chipyard_config_") ||
             name.starts_with("gemmini.intr.chipyard_loop_ws"));
        if (!allowed) { kind = None; current = Packet{}; depth = 0; continue; }
        current.commands.push_back(op);
        if (kind == Vpu && start) ++depth;
        bool done = kind == Matrix ? name == "gemmini.intr.chipyard_loop_ws" :
                    end && --depth == 0;
        if (!done) continue;
        if (finish(current)) packets.push_back(std::move(current));
        kind = None;
      }
    }
  });

  std::map<std::string, SmallVector<Packet *>> groups;
  for (Packet &p : packets) groups[p.key].push_back(&p);
  int64_t helpers = 0, calls = 0, saved = 0;
  HoistOrder order;
  OpBuilder builder(module.getContext());
  for (auto &[key, group] : groups) {
    if (group.size() < 3) continue;
    Packet &example = *group.front();
    builder.setInsertionPointToEnd(module.getBody());
    std::string name = "__tvela_issue_" + std::to_string(helpers++);
    while (module.lookupSymbol(name)) name += "_";
    SmallVector<Type> types(example.parameters.size(), builder.getI64Type());
    auto type = LLVM::LLVMFunctionType::get(
        LLVM::LLVMVoidType::get(module.getContext()), types, false);
    auto helper = builder.create<LLVM::LLVMFuncOp>(
        example.commands.front()->getLoc(), name, type, LLVM::Linkage::Internal);
    helper->setAttr("passthrough", builder.getArrayAttr(
        {builder.getStringAttr("noinline"), builder.getStringAttr("nounwind")}));
    // Keep the operand-pool reuse policy of the source program.
    auto source = example.commands.front()->getParentOfType<LLVM::LLVMFuncOp>();
    if (auto attr = source->getAttr("gemmini.attention_c_boundaries"))
      helper->setAttr("gemmini.attention_c_boundaries", attr);
    Block *body = helper.addEntryBlock();
    OpBuilder emit = OpBuilder::atBlockEnd(body);
    IRMapping mapping;
    for (auto [i, parameter] : llvm::enumerate(example.parameters))
      mapping.map(parameter, body->getArgument(i));
    std::map<int64_t, Value> constants;
    for (Operation *command : example.commands) {
      for (Value value : command->getOperands()) {
        if (mapping.contains(value)) continue;
        int64_t bits = *constant(value);
        auto [it, fresh] = constants.try_emplace(bits);
        if (fresh) it->second = emit.create<LLVM::ConstantOp>(
            command->getLoc(), emit.getI64Type(), emit.getI64IntegerAttr(bits));
        mapping.map(value, it->second);
      }
      emit.clone(*command, mapping);
    }
    emit.create<LLVM::ReturnOp>(helper.getLoc(), ValueRange{});
    for (Packet *p : group) {
      Operation *first = p->commands.front();
      for (Value parameter : p->parameters) order.hoist(parameter, first);
      OpBuilder call(first);
      call.create<LLVM::CallOp>(first->getLoc(), TypeRange{}, name, p->parameters);
      for (Operation *command : p->commands) command->erase();
      ++calls;
    }
    saved += (group.size() - 1) * example.commands.size();
  }
  module->setAttr("gemmini.compact_helpers", builder.getI64IntegerAttr(helpers));
  module->setAttr("gemmini.compact_calls", builder.getI64IntegerAttr(calls));
  module->setAttr("gemmini.compact_commands_saved", builder.getI64IntegerAttr(saved));
  return success();
}

LogicalResult mlir::loopGemminiCommandPrograms(ModuleOp module, bool roundtrip) {
  int64_t loops = 0, saved = 0;
  HoistOrder order;
  module.walk([&](LLVM::LLVMFuncOp function) {
    if (function.isExternal() || function.getName().starts_with("__tvela_issue_")) return;
    for (Block &block : function.getBody()) {
      SmallVector<SmallVector<LLVM::CallOp>> runs;
      SmallVector<LLVM::CallOp> current;
      for (Operation &op : block) {
        if (auto call = dyn_cast<LLVM::CallOp>(op); issueCall(call)) {
          current.push_back(call);
        } else if (!pure(&op)) {
          if (!current.empty()) runs.push_back(std::move(current));
          current.clear();
        }
      }
      if (!current.empty()) runs.push_back(std::move(current));
      for (auto &run : runs) repeatCalls(run, loops, saved, order);
    }
  });
  OpBuilder b(module.getContext());
  module->setAttr("gemmini.compact_loops", b.getI64IntegerAttr(loops));
  module->setAttr("gemmini.compact_calls_saved", b.getI64IntegerAttr(saved));
  if (!roundtrip) return success();

  // Validation path: expand only loops and helpers introduced here, then let
  // canonicalization expose the original command operands for trace comparison.
  SmallVector<scf::ForOp> generated;
  module.walk<WalkOrder::PostOrder>([&](scf::ForOp loop) {
    if (loop->hasAttr("gemmini.compact_loop")) generated.push_back(loop);
  });
  for (scf::ForOp loop : generated) {
    auto count = loop.getUpperBound().getDefiningOp<arith::ConstantIntOp>();
    if (!count || loop.getNumResults()) return failure();
    OpBuilder emit(loop);
    for (int64_t i = 0; i < count.value(); ++i) {
      IRMapping mapping;
      Value index = emit.create<LLVM::ConstantOp>(loop.getLoc(), emit.getI64Type(), emit.getI64IntegerAttr(i));
      mapping.map(loop.getInductionVar(), index);
      for (Operation &op : loop.getBody()->without_terminator()) emit.clone(op, mapping);
    }
    loop.erase();
  }
  SmallVector<LLVM::CallOp> calls;
  module.walk([&](LLVM::CallOp call) { if (issueCall(call)) calls.push_back(call); });
  for (auto call : calls) {
    auto helper = module.lookupSymbol<LLVM::LLVMFuncOp>(*call.getCallee());
    IRMapping mapping;
    for (auto [arg, value] : llvm::zip(helper.getArguments(), call->getOperands())) mapping.map(arg, value);
    OpBuilder emit(call);
    for (Operation &op : helper.getBody().front().without_terminator()) emit.clone(op, mapping);
    call.erase();
  }
  SmallVector<LLVM::LLVMFuncOp> helpers;
  module.walk([&](LLVM::LLVMFuncOp function) {
    if (function.getName().starts_with("__tvela_issue_")) helpers.push_back(function);
  });
  for (auto helper : helpers) helper.erase();
  return success();
}

// Large mixed models have many static arenas, so more than one symbol can
// lie outside RISC-V's signed 32-bit PC-relative range. Keep their addresses
// in a small nearby table. Only initializers need absolute 64-bit relocations;
// each function loads its arena base once, without allocating/copying memory.
void mlir::indirectLargeHostArenaAddresses(ModuleOp module) {
  SmallVector<LLVM::GlobalOp> arenas;
  uint64_t bytes = 0;
  for (auto global : module.getOps<LLVM::GlobalOp>()) {
    if (!global.getSymName().starts_with("__tvela_arena_")) continue;
    Type type = global.getGlobalType();
    uint64_t size = 1;
    while (auto array = dyn_cast<LLVM::LLVMArrayType>(type)) {
      size *= array.getNumElements(); type = array.getElementType();
    }
    if (!type.isInteger(8)) continue;
    arenas.push_back(global); bytes += size;
  }
  if (bytes < (uint64_t(1) << 30)) return;
  auto pointer = LLVM::LLVMPointerType::get(module.getContext());
  auto type = LLVM::LLVMArrayType::get(pointer, arenas.size());
  OpBuilder b(module.getBodyRegion()); b.setInsertionPointToStart(module.getBody());
  auto table = b.create<LLVM::GlobalOp>(module.getLoc(), type, true,
      LLVM::Linkage::Internal, "__tvela_host_arena_bases", Attribute{}, 8);
  table.setSectionAttr(b.getStringAttr(".data.rel.ro.tvela_arena_bases"));
  table.getInitializerRegion().push_back(new Block());
  OpBuilder init = OpBuilder::atBlockBegin(&table.getInitializerRegion().front());
  Value aggregate = init.create<LLVM::UndefOp>(module.getLoc(), type);
  llvm::DenseMap<StringRef, unsigned> indices;
  for (auto [i, arena] : llvm::enumerate(arenas)) {
    indices[arena.getSymName()] = i;
    Value address = init.create<LLVM::AddressOfOp>(arena.getLoc(), arena);
    aggregate = init.create<LLVM::InsertValueOp>(arena.getLoc(), aggregate, address,
                                                 ArrayRef<int64_t>{int64_t(i)});
  }
  init.create<LLVM::ReturnOp>(module.getLoc(), aggregate);
  SmallVector<LLVM::AddressOfOp> references;
  module.walk([&](LLVM::AddressOfOp op) {
    if (op->getParentOfType<LLVM::LLVMFuncOp>() && indices.count(op.getGlobalName())) references.push_back(op);
  });
  for (auto op : references) {
    OpBuilder emit(op);
    Value base = emit.create<LLVM::AddressOfOp>(op.getLoc(), table);
    Value slot = emit.create<LLVM::GEPOp>(op.getLoc(), pointer, type, base,
        ArrayRef<LLVM::GEPArg>{0, int32_t(indices.lookup(op.getGlobalName()))});
    auto load = emit.create<LLVM::LoadOp>(op.getLoc(), pointer, slot);
    // Prevent constant folding back into an out-of-range direct address.
    load.setVolatile_(true);
    op.replaceAllUsesWith(load.getResult()); op.erase();
  }
  module->setAttr("gemmini.indirect_host_arenas", b.getI64IntegerAttr(arenas.size()));
}
