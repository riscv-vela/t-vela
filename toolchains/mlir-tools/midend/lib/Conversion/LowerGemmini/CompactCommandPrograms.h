// Compact repeated, already scheduled command packets without rescheduling.
#ifndef TVELA_COMPACT_COMMAND_PROGRAMS_H
#define TVELA_COMPACT_COMMAND_PROGRAMS_H

#include "mlir/IR/BuiltinOps.h"

namespace mlir {
void indirectLargeHostArenaAddresses(ModuleOp module);
LogicalResult compactGemminiCommandPrograms(ModuleOp module, int64_t minimum);
LogicalResult loopGemminiCommandPrograms(ModuleOp module, bool roundtrip);
}
#endif
