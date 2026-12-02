add_mlir_library(LowerLinalgToGemminiPass
  LowerLinalgToGemmini.cpp

  LINK_LIBS PUBLIC
  MLIRAnalysis
  npuTVela
  MLIRArithDialect
  MLIRControlFlowDialect
  npuGemmini
  npuGemminiTransforms
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRMemRefDialect
  MLIRPass
  MLIRTensorDialect
  MLIRSCFDialect
  MLIRTransformUtils
)
