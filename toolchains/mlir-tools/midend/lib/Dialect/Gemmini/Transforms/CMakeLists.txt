add_mlir_dialect_library(npuGemminiTransforms
  LegalizeForLLVMExport.cpp

  LINK_LIBS PUBLIC
  npuGemmini
  MLIRAnalysis
  MLIRControlFlowDialect
  MLIRIR
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRSCFUtils
  MLIRTransformUtils
  )
