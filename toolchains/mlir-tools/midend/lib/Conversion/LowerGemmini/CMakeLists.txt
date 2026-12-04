add_mlir_library(LowerGemminiPass
  LowerGemminiPass.cpp
  CompactCommandPrograms.cpp

  LINK_LIBS PUBLIC
  npuGemminiTransforms
  MLIRArithTransforms
  MLIRLinalgTransforms
  MLIRMemRefTransforms
  )
