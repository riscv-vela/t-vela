SELF_DIR := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
MLIR_TOOLS_DIR := $(abspath $(SELF_DIR)/../..)
REPO_ROOT := $(abspath $(MLIR_TOOLS_DIR)/../..)
CHIPYARD_ROOT ?= $(abspath $(REPO_ROOT)/../..)
TORCH_FRONTEND_DIR := $(REPO_ROOT)/toolchains/torch-mlir-fvela
FRONTEND_PYTHON ?= $(TORCH_FRONTEND_DIR)/.deps/venv/bin/python
FRONTEND_BUILD := $(TORCH_FRONTEND_DIR)/build
FRONTEND_READY := $(FRONTEND_BUILD)/.tvela-fvela-linalg-ready
TORCH_MLIR_PYTHONPATH := $(FRONTEND_BUILD)/tools/torch-mlir/python_packages/torch_mlir
PYTHONPATH := $(TORCH_MLIR_PYTHONPATH)
CXX_RUNTIME_DIR ?= $(firstword $(foreach d,$(TORCH_FRONTEND_DIR)/.deps/python312/lib $(CHIPYARD_ROOT)/.conda-env/lib,$(if $(wildcard $(d)/libstdc++.so.6),$(d))))
export PYTHONPATH
export LD_LIBRARY_PATH := $(CXX_RUNTIME_DIR)$(if $(LD_LIBRARY_PATH),:$(LD_LIBRARY_PATH))

NPU_BIN ?= $(MLIR_TOOLS_DIR)/build/bin
NPU_OPT := $(NPU_BIN)/npu-opt
NPU_TRANSLATE := $(NPU_BIN)/npu-translate
NPU_LLC := $(NPU_BIN)/npu-llc
RISCV_BIN ?= $(CHIPYARD_ROOT)/.conda-env/riscv-tools/bin
RUNTIME ?= baremetal
ifeq ($(RUNTIME),linux)
RISCV_PREFIX ?= riscv64-unknown-linux-gnu-
else ifeq ($(RUNTIME),baremetal)
RISCV_PREFIX ?= riscv64-unknown-elf-
else
$(error RUNTIME must be baremetal or linux)
endif
CC := $(RISCV_BIN)/$(RISCV_PREFIX)gcc
VPU_VLEN ?= 128
VPU_SPAD_ELEMENTS ?= 65536
VPU_BANK_ELEMENTS ?= 16384
VPU_STATE_ENTRIES ?= 2048
VPU_LOOP_ENTRIES ?= 256
VPU_LOOP_DEPTH ?= 4
VPU_DMA_MAX_ROWS ?= 128
VPU_CHUNK_ROWS ?= 4194303
VPU_EXTERNAL_MEMORY ?= true
VPU_HARDWARE = vpu_vlen=$(VPU_VLEN) vpu_spad_elements=$(VPU_SPAD_ELEMENTS) vpu_bank_elements=$(VPU_BANK_ELEMENTS) vpu_state_entries=$(VPU_STATE_ENTRIES) vpu_loop_entries=$(VPU_LOOP_ENTRIES) vpu_loop_depth=$(VPU_LOOP_DEPTH) vpu_dma_max_rows=$(VPU_DMA_MAX_ROWS) vpu_chunk_rows=$(VPU_CHUNK_ROWS) vpu_external_memory=$(VPU_EXTERNAL_MEMORY)
TARGET ?= 1x16
ALIGN_KV_BLOCKS ?= 0
PREFILL_CHAIN ?= 1
ATTENTION_COMMON_OPT ?= 1
# Preserve scheduled commands while sharing repeated CPU issue programs.
COMPACT_COMMAND_PROGRAMS ?= 1
COMPACT_MIN_COMMANDS ?= 256
MODEL ?= fa
VPU_KERNEL ?= silu
VPU_NATIVE_TORCH ?= 0
VPU_CPU_ONLY ?= 0
VPU_REPEATS ?= 1
ROWS ?= $(if $(filter llama2-mha,$(MODEL)),256,16)
SEQUENCE ?= $(if $(filter llama2-mha,$(MODEL)),4096,32)
DIM ?= $(if $(filter llama2-mha,$(MODEL)),128,32)
HEADS ?= $(if $(filter llama2-mha,$(MODEL)),32,1)
KV_HEADS ?= 0
QUERY_BASE ?= $(if $(filter llama2-mha,$(MODEL)),3840,0)
Q_BLOCK_ROWS ?= $(if $(filter llama2-mha,$(MODEL)),64,0)
KV_BLOCK_ROWS ?= $(if $(filter llama2-mha,$(MODEL)),256,0)
# Fused prefill attention as one compact operation expanded by lower-gemmini
# into execution-time head/query/KV-block loops (0: unrolled per head, query
# block and KV block in lower-tvela-attention).
PREFILL_LOOPS ?= 1
FA_PIPELINED ?= 1
PIPELINED ?= $(FA_PIPELINED)
FUSE_ATTENTION ?= 1
INTERMEDIATE_ROUNDING ?= elide
CAUSAL ?= 0
GEMMINI_COUNTER ?= 0
CYCLE_MEASURE ?= 1
STAGE_CYCLES ?= 0
PROFILER_TRACE ?= $(if $(filter llama2-mha,$(MODEL)),0,1)
VPU_COUNTERS ?= 0
TRACE_CAPACITY ?= 4096
PROFILE_KV_PREFIX ?= 0
HEAP_BYTES ?= 16777216
STACK_BYTES ?= 262144
BUILD_DIR ?= $(SELF_DIR)/build/$(TARGET)-$(MODEL)
SIMULATOR ?=
MAX_CYCLES ?= 20000000
override BUILD_DIR := $(abspath $(BUILD_DIR))
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := all

ifeq ($(TARGET),1x16)
GEMMINI_DIM ?= 16
GEMMINI_ACC_ROWS ?= 4096
GEMMINI_BANK_ROWS ?= 2048
GEMMINI_ENGINES ?= 1
else ifeq ($(TARGET),4x8)
GEMMINI_DIM ?= 8
GEMMINI_ACC_ROWS ?= 8192
GEMMINI_BANK_ROWS ?= 4096
GEMMINI_ENGINES ?= 4
else
$(error TARGET must be 1x16 or 4x8)
endif
GEMMINI_ADDR_LEN ?= 32
HARDWARE := target=$(TARGET) dim=$(GEMMINI_DIM) addr_len=$(GEMMINI_ADDR_LEN) acc_rows=$(GEMMINI_ACC_ROWS) bank_rows=$(GEMMINI_BANK_ROWS) elem_t=bf16 acc_t=f32
HARDWARE += $(VPU_HARDWARE)
# Target bitstream capabilities. VPU_BF16_STORE requires the VPU BF16 host
# store (vpu_params.h VPU_HAS_BF16_HOST_STORE); set 0 for older bitstreams.
# EVENT_IDS is the EventTracker size (GEMMINI_EVENT_COUNT, 8 or 16).
VPU_BF16_STORE ?= 1
EVENT_IDS ?= 16
HARDWARE += event-ids=$(EVENT_IDS) vpu-bf16-store=$(if $(filter 1,$(VPU_BF16_STORE)),true,false)
# ACC_A_STRIDE requires the LoopMatmul ACC A tile-row stride
# (gemmini_params.h GEMMINI_LOOP_WS_ACC_A_STRIDE): ACC A matmuls and attention
# PV take K steps. Set 0 for older bitstreams.
ACC_A_STRIDE ?= 1
HARDWARE += acc-a-stride=$(if $(filter 1,$(ACC_A_STRIDE)),true,false)
HARDWARE += prefill-chain=$(if $(filter 1,$(PREFILL_CHAIN)),true,false)
HARDWARE += attention-c-programs=$(if $(filter 1,$(ATTENTION_COMMON_OPT)),true,false) attention-c-boundaries=$(if $(filter 1,$(ATTENTION_COMMON_OPT)),true,false) command-operand-pool=$(if $(filter 1,$(ATTENTION_COMMON_OPT)),true,false)
# Select the existing lower-gemmini ACC bank mapping policy.
ACC_MODE_POLICY ?= $(if $(filter llama2-mha,$(MODEL)),resident-add,region)
HARDWARE += acc-mode-policy=$(ACC_MODE_POLICY)
ifeq ($(filter $(FA_PIPELINED),0 1),)
$(error FA_PIPELINED must be 0 or 1)
endif
ifeq ($(filter $(PIPELINED),0 1),)
$(error PIPELINED must be 0 or 1)
endif
ifeq ($(filter $(FUSE_ATTENTION),0 1),)
$(error FUSE_ATTENTION must be 0 or 1)
endif
ifeq ($(filter $(ALIGN_KV_BLOCKS),0 1),)
$(error ALIGN_KV_BLOCKS must be 0 or 1)
endif
ifeq ($(filter $(PREFILL_CHAIN),0 1),)
$(error PREFILL_CHAIN must be 0 or 1)
endif
ifeq ($(filter $(ATTENTION_COMMON_OPT),0 1),)
$(error ATTENTION_COMMON_OPT must be 0 or 1)
endif
ifeq ($(filter $(ACC_A_STRIDE),0 1),)
$(error ACC_A_STRIDE must be 0 or 1)
endif
ifeq ($(filter $(INTERMEDIATE_ROUNDING),preserve elide),)
$(error INTERMEDIATE_ROUNDING must be preserve or elide)
endif
EXPORT_ARGS := --rows $(ROWS) --sequence $(SEQUENCE) --dim $(DIM) --query-base $(QUERY_BASE)
EXPORT_ARGS += --heads $(HEADS)
EXPORT_ARGS += --runtime $(RUNTIME)
ifeq ($(MODEL),fa)
MODEL_SOURCE := attention.py
EXPORT_ARGS += --target $(TARGET)
else ifneq ($(filter $(MODEL),torch-attention torch-sdpa),)
MODEL_SOURCE := torch_attention.py
EXPORT_ARGS += --target $(TARGET) --style $(if $(filter torch-sdpa,$(MODEL)),sdpa,matmul) $(if $(filter 1,$(CAUSAL)),--causal,--no-causal)
EXPORT_ARGS += --kv-heads $(KV_HEADS)
ifneq ($(PROFILE_KV_PREFIX),0)
$(error ordinary PyTorch attention requires PROFILE_KV_PREFIX=0)
endif
else ifeq ($(MODEL),vpu-softmax)
MODEL_SOURCE := single_vpu_softmax.py

ifneq ($(TARGET):$(PROFILE_KV_PREFIX):$(Q_BLOCK_ROWS):$(KV_BLOCK_ROWS),1x16:0:0:0)
$(error vpu-softmax requires TARGET=1x16 and no FA block options)
endif
else ifeq ($(MODEL),vpu-kernels)
MODEL_SOURCE := vpu_nonlinear.py
EXPORT_ARGS := --rows $(ROWS) --dim $(DIM) --kernel $(VPU_KERNEL) --runtime $(RUNTIME)
EXPORT_ARGS += $(if $(filter 1,$(VPU_NATIVE_TORCH)),--native-torch)
EXPORT_ARGS += $(if $(filter 1,$(VPU_CPU_ONLY)),--cpu-only)
EXPORT_ARGS += $(if $(filter 1,$(CYCLE_MEASURE)),--cycle-measure) --repeats $(VPU_REPEATS)
else ifeq ($(MODEL),llama2-mha)
MODEL_SOURCE := mha_trial_test.py
EXPORT_ARGS += --target $(TARGET) --inputs $(BUILD_DIR)/llama2-mha-inputs.pt
else
$(error MODEL must be fa, torch-attention, torch-sdpa, llama2-mha, vpu-softmax or vpu-kernels)
endif
ifeq ($(STAGE_CYCLES),1)
ifeq ($(filter $(MODEL),vpu-softmax),)
$(error STAGE_CYCLES=1 requires MODEL=vpu-softmax)
endif
ifneq ($(CYCLE_MEASURE),1)
$(error STAGE_CYCLES=1 requires CYCLE_MEASURE=1)
endif
EXPORT_ARGS += --stage-cycles
endif
ifeq ($(filter $(MODEL),vpu-kernels),)
EXPORT_ARGS += --trace-capacity $(TRACE_CAPACITY) $(if $(filter 1,$(GEMMINI_COUNTER)),--gemmini-counter) $(if $(filter 1,$(CYCLE_MEASURE)),--cycle-measure,--no-cycle-measure) $(if $(filter 1,$(PROFILER_TRACE)),--profiler-trace,--no-profiler-trace) $(if $(filter 1,$(VPU_COUNTERS)),--vpu-counters,--no-vpu-counters)
endif
PREFIX := $(BUILD_DIR)/$(if $(filter vpu-kernels,$(MODEL)),vpu,attention)
LDFLAGS := -march=rv64gc -mabi=lp64d -mcmodel=medany -static -Wl,--gc-sections
ifeq ($(RUNTIME),baremetal)
LDFLAGS += -specs=htif_nano.specs -Wl,--defsym=__heap_size=$(HEAP_BYTES) -Wl,--defsym=__stack_size_min=$(STACK_BYTES) -Wl,-u,_start
endif

.PHONY: all export lower translate check run frontend-setup clean FORCE

all: $(PREFIX).elf

export: $(PREFIX).linalg.mlir

lower: $(PREFIX).llvm.mlir

translate: $(PREFIX).ll

frontend-setup: $(FRONTEND_READY)

$(FRONTEND_READY): $(TORCH_FRONTEND_DIR)/setup.sh $(TORCH_FRONTEND_DIR)/versions.lock $(wildcard $(TORCH_FRONTEND_DIR)/patches/*.patch)
	$(TORCH_FRONTEND_DIR)/setup.sh

$(BUILD_DIR):
	mkdir -p $@
# Changing a shape, target, profiler flag, or linker reservation must rebuild.

$(BUILD_DIR)/options.txt: FORCE | $(BUILD_DIR)
	@printf '%s\n' '$(MODEL) $(EXPORT_ARGS)' '$(HARDWARE) $(Q_BLOCK_ROWS) $(KV_BLOCK_ROWS) $(PROFILE_KV_PREFIX) $(FA_PIPELINED) $(PIPELINED) $(FUSE_ATTENTION) $(CAUSAL) $(INTERMEDIATE_ROUNDING) $(PREFILL_LOOPS) $(ALIGN_KV_BLOCKS)' '$(LDFLAGS)' > $@.tmp
	@cmp -s $@.tmp $@ && rm $@.tmp || mv $@.tmp $@

COMPACT_OPTION := compact-command-programs=$(if $(filter 1,$(COMPACT_COMMAND_PROGRAMS)),true,false) compact-min-commands=$(COMPACT_MIN_COMMANDS)
$(BUILD_DIR)/command-compaction.txt: FORCE | $(BUILD_DIR)
	@printf '%s\n' '$(COMPACT_OPTION)' > $@.tmp
	@cmp -s $@.tmp $@ && rm $@.tmp || mv $@.tmp $@

$(PREFIX).linalg.mlir: $(SELF_DIR)/$(MODEL_SOURCE) $(SELF_DIR)/attention.py $(FRONTEND_READY) $(BUILD_DIR)/options.txt $(SELF_DIR)/Makefile
	$(FRONTEND_PYTHON) $(SELF_DIR)/$(MODEL_SOURCE) $(EXPORT_ARGS) --output $@

ifeq ($(MODEL),llama2-mha)
$(BUILD_DIR)/llama2-mha-inputs.pt: $(SELF_DIR)/prepare_inputs.py $(SELF_DIR)/attention.py $(FRONTEND_READY) | $(BUILD_DIR)
	$(FRONTEND_PYTHON) $(SELF_DIR)/prepare_inputs.py --output $@
$(PREFIX).linalg.mlir: $(BUILD_DIR)/llama2-mha-inputs.pt
endif

ifneq ($(filter $(MODEL),torch-attention torch-sdpa),)
$(PREFIX).stages.mlir: $(PREFIX).linalg.mlir $(NPU_OPT)
	$(NPU_OPT) $< --canonicalize --cse --lower-tvela-attention='fusion=$(if $(filter 1,$(FUSE_ATTENTION)),true,false) q-block-rows=$(Q_BLOCK_ROWS) kv-block-rows=$(KV_BLOCK_ROWS) prefill-loops=$(if $(filter 1,$(PREFILL_LOOPS)),true,false) align-kv-blocks=$(if $(filter 1,$(ALIGN_KV_BLOCKS)),true,false)' --canonicalize -o $@

$(PREFIX).tensor-scheduled.mlir: $(PREFIX).stages.mlir $(NPU_OPT)
	$(NPU_OPT) $< --pipeline-tvela-attention='enabled=$(if $(filter 1,$(PIPELINED)),true,false) bf16-intermediate-rounding=$(INTERMEDIATE_ROUNDING)' -o $@

$(PREFIX).gemmini.mlir: $(PREFIX).tensor-scheduled.mlir $(NPU_OPT)
else
$(PREFIX).gemmini.mlir: $(PREFIX).linalg.mlir $(NPU_OPT)
endif
	$(NPU_OPT) $< \
		--one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map allow-return-allocs-from-loops' \
		--drop-equivalent-buffer-results \
		--buffer-results-to-out-params \
		--buffer-deallocation-pipeline \
		--convert-linalg-to-gemmini='target=$(TARGET) acc_t=f32 expand-copies=$(if $(filter torch-attention torch-sdpa,$(MODEL)),true,false) fa-q-rows=$(Q_BLOCK_ROWS) fa-kv-rows=$(KV_BLOCK_ROWS) fa-profile-kv-prefix=$(PROFILE_KV_PREFIX) fa-pipelined=$(if $(filter 1,$(PIPELINED)),true,false)' \
		$(if $(filter vpu-kernels:1,$(MODEL):$(CYCLE_MEASURE)),--expand-strided-metadata) \
		--canonicalize \
		$(if $(filter vpu-kernels:1,$(MODEL):$(CYCLE_MEASURE)),--mlir-print-op-generic) \
		-o $@
	$(if $(filter vpu-kernels:1,$(MODEL):$(CYCLE_MEASURE)),$(FRONTEND_PYTHON) $(SELF_DIR)/vpu_nonlinear.py --prepare-cycle-measurement $@ --output $@)

# lower-gemmini expands views and forms CPU loops itself, after placement and
# host-format finalization have seen the original reshapes and conversions.
$(PREFIX).accelerator.mlir: $(PREFIX).gemmini.mlir $(NPU_OPT) $(BUILD_DIR)/command-compaction.txt
	$(NPU_OPT) $< \
		--lower-gemmini='$(COMPACT_OPTION) $(HARDWARE)' \
		-o $@

$(PREFIX).llvm.mlir: $(PREFIX).accelerator.mlir $(NPU_OPT)
	$(NPU_OPT) $< \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--finalize-memref-to-llvm \
		--convert-math-to-llvm \
		$(if $(filter 1,$(VPU_CPU_ONLY)),--convert-math-to-libm) \
		--convert-arith-to-llvm \
		--convert-index-to-llvm \
		--convert-cf-to-llvm \
		--convert-func-to-llvm \
		--reconcile-unrealized-casts \
		-o $@

$(PREFIX).ll: $(PREFIX).llvm.mlir $(NPU_TRANSLATE)
	$(NPU_TRANSLATE) $< \
		--npu-to-llvmir \
		-o $@

$(PREFIX).o: $(PREFIX).ll $(NPU_LLC)
	$(NPU_LLC) $< \
		-filetype=obj \
		-mtriple=riscv64 \
		-code-model=medium \
		-mattr=+npuext,+m,+a,+f,+d,+c,+zicsr,+zifencei \
		-float-abi=hard \
		-o $@

$(PREFIX).elf: $(PREFIX).o
	$(CC) $(LDFLAGS) -o $@ $< -lm -lgcc

check: all
	$(FRONTEND_PYTHON) $(TORCH_FRONTEND_DIR)/test/test_attention_linalg.py
	$(RISCV_BIN)/$(RISCV_PREFIX)readelf -h $(PREFIX).elf | grep -E 'Machine:.*RISC-V'

$(PREFIX).loadmem.hex: $(PREFIX).elf
	PATH='$(RISCV_BIN)':"$$PATH" $(CHIPYARD_ROOT)/scripts/smartelf2hex.sh $< > $@

run: $(PREFIX).loadmem.hex
	@test -n '$(SIMULATOR)' || { echo 'Set SIMULATOR to a matching hardware executable'; exit 1; }
	cd $(BUILD_DIR) && $(abspath $(SIMULATOR)) +permissive +dramsim +dramsim_ini_dir=$(CHIPYARD_ROOT)/generators/testchipip/src/main/resources/dramsim2_ini +loadmem=$(PREFIX).loadmem.hex +loadmem_addr=80000000 +max-cycles=$(MAX_CYCLES) +cycle-count +verilator+seed+1 +permissive-off $(PREFIX).elf > run.log 2>&1
	$(if $(filter 0,$(PROFILE_KV_PREFIX)),grep -E 'TVELA_CHECK mismatches=0',grep -E 'TVELA_CAPTURE .*kv_blocks=$(PROFILE_KV_PREFIX) complete=1 numerical_check=skipped') $(BUILD_DIR)/run.log

clean:
	rm -f $(PREFIX).{linalg.mlir,stages.mlir,tensor-scheduled.mlir,gemmini.mlir,accelerator.mlir,llvm.mlir,ll,o,elf,loadmem.hex} $(BUILD_DIR)/options.txt $(BUILD_DIR)/command-compaction.txt
