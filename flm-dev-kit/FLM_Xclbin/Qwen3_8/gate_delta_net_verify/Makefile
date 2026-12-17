#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Modified by Alfred

include makefiles/common.mk
MODEL_TYPE ?= QWEN3_8_27B
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

# Query rows per forward pass. L=8 verifies a 7-token MTP draft plus the bonus
# token in one target pass. It is a compile-time constant everywhere -- buffer
# shapes, DMA sizes and lock counts are all baked at build time -- so this one
# knob feeds all three languages: IRON (env), the AIE kernels (-D), the host
# (-D). They cannot be set independently.
L_TOKENS ?= 8
export L_TOKENS

# Restore the old vector x scalar q4 kernel.  The default mmul path needs no
# b_col_reduce cache, so this knob also decides whether proj_main takes the two
# extra buffers (IRON reads the same environment variable).
Q4K_MAC_LEGACY ?= 0
export Q4K_MAC_LEGACY

# Upstream q4_k mmul variants: Q4K_V2 uses the bfp16 matrix unit directly,
# Q4K_V3 adds its two-pass schedule (requires Q4K_V2).  Q4K_SKIP_MATH is the
# upstream timing knob (data movement only).
Q4K_V2 ?= 0
export Q4K_V2
Q4K_V3 ?= 0
export Q4K_V3

# Stream-only build: the projection cores consume the weight stream but skip the
# dequant/mmul, so the layer's wall clock is the DMA path alone.
STREAM_ONLY ?= 0
export STREAM_ONLY

KERNEL_ARGS := -DMODEL_TYPE=${MODEL_TYPE} -DL_TOKENS=${L_TOKENS}
ifeq ($(Q4K_MAC_LEGACY),1)
KERNEL_ARGS += -DQ4K_MAC_LEGACY
endif
ifeq ($(Q4K_V2),1)
KERNEL_ARGS += -DQ4K_V2
endif
ifeq ($(Q4K_V3),1)
KERNEL_ARGS += -DQ4K_V3
endif
ifeq ($(STREAM_ONLY),1)
KERNEL_ARGS += -DSTREAM_ONLY=1
endif
IRON_ARGS := ${MODEL_TYPE}

# Kernel makefile
include makefiles/kernel.mk

# Bitstream makefile
include makefiles/bitstream.mk

# Host makefile
include makefiles/host.mk

.PHONY: run all kernel link bitstream host clean clean_all instructions
all: ${XCLBIN_TARGET} ${INSTS_TARGET} ${HOST_C_TARGET}

clean_all:
	-@rm -rf build 
	-@rm -rf log
	-@rm -rf *.exe
	-@rm -rf trace*
	-@rm -rf routes



kernel: ${KERNEL_OBJS}


instructions: ${INSTS_TARGETS}


link: ${MLIR_TARGET} 


bitstream: ${XCLBIN_TARGETS}


host: ${HOST_C_TARGET}


clean:
	-@rm -rf build/host
	-@rm -rf ${HOST_C_TARGET}



test: $(HOST_C_TARGET)
	export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib && ./$(HOST_C_TARGET) -m ${MODEL_TYPE}

route: ${IRON_BOTH_MLIR_TARGET}
	mkdir -p routes
	aie-opt --aie-create-pathfinder-flows --aie-find-flows ${<} | aie-translate --aie-flows-to-json > ./routes/route.json
	python visualize.py -j ./routes/route.json
