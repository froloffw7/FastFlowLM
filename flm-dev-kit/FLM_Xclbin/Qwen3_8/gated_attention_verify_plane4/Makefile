# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The 4-bit-plane variant of Qwen3_8/gated_attention_verify: same iron/,
# kernels/ and host/, one define apart. A unit of its own is what keeps its
# rtp_addresses.txt and its artifact name out of the V4 build's way -- both
# units keep MODEL_TYPE=QWEN3_8_27B and write build/QWEN3_8_27B/xclbins/, so
# two builds in one tree would overwrite each other and the V4 words with them.
#
# The fragments resolve their inputs from $(HOME_DIR) and their outputs from
# the current directory, so this directory gets its own build/ tree and CI's
# `find build -path '*/xclbins/*'` picks it up unchanged.

UNIT_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
HOME_DIR := $(realpath $(UNIT_DIR)/../gated_attention_verify)
include $(HOME_DIR)/makefiles/common.mk

MODEL_TYPE ?= QWEN3_8_27B
L_TOKENS ?= 8
export L_TOKENS

# -DPLANE4_KV selects the packed-plane kernels (kernels/attn_qk.cc's and
# attn_kv.cc's PLANE4_KV branch) and, through bitstream.mk, the 43008/20768
# RTP gate. -DTQ4_KV is the slot build's define; it is inert under PLANE4_KV
# (the PLANE4_KV branches are self-contained, and rope.cc rotates q for both
# builds), but is kept here so the kernel command line matches the shipped
# plane4 xclbin, which was built with both defines.
KERNEL_ARGS := -DMODEL_TYPE=$(MODEL_TYPE) -DL_TOKENS=$(L_TOKENS) -DAB_SKIP_ACTIVATION=0 -DPLANE4_KV -DTQ4_KV
IRON_ARGS := $(MODEL_TYPE)

# Kernel makefile
include $(HOME_DIR)/makefiles/kernel.mk

# Bitstream makefile
include $(HOME_DIR)/makefiles/bitstream.mk

# Host makefile
include $(HOME_DIR)/makefiles/host.mk

.PHONY: all kernel link bitstream host clean clean_all

all: bitstream host

kernel: $(KERNEL_OBJS)

link: $(MLIR_TARGET)

bitstream: $(XCLBIN_TARGETS)

host: $(HOST_C_TARGET)

clean:
	-@rm -rf build/host
	-@rm -rf $(HOST_C_TARGET)

clean_all:
	-@rm -rf build
	-@rm -rf log
	-@rm -rf *.exe
	-@rm -rf trace*
	-@rm -rf routes
