# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# MLIR stuff

MLIR_O_DIR := build/$(MODEL_TYPE)/mlir
BITSTREAM_O_DIR := build/$(MODEL_TYPE)/bitstream


IRON_BOTH_SRC := $(wildcard ${HOME_DIR}/iron/*_aie.py)
IRON_OTHER_SRC := $(wildcard ${HOME_DIR}/iron/*.py)
IRON_OTHER_SRC += $(wildcard ${HOME_DIR}/iron/models/*.py)
# Shared IRON TQ mode module imported by iron/constants.py.
IRON_OTHER_SRC += $(wildcard $(realpath ${HOME_DIR}/../../common/iron)/*.py)
IRON_BOTH_MLIR_TARGET := $(patsubst ${HOME_DIR}/iron/%_aie.py, ${MLIR_O_DIR}/%.mlir, ${IRON_BOTH_SRC})
IRON_BOTH_XCLBIN_TARGET := $(patsubst ${HOME_DIR}/iron/%_aie.py, ${BITSTREAM_O_DIR}/from_iron/%.xclbin, ${IRON_BOTH_SRC})

.PRECIOUS: ${IRON_BOTH_MLIR_TARGET} 

AIECC_FLAGS := --aie-generate-cdo --no-compile-host
ENABLE_CHESSCC ?= 0
ifeq ($(ENABLE_CHESSCC),1)
AIECC_FLAGS += --xchesscc --xbridge
else
AIECC_FLAGS += --no-xchesscc --no-xbridge
endif
# iron generate mlir
${MLIR_O_DIR}/%.mlir: ${HOME_DIR}/iron/%_aie.py ${IRON_OTHER_SRC}
	mkdir -p ${@D}
	@TQ4=$$(echo "$(KERNEL_ARGS)" | grep -q -- -DTQ4_KV && echo 1 || echo 0); \
	 PLANE4=$$(echo "$(KERNEL_ARGS)" | grep -q -- -DPLANE4_KV && echo 1 || echo 0); \
	 ENABLE_CHESSCC=$(ENABLE_CHESSCC) TQ4_KV=$$TQ4 PLANE4_KV=$$PLANE4 python3 $< ${IRON_ARGS} > $@

# Build xclbin
${BITSTREAM_O_DIR}/from_iron/%.xclbin: ${MLIR_O_DIR}/%.mlir ${KERNEL_OBJS}
	mkdir -p ${@D}
	cp ${KERNEL_OBJS} ${@D}
	cd ${@D} && aiecc.py ${AIECC_FLAGS} --aie-generate-xclbin \
		--xclbin-name=${@F} $(<:${MLIR_O_DIR}/%=../../mlir/%)
ifneq ($(ENABLE_CHESSCC),1)
	@# FLM_DLL writes the attention context length to fixed RTP addresses. A
	@# Peano-only layout change that moves either buffer leaves those cores
	@# reading a stale length, so fail the build instead. There are three
	@# designs and three word pairs: the base verify build (57344/36864), the
	@# TQ4 slot build (57408/36864) and the 4-bit-plane build (43008/20768).
	@# The engine hard-codes the plane4 pair in attn_rtp_addresses::plane4()
	@# and rtp_addresses.lock.txt records it, so a moved word is caught here,
	@# at build time, rather than at run time as a hang.
	@want_qk=$$(echo "$(KERNEL_ARGS)" | grep -q -- -DPLANE4_KV && echo 43008 || (echo "$(KERNEL_ARGS)" | grep -q -- -DTQ4_KV && echo 57408 || echo 57344)); \
	 want_kv=$$(echo "$(KERNEL_ARGS)" | grep -q -- -DPLANE4_KV && echo 20768 || echo 36864); \
	 grep -hoE 'address = [0-9]+ : i32, mem_bank = [0-9]+ : i32, sym_name = "RTP_L_attn_(qk|kv)_core_[0-9_]+"' ${@D}/*/input_with_addresses.mlir \
	   | sed -E 's/address = ([0-9]+) .*sym_name = "(RTP_L_attn_(qk|kv))_core_([0-9_]+)"/\1 \2 \4/' \
	   | awk -v want_qk=$$want_qk -v want_kv=$$want_kv '{ want = ($$2 == "RTP_L_attn_qk") ? want_qk : want_kv; n++ } \
	          $$1 != want { printf "error: %s_core_%s is at %s, FLM_DLL expects %s\n", $$2, $$3, $$1, want; bad = 1 } \
	          END { if (n == 0) { print "error: no attention RTP buffers found"; bad = 1 } exit bad }'
endif
	mkdir -p build/$(MODEL_TYPE)/xclbins
	cp ${@} build/$(MODEL_TYPE)/xclbins/
	cat ${@D}/*/input_with_addresses.mlir | grep "%RTP" | grep "aie.buffer" | awk '{print $$1, $$6}' | sed 's/%//g' | tee build/$(MODEL_TYPE)/xclbins/rtp_addresses.txt

XCLBIN_TARGETS += ${IRON_BOTH_XCLBIN_TARGET} 
