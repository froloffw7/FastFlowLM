<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved. -->

# Head-parallel prefill core — plane4 (`L <= 8`)

`attention_prefill_headpar_plane4.xclbin` is the 4-bit plane4 variant of
`gated_attention_prefill_headpar`. The floorplan, q/o path and 128-key online
softmax loop are unchanged; K/V arrive as 16-key plane4 chunks (4096 B of
codes + 128 B of RMS per plane4 column chunk) and are decoded on the CT by the
hardware `aie::lut<4, bf16>` pair (`expand_codes` / `expand_codes_v`).

* `lut_ab` lives at 11456 (bank 0), `lut_cd` at 57664 (bank 3), both 64-B
  aligned; RTP addresses match the bf16 headpar core (`L_begin=57600`,
  `L_chunks=11392`, `window_size=43136`, `L_valid=57632`).
* The compute memtile receives each 4224-B plane4 chunk as 4096 B codes
  (transposed by the S2MM BD into `[head][db16][key16][8 B]`) followed by
  128 B of RMS into a ping/pong chunk buffer, and broadcasts 8 K chunks then
  8 V chunks per 128-key block to the four CTs.
* Q must be rotated into the codebook domain (`to_domain`, seed `0x1234`) on
  the host; `from_domain_rows(y, 8, 256, 0x1234u)` is applied before the final
  `scale_div_aie`.

## Build / test

```sh
export MLIR_AIE_DIR=$HOME/flm-toolchain/mlir-aie \
       PEANO_INSTALL_DIR=$HOME/flm-toolchain/peano/llvm-aie
source flm-dev-kit/FLM_Xclbin/setup.sh
make -j8 kernel
make -j8 bitstream
make -j8 host            # add XRT_DIR=... if XRT is not in /opt/xilinx/xrt
./headpar_plane4_test    # L = 16,17,128,256 x L_valid = 1,4,8
```
