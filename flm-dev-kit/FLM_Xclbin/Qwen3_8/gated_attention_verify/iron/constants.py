# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import os
import sys
from enum import IntEnum, auto
from pathlib import Path

# Shared IRON TQ mode (FLM_Xclbin/common/iron). From this file: parents[0] is
# iron/, [1] gated_attention_verify/, [2] Qwen3_8/, [3] FLM_Xclbin/.
_COMMON_IRON = Path(__file__).resolve().parents[3] / "common" / "iron"
if str(_COMMON_IRON) not in sys.path:
    sys.path.insert(0, str(_COMMON_IRON))
from tq4 import TQMode, tq_mode_from_env  # noqa: E402

# Query rows per forward pass, set by the top-level Makefile. The AIE kernels
# and the host read the same number as a -DL_TOKENS define, so all three
# languages move together.
L_TOKENS = int(os.environ.get("L_TOKENS", "8"))

# Query rows scored per streamed KV chunk (top-level Makefile, -DATTN_G for the
# kernels and the host). 1 replays the context once per token.
ATTN_G = int(os.environ.get("ATTN_G", "1"))
assert ATTN_G in (1, 2, 4, 8) and L_TOKENS % ATTN_G == 0, f"ATTN_G = {ATTN_G}"

# Tokens packed into the 8 rows of one score mmul (-DATTN_PACK). 1 is one token
# per row group, its q heads padded to 8. 2 needs 4 real q heads per kv head
# (Qwen3.5-4B): two tokens fill the 8 rows, so a kv core holds one fp32 y per
# two tokens and ATTN_G doubles in the same memory.
ATTN_PACK = int(os.environ.get("ATTN_PACK", "1"))
assert ATTN_PACK in (1, 2) and ATTN_G % ATTN_PACK == 0, f"ATTN_PACK = {ATTN_PACK}"
# y accumulators (and score rows of 192) per kv core
ATTN_NY = ATTN_G // ATTN_PACK
assert ATTN_NY <= 4, f"ATTN_G / ATTN_PACK = {ATTN_NY}"

# One build mode for the whole graph: base bf16, the legacy V4 slot
# (-DTQ4_KV) or the 4-bit plane (-DPLANE4_KV), plane4 taking precedence. The
# shared helper raises "PLANE4_KV/TQ4_KV require ATTN_G == 1" for a
# multi-group TQ build, exactly as this module did before.
TQ_MODE = tq_mode_from_env(ATTN_G)
PLANE4 = TQ_MODE is TQMode.PLANE4
TQ4 = TQ_MODE is TQMode.V4

class proj_pkt_id(IntEnum):
  
    to_rms = 2    # o,      -> the residual's memtile
    to_rope = 4   # qkv,    -> the RoPE tile (today: straight to DDR)
    to_aux = 8    # z,      -> the gate's memtile
    to_glu = 16   # up|gate -> the GLU tile

class proj_x_pkt_id(IntEnum):
   
    # Numerically the same as aux_to_proj_x_in_pkt_id.to_out_proj, which the
    # gate tile stamps *inbound* to the replay tile -- different ports, so the
    # collision is only in the value.
    from_replay = 2

class rms_pkt_id(IntEnum):
   
    to_proj = 0
    to_st = 1
    to_out = 4

class it1_pkt_id(IntEnum):
    to_rms  = 0
    to_rope = 1

class aux_to_rms_pkt_id(IntEnum):
   
    to_residual = 3

class aux_to_proj_x_in_pkt_id(IntEnum):
    """Ids stamped inbound to proj_x_replay_mt by whoever produces an x.

    Landing channels there must be packet-switched: the rms tile already reaches
    the tile that way, and a switchbox will not drive one DMA channel from both a
    circuit and a packet flow. Only has to differ from the ids sharing its route.
    """
    to_out_proj = 2
    to_down_proj = 19

class ModelArch(IntEnum):
    QWEN3_8_27B = auto()
    QWEN3_5_4B = auto()
    QWEN3_5_9B = auto()

class QuantType(IntEnum):
    Q4_1 = auto()
    Q8_0 = auto()
    Q4_K = auto()
    
ModelArchNames: dict[ModelArch, str] = {
    ModelArch.QWEN3_8_27B: "QWEN3_8_27B",
    ModelArch.QWEN3_5_4B: "QWEN3_5_4B",
    ModelArch.QWEN3_5_9B: "QWEN3_5_9B"
}