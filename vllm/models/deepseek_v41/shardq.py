# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 prefill runs in the sparse indexer's compact row order."""

from dataclasses import dataclass

import numpy as np
import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata
from vllm.v1.attention.ops.shardq import ShardQMetadata


@dataclass
class DSV41ShardQ:
    split: ShardQMetadata
    swa: DeepseekSparseSWAMetadata
    run_req: torch.Tensor


def can_shard_topk(
    layer_id: int, index_source: int | None, candidate_source: int, stage_start: int
) -> bool:
    """Whether the layer's top-k producer can publish compact rows."""
    # Earlier pipeline stages send pp_topk in full batch order.
    return (index_source is None or index_source >= stage_start) and not (
        0 <= candidate_source <= layer_id
    )


def shardq_prefill_runs(
    cm: CommonAttentionMetadata, split: ShardQMetadata
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU request ids, query boundaries and context lengths of contiguous runs."""
    local = split.local_token_ids_cpu + split.num_decode_tokens
    qsl = cm.query_start_loc_cpu.numpy()
    req = np.searchsorted(qsl[1:], local, side="right")
    starts = np.flatnonzero(np.r_[True, (np.diff(local) != 1) | (np.diff(req) != 0)])
    run_qsl = np.r_[starts, local.size].astype(np.int32)
    run_req = req[starts]
    last = local[run_qsl[1:] - 1]
    seq_lens = cm.seq_lens_cpu_upper_bound
    assert seq_lens is not None
    run_seq = (seq_lens.numpy()[run_req] - qsl[run_req + 1] + last + 1).astype(np.int32)
    return (
        torch.from_numpy(run_req),
        torch.from_numpy(run_qsl),
        torch.from_numpy(run_seq),
    )


def copy_shardq_out(
    output: torch.Tensor,
    restored: torch.Tensor,
    num_decode_tokens: int,
    local_heads: int,
) -> None:
    """Leave decode rows, graph padding and padded heads untouched."""
    active_end = restored.shape[0]
    assert active_end <= output.shape[0]
    output[num_decode_tokens:active_end, :local_heads].copy_(
        restored[num_decode_tokens:]
    )
