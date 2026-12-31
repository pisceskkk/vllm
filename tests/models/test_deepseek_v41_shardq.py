# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 ShardQ prefill layouts."""

import numpy as np
import pytest
import torch

from tests.config_utils import create_test_vllm_config
from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.config import set_current_vllm_config
from vllm.models.deepseek_v41.attention import DeepseekV4IndexerCache
from vllm.models.deepseek_v41.shardq import copy_shardq_out, shardq_prefill_runs
from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLAMetadata
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillMetadata,
    upload_shardq_indices,
)
from vllm.v1.attention.ops.pcp import segment_token_ids, zigzag_partition
from vllm.v1.attention.ops.shardq import ShardQMetadata


def _split(query_lens: list[int], rank: int = 0, decodes: int = 0):
    lengths = np.array(query_lens)
    starts = np.cumsum(lengths) - lengths
    ids = [segment_token_ids(s, starts) for s in zigzag_partition(lengths, 4)]
    sizes = list(map(len, ids))
    return ShardQMetadata(
        q_proj_pcp=False,
        num_decode_tokens=decodes,
        num_tokens_per_rank=sizes,
        token_ids=torch.from_numpy(np.concatenate(ids)),
        rank_offsets=torch.from_numpy(np.r_[0, np.cumsum(sizes)]),
        local_token_ids=torch.from_numpy(ids[rank]),
        local_token_ids_cpu=ids[rank],
    )


@pytest.mark.parametrize("rank", range(4))
def test_prefill_runs_follow_indexer_rows(rank):
    # A decode, an extend with single-token runs and an uneven cold prefill.
    cm = create_common_attn_metadata(
        BatchSpec(seq_lens=[7, 72, 1025], query_lens=[1, 8, 1025]),
        block_size=16,
        device=torch.device("cpu"),
        arange_block_indices=True,
    )
    split = _split([8, 1025], rank, decodes=1)
    rows, qsl, seq = shardq_prefill_runs(cm, split)
    indices, _ = upload_shardq_indices(
        split, cm.query_start_loc_cpu, torch.device("cpu")
    )
    positions = torch.cat([torch.tensor([6]), torch.arange(64, 72), torch.arange(1025)])
    actual = torch.cat([torch.arange(end - n, end) for end, n in zip(seq, qsl.diff())])
    torch.testing.assert_close(actual, positions[indices[1:]])
    assert rows.tolist() == ([1, 2] if rank == 3 else [1, 1, 2, 2])
    metadata = DeepseekV4FlashMLAMetadata(
        num_reqs=cm.num_reqs,
        max_query_len=cm.max_query_len,
        max_seq_len=cm.max_seq_len,
        num_actual_tokens=cm.num_actual_tokens,
        query_start_loc=cm.query_start_loc,
        slot_mapping=cm.slot_mapping,
        block_table=cm.block_table_tensor,
        req_id_per_token=torch.repeat_interleave(
            torch.arange(3), torch.tensor([1, 8, 1025])
        ),
        block_size=16,
        topk_tokens=512,
    )
    torch.testing.assert_close(
        metadata.prefill_block_table(0, rows), cm.block_table_tensor[rows]
    )
    torch.testing.assert_close(
        metadata.prefill_block_table(1, None), cm.block_table_tensor[1:]
    )


def test_short_context_fill_follows_shardq_rows():
    positions = torch.arange(10, 20)
    metadata = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([11, 12, 20]),
        max_seq_len=20,
        slot_mapping=torch.arange(10),
        num_decodes=2,
        num_decode_tokens=2,
        num_prefills=1,
        num_prefill_tokens=8,
        prefill=DeepseekV32IndexerPrefillMetadata(
            chunks=[], shardq_gather_indices=torch.tensor([0, 1, 5, 6])
        ),
    )
    config = create_test_vllm_config()
    with set_current_vllm_config(config):
        cache = DeepseekV4IndexerCache(128, torch.uint8, "indexer", config.cache_config)
    rows, num_tokens = cache.short_context_topk_rows(positions, metadata)
    assert num_tokens == 4
    torch.testing.assert_close(rows, torch.tensor([10, 11, 15, 16]))


def test_copy_shardq_out_leaves_padding_untouched():
    restored = torch.arange(8 * 4 * 8).view(8, 4, 8)
    output = torch.full((16, 8, 8), -1)
    copy_shardq_out(output, restored, num_decode_tokens=2, local_heads=4)
    torch.testing.assert_close(output[2:8, :4], restored[2:])
    assert (output[:2] == -1).all()
    assert (output[8:] == -1).all()
    assert (output[:, 4:] == -1).all()
