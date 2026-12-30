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
from vllm.models.deepseek_v41.nvidia.pipeline import get_pipeline_boundaries
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.row_shard import (
    RowShardedPrefillMetadata,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.indexer_metadata import (  # noqa: E501
    HopperIndexerMetadataBuilder,
)
from vllm.models.deepseek_v41.shardq import (
    can_shard_topk,
    copy_shardq_out,
    shardq_prefill_runs,
)
from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLAMetadata
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerMetadataBuilder,
    DeepseekV32IndexerPrefillMetadata,
    upload_shardq_indices,
)
from vllm.v1.attention.ops.pcp import segment_token_ids, zigzag_partition
from vllm.v1.attention.ops.shardq import ShardQMetadata
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import get_kv_cache_layer_configs, init_attn_backend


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


def test_pipeline_topk_stays_in_batch_order():
    config = DeepseekV41Config(
        text_config={
            "num_hidden_layers": 40,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "candidate_source_layer_id": 20,
        }
    )
    (incoming,) = get_pipeline_boundaries(config, [(0, 17), (17, 40)])
    assert incoming.index_source == 14
    candidate = config.candidate_source_layer_id
    assert can_shard_topk(17, 14, candidate, stage_start=14)
    assert not can_shard_topk(20, 20, candidate, stage_start=17)
    for layer in range(17, 20):
        assert not can_shard_topk(
            layer, incoming.index_source, candidate, stage_start=17
        )


@pytest.fixture
def indexer_config():
    config = create_test_vllm_config()
    config.cache_config.block_size = 128
    config.attention_config.indexer_sparse_logits = False
    with set_current_vllm_config(config):
        yield config


def test_indexer_metadata_isolated_by_row_layout(indexer_config):
    config = indexer_config
    # Two KV sources with identical cache specs, only one can shard top-k.
    full, local = [
        DeepseekV4IndexerCache(
            128, torch.uint8, f"model.layers.{i}.indexer", config.cache_config, 2
        )
        for i in (2, 14)
    ]
    local.use_shardq = True
    layers = get_kv_cache_layer_configs(config)
    kv = KVCacheConfig(1, [], get_kv_cache_groups(config, layers))
    (groups,), _, _ = init_attn_backend(kv, config, torch.device("cpu"))
    layouts = {}
    for group in groups:
        builder = group.get_metadata_builder()
        assert isinstance(builder, DeepseekV32IndexerMetadataBuilder)
        layouts.update(dict.fromkeys(group.layer_names, builder.use_shardq))
    assert layouts == {full.prefix: False, local.prefix: True}


def test_hopper_does_not_shard_local_rows_twice(indexer_config):
    device = torch.device("cpu")
    batch = BatchSpec(seq_lens=[16384], query_lens=[4096])
    cm = create_common_attn_metadata(batch, 128, device)
    config = indexer_config
    cache = DeepseekV4IndexerCache(128, torch.uint8, "indexer", config.cache_config, 2)
    cache.use_shardq = True
    builder = HopperIndexerMetadataBuilder(
        cache.get_kv_cache_config(config).spec,
        [cache.prefix],
        config,
        device,
        block_table_width=cm.block_table_tensor.shape[1],
    )
    # The same large batch can fall back to full rows on an unsharded step.
    full = builder.shard_prefill_rows(DeepseekV32IndexerPrefillMetadata([]), cm, 0, 4)
    assert isinstance(full, RowShardedPrefillMetadata)
    assert full.row_shard_sizes and sum(full.row_shard_sizes) == cm.num_actual_tokens
    indices, _ = upload_shardq_indices(
        _split(batch.query_lens), cm.query_start_loc_cpu, device
    )
    local = DeepseekV32IndexerPrefillMetadata([], shardq_gather_indices=indices)
    assert builder.shard_prefill_rows(local, cm, 0, 4) is local


@pytest.mark.parametrize(
    "use_shardq,gather_topk,expected",
    [(True, False, 256), (True, True, 1024), (False, False, 1024)],
)
def test_short_context_fill_follows_attention_layout(
    indexer_config, use_shardq, gather_topk, expected
):
    positions = torch.arange(1024)
    indices, _ = upload_shardq_indices(
        _split([1024]), torch.tensor([0, 1024]), torch.device("cpu")
    )
    metadata = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([1024]),
        max_seq_len=1024,
        slot_mapping=positions,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=1024,
        prefill=DeepseekV32IndexerPrefillMetadata(
            chunks=[], shardq_gather_indices=indices
        ),
    )
    cache = DeepseekV4IndexerCache(
        128, torch.uint8, "indexer", indexer_config.cache_config, compress_ratio=2
    )
    cache.use_shardq = use_shardq
    cache.gather_shardq_topk = gather_topk
    rows, num_tokens = cache.short_context_topk_rows(positions, metadata)
    assert num_tokens == expected
    torch.testing.assert_close(
        rows, positions if expected == 1024 else positions[indices]
    )
    assert rows[-1] == 1023


def test_copy_shardq_out_leaves_padding_untouched():
    restored = torch.arange(8 * 4 * 8).view(8, 4, 8)
    output = torch.full((16, 8, 8), -1)
    copy_shardq_out(output, restored, num_decode_tokens=2, local_heads=4)
    torch.testing.assert_close(output[2:8, :4], restored[2:])
    assert (output[:2] == -1).all()
    assert (output[8:] == -1).all()
    assert (output[:, 4:] == -1).all()
