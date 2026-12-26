import json
from types import SimpleNamespace

import jax
from jaxtyping import PRNGKeyArray

from tinyjxllm.common.checkpoint import load_model_only
from tinyjxllm.common.utils import _get_local_window_size
from tinyjxllm.layers.delta_attn import DeltaLinearAttention
from tinyjxllm.layers.gated_delta_attn import GatedDeltaLinearAttention
from tinyjxllm.models.base_dense_model import TransformerLM
from tinyjxllm.models.delta_dense_model import DeltaLinearTransformerLM
from tinyjxllm.models.gated_delta_dense_model import (
    GatedDeltaLinearTransformerLM,
)
from tinyjxllm.models.hybrid_dense_model import HybdirdTransformerLM
from tinyjxllm.models.linear_dense_model import LinearTransformerLM


def model_from_config(config, key: None | PRNGKeyArray = None, rope_max_seq_len: int | None = None):
    if config.model_type == "base_dense":
        assert 0 < config.local_window_fraction <= 1
        window_size = _get_local_window_size(config.context_length, config.local_window_fraction)
        model = TransformerLM(
            vocab_size=config.vocab_size,
            context_length=config.context_length,
            num_layers=config.num_layers,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads if config.use_gqa else config.num_heads,
            local_window_size=None if window_size is None else window_size - 1,
            d_ff=None if config.d_ff < 0 else config.d_ff,
            use_rope=config.use_rope,
            rope_theta=config.rope_theta,
            rope_max_seq_len=rope_max_seq_len,
            use_bias=config.use_bias,
            act_fun=config.act_fun,
            eps=config.eps,
            tie_embeddings=config.tie_embeddings,
            key=jax.random.key(42) if key is None else key,
        )
    elif config.model_type == "linear_dense":
        use_denominator = False if config.mode == "chunkwise" else config.use_denominator
        model = LinearTransformerLM(
            vocab_size=config.vocab_size,
            context_length=config.context_length,
            num_layers=config.num_layers,
            d_model=config.d_model,
            num_heads=config.num_heads,
            d_ff=None if config.d_ff < 0 else config.d_ff,
            feature_map=config.feature_map,
            qk_normalize=config.qk_normalize,
            mode=config.mode,
            num_chunks=config.num_chunks,
            use_denominator=use_denominator,
            use_rope=config.use_rope,
            rope_theta=config.rope_theta,
            rope_max_seq_len=rope_max_seq_len,
            use_bias=config.use_bias,
            act_fun=config.act_fun,
            eps=config.eps,
            tie_embeddings=config.tie_embeddings,
            key=jax.random.key(42) if key is None else key,
        )

    elif config.model_type == "delta_dense":
        model = DeltaLinearTransformerLM(
            vocab_size=config.vocab_size,
            context_length=config.context_length,
            num_layers=config.num_layers,
            d_model=config.d_model,
            num_heads=config.num_heads,
            d_ff=None if config.d_ff < 0 else config.d_ff,
            feature_map=config.feature_map,
            qk_normalize=config.qk_normalize,
            sum_normalize=config.sum_normalize,
            mode=config.mode,
            num_chunks=config.num_chunks,
            use_rope=config.use_rope,
            rope_theta=config.rope_theta,
            rope_max_seq_len=rope_max_seq_len,
            use_bias=config.use_bias,
            act_fun=config.act_fun,
            eps=config.eps,
            tie_embeddings=config.tie_embeddings,
            key=jax.random.key(42) if key is None else key,
        )
    elif config.model_type == "gated_delta_dense":
        model = GatedDeltaLinearTransformerLM(
            vocab_size=config.vocab_size,
            context_length=config.context_length,
            num_layers=config.num_layers,
            d_model=config.d_model,
            num_heads=config.num_heads,
            d_ff=None if config.d_ff < 0 else config.d_ff,
            feature_map=config.feature_map,
            kernel_size=config.kernel_size,
            qk_normalize=config.qk_normalize,
            sum_normalize=config.sum_normalize,
            mode=config.mode,
            num_chunks=config.num_chunks,
            use_rope=config.use_rope,
            rope_theta=config.rope_theta,
            rope_max_seq_len=rope_max_seq_len,
            use_bias=config.use_bias,
            act_fun=config.act_fun,
            eps=config.eps,
            tie_embeddings=config.tie_embeddings,
            key=jax.random.key(42) if key is None else key,
        )
    if config.model_type == "hybrid":
        assert 0 < config.primary_local_window_fraction <= 1
        assert 0 < config.secondary_local_window_fraction <= 1
        primary_window_size = _get_local_window_size(
            config.context_length, config.primary_local_window_fraction
        )
        secondary_window_size = _get_local_window_size(
            config.context_length, config.secondary_local_window_fraction
        )
        use_denominator = False if config.mode == "chunkwise" else config.use_denominator
        model = HybdirdTransformerLM(
            vocab_size=config.vocab_size,
            context_length=config.context_length,
            num_layers=config.num_layers,
            d_model=config.d_model,
            num_heads=config.num_heads,
            primary_num_kv_heads=(
                config.primary_num_kv_heads if config.primary_use_gqa else config.num_heads
            ),
            secondary_num_kv_heads=(
                config.secondary_num_kv_heads if config.secondary_use_gqa else config.num_heads
            ),
            primary_local_window_size=(
                None if primary_window_size is None else primary_window_size - 1
            ),
            secondary_local_window_size=(
                None if secondary_window_size is None else secondary_window_size - 1
            ),
            d_ff=None if config.d_ff < 0 else config.d_ff,
            primary_attn=config.primary_attn,
            secondary_attn=config.secondary_attn,
            secondary_attn_every=config.secondary_attn_every,
            feature_map=config.feature_map,
            kernel_size=config.kernel_size,
            qk_normalize=config.qk_normalize,
            sum_normalize=config.sum_normalize,
            use_denominator=use_denominator,
            mode=config.mode,
            num_chunks=config.num_chunks,
            use_rope=config.use_rope,
            rope_theta=config.rope_theta,
            rope_max_seq_len=rope_max_seq_len,
            use_bias=config.use_bias,
            act_fun=config.act_fun,
            eps=config.eps,
            tie_embeddings=config.tie_embeddings,
            key=jax.random.key(42) if key is None else key,
        )

    return model


def load_base(model_path, config, rope_max_seq_len):
    model = model_from_config(config, rope_max_seq_len=rope_max_seq_len)
    model = load_model_only(path=model_path, model=model)
    config.d_key = config.d_model // config.num_heads
    return model, config


def load_model(model_path, rope_max_seq_len):
    config = _load_config(model_path)
    return REGISTRY_MODEL_LOAD[config.model_type](
        model_path=model_path, config=config, rope_max_seq_len=rope_max_seq_len
    )


def _load_config(model_path):
    with open(f"{model_path}/config.json", "r") as file:
        config = json.load(file)
    return SimpleNamespace(**config)


def has_delta_attention(model):
    delta_types = (DeltaLinearAttention, GatedDeltaLinearAttention)
    return any(
        isinstance(x, delta_types)
        for x in jax.tree.leaves(
            model,
            is_leaf=lambda x: isinstance(x, delta_types),
        )
    )


REGISTRY_MODEL_LOAD = {
    "base_dense": load_base,
    "linear_dense": load_base,
    "delta_dense": load_base,
    "gated_delta_dense": load_base,
    "hybrid": load_base,
}
