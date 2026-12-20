import json
from types import SimpleNamespace

import jax
from jaxtyping import PRNGKeyArray

from tinyjxllm.common.checkpoint import load_model_only
from tinyjxllm.models.base_dense_model import TransformerLM
from tinyjxllm.models.linear_dense_model import LinearTransformerLM


def model_from_config(config, key: None | PRNGKeyArray = None, rope_max_seq_len: int | None = None):
    if config.model_type == "base_dense":
        model = TransformerLM(
            vocab_size=config.vocab_size,
            context_length=config.context_length,
            num_layers=config.num_layers,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads if config.use_gqa else config.num_heads,
            d_ff=None if config.d_ff < 0 else config.d_ff,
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
            rope_theta=config.rope_theta,
            rope_max_seq_len=rope_max_seq_len,
            use_bias=config.use_bias,
            act_fun=config.act_fun,
            eps=config.eps,
            tie_embeddings=config.tie_embeddings,
            key=jax.random.key(42) if key is None else key,
        )
    return model


def load_base_dense(model_path, config, rope_max_seq_len):
    model = model_from_config(config, rope_max_seq_len=rope_max_seq_len)
    model = load_model_only(path=model_path, model=model)
    config.d_key = config.d_model // config.num_heads
    return model, config


def load_model(model_path, rope_max_seq_len):
    config = _load_config(model_path)
    return REGISTRY_MODEL_LOAD[config.model_type](
        model_path=model_path, config=config, rope_max_seq_len=rope_max_seq_len
    )


def load_linear_dense(model_path, config, rope_max_seq_len):
    model = model_from_config(config, rope_max_seq_len=rope_max_seq_len)
    model = load_model_only(path=model_path, model=model)
    config.d_key = config.d_model // config.num_heads
    return model, config


def _load_config(model_path):
    with open(f"{model_path}/config.json", "r") as file:
        config = json.load(file)
    return SimpleNamespace(**config)


REGISTRY_MODEL_LOAD = {"base_dense": load_base_dense, "linear_dense": load_linear_dense}
