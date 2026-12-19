import json
from types import SimpleNamespace

import jax

from tinyjxllm.common.checkpoint import load_model_only
from tinyjxllm.models.base_dense_model import TransformerLM


def load_base_dense(model_path, rope_max_seq_len):
    with open(f"{model_path}/config.json", "r") as file:
        config = json.load(file)
    config = SimpleNamespace(**config)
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
        key=jax.random.key(42),
    )
    model = load_model_only(path=model_path, model=model)
    config.d_key = config.d_model / config.num_heads
    return model, config


REGISTRY_MODEL_LOAD = {"base_dense": load_base_dense}
