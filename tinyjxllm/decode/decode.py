import argparse
import json
import os
import time

import jax
import jax.numpy as jnp

from tinyjxllm.common.load_data import load_list_of_text
from tinyjxllm.common.load_model import has_delta_attention, load_model
from tinyjxllm.decode.cache import kv_cache_init
from tinyjxllm.decode.sampling import RIGESTRY_SAMPLING
from tinyjxllm.tokenizer.tokenizer import Tokenizer


def padding(lists_tokens, lengths, pad=0, num_chunks: int | None = None):
    max_length = max(lengths)
    if num_chunks is not None:  # i use this for Delta version, because we use chunkwise for prefill
        max_length += (-max_length) % num_chunks
    return [list_token + [pad] * (max_length - len(list_token)) for list_token in lists_tokens]


def get_sampling_params(args):
    if args.sampling == "greedy":
        return f"greedy_seed_{args.seed}"
    elif args.sampling == "random":
        return f"random-temp_{args.temp}_seed_{args.seed}"
    elif args.sampling == "top_k":
        return f"top_k-temp_{args.temp}-k_{args.top_k}_seed_{args.seed}"
    elif args.sampling == "top_p":
        return f"top_p-temp_{args.temp}-p_{args.top_p}_seed_{args.seed}"


def decode(
    model,
    model_config,
    tokenizer,
    prompts: list[str],
    max_gen_toks: int,
    sampling: str,
    temp: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.8,
    seed: int = 42,
):
    key = jax.random.key(seed)
    sampling_fun = RIGESTRY_SAMPLING[sampling]
    max_seq_len = model_config.context_length
    completions = jnp.zeros(
        (len(prompts), max_gen_toks),
        dtype=jnp.int32,
    )
    eos_id = (getattr(tokenizer, "special_tokens", None) or {}).get("<|endoftext|>")
    step = 0
    # Tokenize the prompts
    org_tokens = [list(tokenizer.encode(prompt))[-max_seq_len:] for prompt in prompts]
    prompts_lengths = [len(prompt) for prompt in org_tokens]
    num_chunks = model_config.num_chunks if has_delta_attention(model) else None
    tokens = padding(org_tokens, prompts_lengths, num_chunks=num_chunks)

    # KV cache initialization
    kv_caches = kv_cache_init(model_config=model_config, num_prompts=len(prompts))
    # Prefill
    logits, kv_caches = model(
        jnp.asarray(tokens, dtype=jnp.int32),
        kv_cache=kv_caches,
        prefill=True,
        seq_lengths=jnp.array(prompts_lengths, dtype=jnp.int32),
    )
    ## generate the first token
    key_gn, key = jax.random.split(key)
    next_ids = sampling_fun(logits=logits, key=key_gn, top_k=top_k, top_p=top_p, temp=temp)
    completions = completions.at[:, 0].set(next_ids)
    finished = (
        next_ids == eos_id if eos_id is not None else jnp.zeros((len(prompts),), dtype=jnp.bool_)
    )
    step += 1

    def cond_fun(state):
        _, _, finished, _, step, _ = state
        return (step < max_gen_toks) & (~finished.all())

    def decode_step(state):
        next_ids, completions, finished, kv_caches, step, key = state
        logits, kv_caches = model(next_ids[:, None], kv_cache=kv_caches)
        key_gn, key = jax.random.split(key)
        next_ids = sampling_fun(logits=logits, key=key_gn, top_k=top_k, top_p=top_p, temp=temp)
        if eos_id is not None:
            next_ids = jnp.where(finished, eos_id, next_ids)
            finished = finished | (next_ids == eos_id)
        completions = completions.at[:, step].set(next_ids)
        step += 1
        return (next_ids, completions, finished, kv_caches, step, key)

    decode_state = (next_ids, completions, finished, kv_caches, step, key)
    _, completions, _, _, step, _ = jax.lax.while_loop(cond_fun, decode_step, decode_state)
    step, next_toks = jax.device_get((step, completions))
    outputs = []
    for tokens in next_toks[:, :step].tolist():
        if eos_id is not None and eos_id in tokens:
            tokens = tokens[: tokens.index(eos_id)]
        outputs.append(tokenizer.decode(tokens) if tokens else "")

    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str)
    parser.add_argument("--prompt_path", type=str)
    parser.add_argument("--tokenizer_path", type=str, default="tinyjxllm/tokenizer/tinystories")
    parser.add_argument("--max_gen_toks", type=int, default=128)
    parser.add_argument(
        "--sampling", choices=["greedy", "random", "top_k", "top_p"], default="greedy"
    )
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--rope_max_seq_len", type=int, default=8192)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    # Load model
    model, model_config = load_model(
        model_path=args.model_path, rope_max_seq_len=args.rope_max_seq_len
    )
    # Load eval data
    prompts = load_list_of_text(args.prompt_path)
    # Load tokenizer
    tokenizer = Tokenizer(files_path=args.tokenizer_path, vocab_size=model_config.vocab_size)
    decode_start = time.perf_counter()
    outputs = decode(
        model,
        model_config,
        tokenizer,
        prompts,
        args.max_gen_toks,
        args.sampling,
        temp=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
    )
    period = time.perf_counter() - decode_start
    print(f"Decoding time: {period/60:.2f} min")
    # print the completions
    if args.verbose:
        for prompt, continuation in zip(prompts, outputs):
            print("The prompt is :", prompt)
            print("Completion is :", continuation)
    # Save as a json
    name = get_sampling_params(args)
    with open(os.path.join(args.model_path, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=4, ensure_ascii=False)
