import jax
import jax.numpy as jnp


def find_d_ff_(d_model: int, multiple_of: int = 64) -> int:
    """
    A helper function to find a nearby multiple of 64
    """
    d_ff = 8 * d_model / 3
    return multiple_of * round(d_ff / multiple_of)


def jax_pprint(model):
    def visit(name, value, depth=0):
        indent = "  " * depth

        if hasattr(value, "shape"):
            print(f"{indent}{name}: shape={value.shape}, dtype={value.dtype}")

        elif hasattr(value, "tree_flatten_with_keys"):
            print(f"{indent}{name}: {type(value).__name__}")
            children, _ = value.tree_flatten_with_keys()

            for key, child in children:
                visit(key.name, child, depth + 1)

        elif isinstance(value, (tuple, list)):
            print(f"{indent}{name}:")

            for index, child in enumerate(value):
                visit(f"[{index}]", child, depth + 1)

        else:
            print(f"{indent}{name}: {value}")

    visit("Model", model)


def count_params(model):
    return sum(leaf.size for leaf in jax.tree.leaves(model))


def cost_memory_analysis(train_step, args):
    """
    See: https://github.com/AI-Hypercomputer/maxtext/blob/5c79cad4a21afd3e7fc6ef9688e6fc56ce317a9e/src/maxtext/utils/max_utils.py#L912
    """
    compiled = train_step.lower(*args).compile()
    cost = compiled.cost_analysis()
    mem = compiled.memory_analysis()
    args_mem = mem.argument_size_in_bytes / 1024**3
    out_mem = mem.output_size_in_bytes / 1024**3
    alias_mem = mem.alias_size_in_bytes / 1024**3
    temp_size = mem.temp_size_in_bytes / 1024**3
    total_size = args_mem + out_mem + temp_size - alias_mem
    print(f"FLOPs: {cost['flops']:.2f}")
    print(f"Bytes accessed: {cost['bytes accessed']/ (1024**3):.2f} GiB")
    print(
        f"Memory: total {total_size:.2f} | "
        f"temp {temp_size:.2f} | "
        f"args {args_mem:.2f} | "
        f"out {out_mem:.2f} GiB"
    )


def cast_tree_to_type(tree, dtype):
    return jax.tree.map(
        lambda x: x.astype(dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x, tree
    )


def get_padding_mask(S, seq_lengths):
    indices = jnp.arange(S)[None, None, :]
    mask = indices < seq_lengths[:, None, None]
    return mask[:, None, :, :]


def get_causal_mask(S):
    mask = jnp.tril(jnp.ones((S, S), dtype=bool))
    return mask[None, None, :, :]
