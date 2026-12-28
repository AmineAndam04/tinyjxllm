import os  # noqa: I001

# For profiling
# os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_command_buffer="

# For performance
# I took 0.9 from https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md#flags-to-manage-memory-used-in-jaxxla
os.environ["XLA_CLIENT_MEM_FRACTION"] = "0.98"
# From https://docs.jax.dev/en/latest/gpu_performance_tips.html
# os.environ["XLA_FLAGS"] = (
#     "--xla_gpu_triton_gemm_any=True " "--xla_gpu_enable_latency_hiding_scheduler=true "
# )
import argparse
import time
import tomllib
from datetime import datetime
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from tinyjxllm.common.checkpoint import save_checkpoint
from tinyjxllm.common.gradient import clip_grads, global_norm
from tinyjxllm.common.load_data import data_loading, iterate_eval_data
from tinyjxllm.common.load_model import model_from_config
from tinyjxllm.common.logger import Logger
from tinyjxllm.common.loss import cross_entropy_loss
from tinyjxllm.common.scheduler import cosine_annealing
from tinyjxllm.evals.evals import evaluate_tasks, prepare_tasks
from tinyjxllm.layers.utils import cast_tree_to_type, cost_memory_analysis, count_params
from tinyjxllm.optim.optim import get_optim_by_name
from tinyjxllm.tokenizer.tokenizer import Tokenizer

DTYPES = {"fp32": jnp.float32, "fp16": jnp.float16, "bfp16": jnp.bfloat16}


def train(args):  # noqa: PLR0912, PLR0915
    # Random seeds
    rng = np.random.default_rng(args.seed)
    key = jax.random.key(args.seed)
    # Logger
    run_name = f"{args.run_name}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    logger = Logger(args, run_name)
    # Import train data
    train_data = np.load(args.train_path, mmap_mode="r")

    print("Tokens in training data: ", len(train_data))
    # Model
    model = model_from_config(config=args, key=key)
    print("Num params", count_params(model))
    # Optimizer + schedular if any
    optim_init, optim_update = get_optim_by_name(name=args.optim)
    optim_state = optim_init(
        model=model,
        lr=args.lr,
        beta_1=args.beta_1,
        beta_2=args.beta_2,
        decay=args.decay,
        eps=args.optim_eps,
    )
    if args.use_lr_schedular:
        lr_schedular = partial(
            cosine_annealing,
            lr_max=args.lr_max,
            lr_min=args.lr_min,
            t_warmup=args.t_warmup,
            t_final=args.t_final,
        )
    # Training precision
    train_dtype = DTYPES[args.precision]
    mpt_scale = jnp.array(args.scale if args.precision == "fp16" else 1.0)

    # Training & eval functions
    @jax.jit
    def loss_fn(model, x, y):
        model_mpt = cast_tree_to_type(model, dtype=train_dtype)
        y_hat = model_mpt(token_ids=x)
        return mpt_scale * cross_entropy_loss(logits=y_hat, targets=y)

    @jax.jit(donate_argnums=(0, 1))
    # TODO I should test the real benefits of donate_argnums with large nets
    def train_step(model, optim_state, x, y):
        with jax.named_scope("forward_backward"):
            loss, grads = jax.value_and_grad(loss_fn)(model, x, y)
        # unscale when using fp16
        if args.precision == "fp16":
            loss = loss / mpt_scale
            grads = jax.tree.map(lambda g: g / mpt_scale, grads)
        grad_norm = global_norm(grads)
        if args.clip_grads > 0:
            grads = clip_grads(grads, args.clip_grads, eps=args.optim_eps, norm=grad_norm)
        with jax.named_scope("update"):
            if args.precision == "fp16":
                finite = jnp.isfinite(grad_norm)
                model, optim_state = jax.lax.cond(
                    finite,
                    lambda _: optim_update(model=model, grad=grads, state=optim_state),
                    lambda _: (model, optim_state),
                    None,
                )
            else:
                finite = True
                model, optim_state = optim_update(model=model, grad=grads, state=optim_state)
        return model, optim_state, (loss, grad_norm, finite)

    # Evals

    @partial(jax.profiler.annotate_function, name="evaluate_step")
    def evaluate_step_lazy(model, val_data):
        total, count = 0.0, 0
        for x, y in iterate_eval_data(val_data, args.batch_size, args.context_length):
            total += (loss_fn(model, x, y) / mpt_scale) * x.size
            count += x.size
        return float(total) / count

    @jax.jit
    def evaluate_step_full(model, valid_data):
        def cond_fun(val):
            return val[0] + args.batch_size * args.context_length < len(valid_data)

        def body_fun(val):
            i, total, count = val
            window = jax.lax.dynamic_slice_in_dim(
                valid_data,
                start_index=i,
                slice_size=args.batch_size * args.context_length + 1,
            )
            x = window[:-1].reshape(args.batch_size, args.context_length)
            y = window[1:].reshape(args.batch_size, args.context_length)
            loss = loss_fn(model, x, y) / mpt_scale
            return (
                i + args.batch_size * args.context_length,
                total + loss * x.size,
                count + x.size,
            )

        i, total, count = 0, 0.0, 0
        if args.batch_size * args.context_length < len(valid_data):
            i, total, count = jax.lax.while_loop(cond_fun, body_fun, (i, total, count))
        remaining = (len(valid_data) - 1) % (args.batch_size * args.context_length)
        remaining -= remaining % args.context_length
        if remaining:
            window = jax.lax.dynamic_slice_in_dim(valid_data, i, remaining + 1)
            x = window[:-1].reshape(-1, args.context_length)
            y = window[1:].reshape(-1, args.context_length)
            loss = loss_fn(model, x, y) / mpt_scale
            total += loss * x.size
            count += x.size
        return total / count

    if args.lazy_load:
        valid_data = np.load(args.valid_path, mmap_mode="r")
        evaluate_step = evaluate_step_lazy
    else:
        valid_data = jnp.array(np.load(args.valid_path)).astype(jnp.int32)
        evaluate_step = evaluate_step_full
    if args.eval_tasks:
        datasets = prepare_tasks(Tokenizer(args.tokenizer_path, vocab_size=args.vocab_size), args)
    tracing = False
    if args.profile:
        profile_end = args.profile_start + args.profile_iterations - 1
        # these options are not always needed (depends on GPU, needed for T4 but not for RTX)
        # options = jax.profiler.ProfileOptions()
        # options.advanced_configuration = {
        #     "gpu_enable_cupti_activity_graph_trace": True,
        #     "gpu_dump_graph_node_mapping": True,
        # }
    # Train
    losses, grads, finites = [], [], []
    window_start = time.perf_counter()  # we tolerate the fact that we count compilation time at t=0
    elapsed_steps = 0
    num_tokens_perstep = args.batch_size * args.context_length
    for t in range(1, args.num_iterations + 1):
        # Check and prepare for profiling
        if args.profile and args.profile_start == t:
            jax.block_until_ready((model, optim_state))
            jax.profiler.start_trace(
                os.path.join(args.save_path, run_name),  # profiler_options=options
            )
            tracing = True
        with jax.profiler.StepTraceAnnotation("train", step_num=t):
            # lr scheduler
            if args.use_lr_schedular:
                with jax.profiler.TraceAnnotation("lr_scheduler"):
                    optim_state = optim_state._replace(lr=lr_schedular(t))
            # Get the batch
            x, y = data_loading(
                data=train_data,
                batch_size=args.batch_size,
                context_length=args.context_length,
                rng=rng,
            )
            # Expected FLOPs and Memory
            if t == 1:
                cost_memory_analysis(train_step, (model, optim_state, x, y))
            # Update the LLM
            model, optim_state, (loss, grad, finite) = train_step(model, optim_state, x, y)
            losses.append(loss)
            grads.append(grad)
            finites.append(finite)
            elapsed_steps += 1
        # Logging
        if t % args.log_every == 0 or t == args.num_iterations or t % args.eval_every == 0:
            with jax.profiler.TraceAnnotation("log_device"):
                losses = np.asarray(jax.device_get(losses))
                grads = np.asarray(jax.device_get(grads))
                finites = np.asarray(jax.device_get(finites), dtype=bool)
            with jax.profiler.TraceAnnotation("log_write"):
                if args.log_perstep:
                    for i in range(len(losses)):
                        step = t - len(losses) + i + 1
                        if np.isfinite(losses[i]):
                            logger.log("train/loss", losses[i], step * num_tokens_perstep)
                        if np.isfinite(grads[i]):
                            logger.log("train/grads", grads[i], step * num_tokens_perstep)

                valid_losses = losses[np.isfinite(losses)]
                valid_grads = grads[np.isfinite(grads)]
                if valid_losses.size > 0:
                    logger.log("train/avg_loss", valid_losses.mean(), t * num_tokens_perstep)
                if valid_grads.size > 0:
                    logger.log("train/avg_grads", valid_grads.mean(), t * num_tokens_perstep)
                    if not args.log_perstep:
                        logger.log("train/grads_max", valid_grads.max(), t * num_tokens_perstep)
                if args.precision == "fp16":
                    logger.log("train/skipped_frac", 1.0 - finites.mean(), t * num_tokens_perstep)
                if args.use_lr_schedular:
                    logger.log("train/lr", lr_schedular(t), t * num_tokens_perstep)

                # log tokens per second
                period = time.perf_counter() - window_start
                tok_per_s = (elapsed_steps * num_tokens_perstep) / period
                logger.log("perf/tokens_per_sec", tok_per_s, t * num_tokens_perstep)
                losses, grads, finites = [], [], []
                elapsed_steps = 0
                window_start = time.perf_counter()
        # Evaluate
        if t % args.eval_every == 0:
            with jax.profiler.TraceAnnotation("eval_wait"):
                jax.block_until_ready((model, optim_state))
            eval_start = time.perf_counter()
            val_loss = evaluate_step(model, valid_data)
            logger.log("val/loss", float(val_loss), t * num_tokens_perstep)
            if args.eval_tasks:
                model_mpt = cast_tree_to_type(model, dtype=train_dtype)
                results = evaluate_tasks(model_mpt, datasets, args)
                for task in args.eval_tasks:
                    for metric, val in results[task].items():
                        logger.log(f"val/{task}_{metric}", float(val), t * num_tokens_perstep)

            eval_end = time.perf_counter()
            window_start += eval_end - eval_start
        # Save checkpoint
        if t % args.save_every == 0:
            save_checkpoint(
                path=logger.log_dir,
                model=model,
                optim_state=optim_state,
                extra=vars(args),
                params_only=args.params_only,
            )
        if args.profile and t == profile_end:
            jax.block_until_ready((model, optim_state))
            jax.profiler.stop_trace()
            tracing = False
    # Final eval and checkpointing
    if args.num_iterations % args.eval_every != 0:
        val_loss = evaluate_step(model, valid_data)
        logger.log("val/loss", val_loss, args.num_iterations * num_tokens_perstep)
        if args.eval_tasks:
            model_mpt = cast_tree_to_type(model, dtype=train_dtype)
            results = evaluate_tasks(model_mpt, datasets, args)
            for task in args.eval_tasks:
                for metric, val in results[task].items():
                    logger.log(
                        f"val/{task}_{metric}", float(val), args.num_iterations * num_tokens_perstep
                    )
    save_checkpoint(
        path=logger.log_dir,
        model=model,
        optim_state=optim_state,
        extra=vars(args),
        params_only=args.params_only,
    )
    logger.close()
    if tracing:  # run ended inside the window
        jax.profiler.stop_trace()


if __name__ == "__main__":
    print(jax.devices(), jax.default_backend())
    parser = argparse.ArgumentParser(description="Train a Transformer LM")
    # Data and seed
    parser.add_argument("--train_path", type=str, default="data/owt_train.npy")
    parser.add_argument("--valid_path", type=str, default="data/owt_valid.npy")
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    parser.add_argument("--seed", type=int, default=42)
    # Model config
    parser.add_argument("--config", type=str, default="tinyjxllm/configs/base_dense.toml")
    # Mixed Precision Training
    parser.add_argument("--precision", choices=["fp32", "fp16", "bfp16"], default="fp32")
    parser.add_argument("--scale", type=float, default=1024)

    # Logger
    parser.add_argument("--logger", choices=["tensorboard", "wandb"], default="wandb")
    parser.add_argument("--wandb_project", type=str, default="JAX-LLMs")
    parser.add_argument("--wandb_entity", type=str, default="andamamine-cleanmarl")
    parser.add_argument("--run_name", type=str, default="LM-Transformer")
    parser.add_argument("--log_perstep", action="store_true")
    parser.add_argument("--log_every", type=int, default=20)
    # Eval
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--lazy_load", action="store_true")
    parser.add_argument(
        "--eval_tasks",
        nargs="+",
        type=str,
        default=["wikitext", "arc_easy", "hellaswag", "piqa", "winogrande", "lambada"],
    )
    parser.add_argument("--tokenizer_path", type=str, default="tinyjxllm/tokenizer/owt")
    parser.add_argument("--stride", type=int, default=256)
    # SAVE
    parser.add_argument("--save_path", type=str, default="runs")
    parser.add_argument("--params_only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_every", type=int, default=5000)
    # Profile
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile_start", type=int, default=10)
    parser.add_argument("--profile_iterations", type=int, default=10)

    cli_values = vars(parser.parse_args())
    config_path = cli_values.pop("config")
    with open(config_path, "rb") as f:
        config_values = tomllib.load(f)
    for override in cli_values.pop("overrides"):
        key, sep, value = override.partition("=")
        if sep and isinstance(config_values.get(key), str) and not value.startswith(("'", '"')):
            config_values[key] = value
        else:
            config_values.update(tomllib.loads(override))
    args = argparse.Namespace(**(config_values | cli_values))
    train(args=args)
