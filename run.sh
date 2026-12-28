#!/bin/bash

cd /workspace/tinyjxllm || exit 1
mkdir -p logs
# 3800 steps
run() {
    local name=$1
    shift

    echo "=== Starting $name at $(date) ==="
    printf 'arg: <%q>\n' "$@"

    python tinyjxllm/trainer/pretrain.py \
        --run_name="$name" \
        --log_perstep \
        --eval_every=380 \
        --save_every=3800 \
        --log_every=200 \
        "$@" > "logs/$name.log" 2>&1

    local status=$?
    echo "=== Finished $name (exit code $status) at $(date) ==="
    return "$status"
}

run blog3-linear_chk32-lr_003 \
    --config=tinyjxllm/configs/linear_dense.toml \
    --precision=bfp16 \
    --stride=1024 \
    use_lr_schedular=true \
    lr_max=0.003 \
    lr_min=0.0001 \
    t_warmup=380 \
    num_iterations=3800 \
    t_final=3800 \
    batch_size=32 mode="chunkwise" num_chunks=32

run blog3-delta_chk32-lr_003 \
    --config=tinyjxllm/configs/delta_dense.toml \
    --precision=bfp16 \
    --stride=1024 \
    use_lr_schedular=true \
    lr_max=0.003 \
    lr_min=0.0001 \
    t_warmup=380 \
    num_iterations=3800 \
    t_final=3800 \
    batch_size=32 mode="chunkwise" num_chunks=32

run blog3-gated_delta_chk32-lr_003 \
    --config=tinyjxllm/configs/gated_delta_dense.toml \
    --precision=bfp16 \
    --stride=1024 \
    use_lr_schedular=true \
    lr_max=0.003 \
    lr_min=0.0001 \
    t_warmup=380 \
    num_iterations=3800 \
    t_final=3800 \
    batch_size=32 mode="chunkwise" num_chunks=32


run blog3-linear_gqa-lr_003 \
    --config=tinyjxllm/configs/hybrid_dense.toml \
    --precision=bfp16 \
    --stride=1024 \
    use_lr_schedular=true \
    lr_max=0.003 \
    lr_min=0.0001 \
    t_warmup=380 \
    num_iterations=3800 \
    t_final=3800 \
    batch_size=32 mode="chunkwise" num_chunks=32 \
    primary_attn="linear" secondary_attn_every=5 secondary_use_gqa=true secondary_num_kv_heads=3

run blog3-delta_gqa-lr_003 \
    --config=tinyjxllm/configs/hybrid_dense.toml \
    --precision=bfp16 \
    --stride=1024 \
    use_lr_schedular=true \
    lr_max=0.003 \
    lr_min=0.0001 \
    t_warmup=380 \
    num_iterations=3800 \
    t_final=3800 \
    batch_size=32 mode="chunkwise" num_chunks=32 \
    primary_attn="delta" secondary_attn_every=5 secondary_use_gqa=true secondary_num_kv_heads=3

run blog3-gated_delta_gqa-lr_003 \
    --config=tinyjxllm/configs/hybrid_dense.toml \
    --precision=bfp16 \
    --stride=1024 \
    use_lr_schedular=true \
    lr_max=0.003 \
    lr_min=0.0001 \
    t_warmup=380 \
    num_iterations=3800 \
    t_final=3800 \
    batch_size=32 mode="chunkwise" num_chunks=32 \
    primary_attn="gated_delta" secondary_attn_every=5 secondary_use_gqa=true secondary_num_kv_heads=3


echo "=== All runs done at $(date) ==="