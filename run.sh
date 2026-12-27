#!/bin/bash
cd /workspace/tinyjxllm
mkdir -p logs

run() {
  name=$1; shift
  echo "=== Starting $name at $(date) ==="
  python python tinyjxllm/trainer/pretrain.py --run_name="$name" "$@" --log_perstep= --eval_every=1000 --save_every=50000  --log_every=200 --lazy_load > "logs/$name.log" 2>&1
  echo "=== Finished $name (exit code $?) at $(date) ==="
}

# Fixed Learning rate
run blog3-lrmax_003 \
  --config=tinyjxllm/configs/base_dense.toml --precision=bfp16 \
  --use_lr_schedular --lr_max=0.003  --lr_min=0.0001  --t_warmup=2000 --stride=256

echo "=== All runs done at $(date) ==="