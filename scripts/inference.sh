run_dir=/home/joh/Sync/pro/ddpm/experiments/CIFAR10/baseline_bs128_20261216-173252
mode=latest
device=cuda


python -m ddpm.inference.inference \
    --run_dir "$run_dir" \
    --mode "$mode" \
    --device "$device"