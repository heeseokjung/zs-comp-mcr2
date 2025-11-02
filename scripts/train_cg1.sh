# TASK1 CG Ours w2v random

export CUDA_VISIBLE_DEVICES=2


torchrun --nproc_per_node 1 --master_port 19283 /zs-comp-mcr2/train_new.py \
    --cfg /zs-comp-mcr2/configs/CATER-Task1/exp20.yaml
