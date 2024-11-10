# TASK1 CG Ours w2v random

export CUDA_VISIBLE_DEVICES=1

torchrun --nproc_per_node 1 --master_port 42893 /MCR2-CG/train.py \
    --cfg /MCR2-CG/configs/CATER-Task1/task1_cg.yaml