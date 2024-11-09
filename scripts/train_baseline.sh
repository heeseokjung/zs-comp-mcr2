export CUDA_VISIBLE_DEVICES=1

torchrun --nproc_per_node 1 /MCR2-CG/train.py \
    --cfg /MCR2-CG/configs/CATER-Task1/c2c_baseline.yaml