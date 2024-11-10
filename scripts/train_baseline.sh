
# TASK1 CG + C2C baseline + w2v random
export CUDA_VISIBLE_DEVICES=0
# export CUDA_LAUNCH_BLOCKING=1

torchrun --nproc_per_node 1 --master_port 12031 /MCR2-CG/train.py \
    --cfg /MCR2-CG/configs/CATER-Task1/c2c_baseline.yaml