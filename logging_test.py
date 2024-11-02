import os
import torch
import torch.nn as nn
import torch.distributed as dist

from tqdm import tqdm
from utils.main_utils import set_random_seed, setup_for_distributed, init_config
from utils.logging import SummaryWriterWrapper


def logging_test(cfg):
    writer = SummaryWriterWrapper(cfg)

    for epoch in range(50):
        for data in range(100):
            writer.add_scalar("train/loss", torch.randn(16).cuda())
        for data in range(30):
            writer.add_scalar("val/loss", torch.randn(8).cuda())
            writer.add_scalar("preds", torch.randn(8, 174).cuda())
            writer.add_scalar("labels", torch.randn(8, 174).cuda())
    
        writer.write_scalar(epoch)
        writer.reset()


def main():
    # initialize config
    cfg = init_config()

    # ddp setting
    dist.init_process_group("nccl")
    rank = dist.get_rank() % torch.cuda.device_count()
    torch.cuda.set_device(rank)
    setup_for_distributed(rank == 0)

    # set random seed
    if hasattr(cfg, "SEED"):
        set_random_seed(cfg.seed, rank)

    cfg.TRAIN.SAVE_DIR = "/root/tmp"
    logging_test(cfg)

    


if __name__ == "__main__":
    main()