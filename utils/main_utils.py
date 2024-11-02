import os
import argparse
import builtins
import datetime
import random
import numpy as np
import torch
import torch.distributed as dist

from utils.lr_scheduler import WarmupCosineLR

from fvcore.common.config import CfgNode
# from models.registry import MODEL_REGISTRY
# from dataset.registry import DATASET_REGISTRY


def init_config():
    parser = argparse.ArgumentParser()

    parser.add_argument("--cfg", dest="cfg_file", type=str,
        help="Path to the config file")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER,
        help="See slowfast/config/defaults.py for all options")
    
    args = parser.parse_args()

    cfg = CfgNode()
    cfg.set_new_allowed(True)

    if args.cfg_file is not None:
        cfg.merge_from_file(args.cfg_file)
    if args.opts is not None:
        cfg.merge_from_list(args.opts)

    # make save directory
    if cfg.RUN_NAME is not None:
        cfg.TRAIN.SAVE_DIR = os.path.join(cfg.TRAIN.SAVE_DIR, cfg.RUN_NAME)
    else:
        cfg.TRAIN.SAVE_DIR = os.path.join(cfg.TRAIN.SAVE_DIR, cfg.MODEL.NAME)
    os.makedirs(cfg.TRAIN.SAVE_DIR, exist_ok=True)

    return cfg


def set_random_seed(seed, rank):
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)


def setup_for_distributed(is_master):
    """
    This function disables printing when not in master process
    """
    builtin_print = builtins.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            now = datetime.datetime.now().time()
            builtin_print('[{}] '.format(now), end='')  # print with time stamp
            builtin_print(*args, **kwargs)

    builtins.print = print


def get_optimizer(cfg, model):
    params = []
    for n, p in model.named_parameters():
        if "video_encoder" in n:
            continue
        else:
            params.append(p)

    if cfg.TRAIN.OPTIMZER == "adam":
        optimizer = torch.optim.Adam([
            {"params": params, "lr": cfg.TRAIN.LR, "weight_decay": cfg.TRAIN.WEIGHT_DECAY},
        ], eps=1e-8)
    else:
        raise NotImplementedError

    return optimizer


def init_model(cfg):
    ckpt = None
    start_epoch = 0

    if cfg.RESUME:
        ckpt = torch.load(cfg.RESUME)
        cfg = ckpt["cfg"]

    model = MODEL_REGISTRY.get(cfg.MODEL.NAME)(cfg.MODEL)
    optimizer = get_optimizer(cfg, model)
    lr_scheduler = WarmupCosineLR(
        optimizer=optimizer,
        milestones=[cfg.TRAIN.WARMUP_EPOCHS, cfg.TRAIN.EPOCHS],
        warmup_iters=cfg.TRAIN.WARMUP_EPOCHS,
        min_ratio=1e-8,
    )

    if ckpt:
        model = model.load_state_dict(ckpt["params"])
        optimizer = optimizer.load_state_dict(ckpt["optimizer"])
        lr_scheduler = lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        start_epoch = ckpt["epoch"] + 1

    # ddp
    model = model.to("cuda")
    model = torch.nn.parallel.DistributedDataParallel(model)

    return cfg, model, optimizer, lr_scheduler, start_epoch


def init_dataloader(cfg):
    dataset = DATASET_REGISTRY.get(cfg.DATA.NAME)
    
    train_dataset = dataset(
        root=cfg.DATA.PATH,
        phase="train",
        split="compositional-split-natural",
        tdn_input=False,
        aux_input=False,
        ade_input=False,
        frames_duration=cfg.DATA.NUM_FRAMES,
        use_composed_pair_loss=False,
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg.TRAIN.BATCH_SIZE,
        sampler=torch.utils.data.DistributedSampler(train_dataset),
        num_workers=cfg.TRAIN.NUM_WORKERS,
        pin_memory=cfg.TRAIN.PIN_MEMORY,
    )

    val_dataset = dataset(
        root=cfg.DATA.PATH,
        phase="val",
        split="compositional-split-natural",
        tdn_input=False,
        aux_input=False,
        ade_input=False,
        frames_duration=cfg.DATA.NUM_FRAMES,
        use_composed_pair_loss=False,
    )
    val_dataloader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(
            val_dataset, 
            range(dist.get_rank(), len(val_dataset), dist.get_world_size())
        ),
        batch_size=1,
        shuffle=False,
        num_workers=cfg.EVAL.NUM_WORKERS,
        pin_memory=cfg.EVAL.PIN_MEMORY,
    )

    test_dataset = dataset(
        root=cfg.DATA.PATH,
        phase="test",
        split="compositional-split-natural",
        tdn_input=False,
        aux_input=False,
        ade_input=False,
        frames_duration=cfg.DATA.NUM_FRAMES,
        use_composed_pair_loss=False,
    )
    test_dataloader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(
            test_dataset, 
            range(dist.get_rank(), len(test_dataset), dist.get_world_size())
        ),
        batch_size=1,
        shuffle=False,
        num_workers=cfg.EVAL.NUM_WORKERS,
        pin_memory=cfg.EVAL.PIN_MEMORY,
    )

    return train_dataloader, val_dataloader, test_dataloader


def save_checkpoint(cfg, model, optimizer, lr_scheduler, epoch, filename=None):
    if dist.get_rank() != 0:
        return

    checkpoint = {
        "cfg": cfg,
        "params": model.module.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "epoch": epoch,
    }

    if filename is None:
        filename = f"checkpoint-{epoch}.ckpt"

    torch.save(checkpoint, os.path.join(cfg.TRAIN.SAVE_DIR, filename))
    