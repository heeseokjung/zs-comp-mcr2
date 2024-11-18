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
from models.registry import MODEL_REGISTRY

from dataset.cater import CaterDataset
from dataset.registry import DATASET_REGISTRY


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


# def get_optimizer(cfg, model):
#     params = []
#     for n, p in model.named_parameters():
#         if "video_encoder" in n:
#             continue
#         else:
#             params.append(p)

#     if cfg.TRAIN.OPTIMZER == "adam":
#         optimizer = torch.optim.Adam([
#             {"params": params, "lr": cfg.TRAIN.LR, "weight_decay": cfg.TRAIN.WEIGHT_DECAY},
#         ], eps=1e-8)
#     else:
#         raise NotImplementedError

#     return optimizer

def get_optimizer(cfg, model):
    comp_param = []
    video_en_param = []
    for name, param in model.named_parameters():
        if "video_encoder" in name:
            video_en_param.append(param)
        else:
            comp_param.append(param)
    
    optimizer = torch.optim.Adam(
        [
            {"params" : comp_param, "lr" : cfg.TRAIN.com_lr, "weight_decay" : cfg.TRAIN.com_wd},
            {"params" : video_en_param, "lr" : cfg.TRAIN.ve_lr, "weight_decay" : cfg.TRAIN.ve_wd}
        ],
        lr = cfg.TRAIN.ve_lr, eps=1e-8, weight_decay=cfg.TRAIN.ve_wd
    )
    # optimizer = torch.optim.AdamW(
    #     [
    #         {"params": comp_param, "lr": cfg.TRAIN.com_lr, "weight_decay": cfg.TRAIN.com_wd},
    #         {"params": video_en_param, "lr": cfg.TRAIN.ve_lr, "weight_decay": cfg.TRAIN.ve_wd},
    #     ],
    #     eps=1e-8  
    # )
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
    # lr_scheduler = None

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
        cfg=cfg,
        phase="train",
        split=cfg.DATA.train_split,
        vid_path=cfg.DATA.vid_path,
        task=cfg.DATA.task,
        frames_duration=cfg.DATA.NUM_FRAMES,
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg.TRAIN.BATCH_SIZE,
        sampler=torch.utils.data.DistributedSampler(train_dataset),
        num_workers=cfg.TRAIN.NUM_WORKERS,
        collate_fn=train_dataset.cater_collate_fn,
        pin_memory=cfg.TRAIN.PIN_MEMORY,
        shuffle=False
    )

    val_dataset = dataset(
        cfg=cfg,
        phase="val",
        split=cfg.DATA.val_split,
        vid_path=cfg.DATA.vid_path,
        task=cfg.DATA.task,
        frames_duration=cfg.DATA.NUM_FRAMES,
    )
    val_dataloader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(
            val_dataset, 
            range(dist.get_rank(), len(val_dataset), dist.get_world_size())
        ),
        batch_size=1,
        shuffle=False,
        num_workers=cfg.EVAL.NUM_WORKERS,
        collate_fn=val_dataset.cater_collate_fn,
        pin_memory=cfg.EVAL.PIN_MEMORY,
    )


    test_dataset = dataset(
        cfg=cfg,
        phase="test",
        split=cfg.DATA.test_split,
        vid_path=cfg.DATA.vid_path,
        task=cfg.DATA.task,
        frames_duration=cfg.DATA.NUM_FRAMES,
    )
    test_dataloader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(
            test_dataset, 
            range(dist.get_rank(), len(test_dataset), dist.get_world_size())
        ),
        batch_size=1,
        shuffle=False,
        num_workers=cfg.EVAL.NUM_WORKERS,
        collate_fn=test_dataset.cater_collate_fn,
        pin_memory=cfg.EVAL.PIN_MEMORY,
    )

    if "CG" not in cfg.DATA.task:
        val_swap_dataloader = None
        test_swap_dataloader = None
    else:
        val_swap_dataset = dataset(
            cfg=cfg,
            phase="val_swap",
            split=cfg.DATA.val_swap_split,
            vid_path=cfg.DATA.vid_path,
            task=cfg.DATA.task,
            frames_duration=cfg.DATA.NUM_FRAMES,
        )
        val_swap_dataloader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(
                val_swap_dataset, 
                range(dist.get_rank(), len(val_swap_dataset), dist.get_world_size())
            ),
            batch_size=1,
            shuffle=False,
            num_workers=cfg.EVAL.NUM_WORKERS,
            collate_fn=val_swap_dataset.cater_collate_fn,
            pin_memory=cfg.EVAL.PIN_MEMORY,
        )


        test_swap_dataset = dataset(
            cfg=cfg,
            phase="test_swap",
            split=cfg.DATA.test_swap_split,
            vid_path=cfg.DATA.vid_path,
            task=cfg.DATA.task,
            frames_duration=cfg.DATA.NUM_FRAMES,
        )
        test_swap_dataloader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(
                test_swap_dataset, 
                range(dist.get_rank(), len(test_swap_dataset), dist.get_world_size())
            ),
            batch_size=1,
            shuffle=False,
            num_workers=cfg.EVAL.NUM_WORKERS,
            collate_fn=test_swap_dataset.cater_collate_fn,
            pin_memory=cfg.EVAL.PIN_MEMORY,
        )


    return train_dataloader, val_dataloader, test_dataloader, val_swap_dataloader, test_swap_dataloader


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
    