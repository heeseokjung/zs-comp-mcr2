import torch
import torch.distributed as dist
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from utils.metric import compute_multiple_aps


class SummaryWriterWrapper:
    def __init__(self, cfg):
        self.cfg = cfg

        if dist.get_rank() == 0:
            self.writer = SummaryWriter(log_dir=cfg.TRAIN.SAVE_DIR)  

        self.scalars = {
            "train/loss": [],
            "val/loss": [],
            "preds": [],
            "labels": [],
        }

    def add_scalar(self, key, value):
        self.scalars[key].append(value)

    def write_scalar(self, epoch):
        gathered_scalars = self.all_gather()

        if dist.get_rank() == 0:
            self.writer.add_scalar("epoch", epoch, epoch)
            for k, v in gathered_scalars.items():
                if "loss" in k:
                    self.writer.add_scalar(k, v.mean().item(), epoch)

            preds = gathered_scalars["preds"].detach().cpu().numpy()
            labels = gathered_scalars["labels"].detach().cpu().numpy()
            aps = compute_multiple_aps(labels, preds)
            mAP = np.mean([x for x in aps if x >= 0])
            self.writer.add_scalar("val/mAP", mAP, epoch)

    def all_gather(self):
        gathered_scalars = {}
        for k, v in self.scalars.items():
            v = torch.cat(v, dim=0)
            v_gathered = [torch.zeros_like(v) for _ in range(dist.get_world_size())]
            dist.all_gather(v_gathered, v)
            gathered_scalars[k] = torch.cat(v_gathered, dim=0)

        return gathered_scalars

    def reset(self):
        scalars = {}
        for k, v in self.scalars.items():
            scalars[k] = []
        self.scalars = scalars