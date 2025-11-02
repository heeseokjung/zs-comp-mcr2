import os

import torch
torch.cuda.init()
import torch.nn as nn
import torch.distributed as dist
from tqdm import tqdm
import wandb
import numpy as np

from utils.main_utils import *
from utils.logging import SummaryWriterWrapper
from utils.metric import compute_multiple_aps, sigmoid

# label mapping load 해놓기 
# EDM_MAP = np.load("/data/CATER/c2c_cater/mapping/composite_mappings.npy", allow_pickle=True).item()

# val, test은 AC_label로 조합, val_swap, test_swap은 BC_label로 조합되어있음
A_LABEL = [0, 2, 5, 7, 9]
B_LABEL = [1, 3, 6, 8, 10]
C_LABEL = [13, 11, 12, 4]

# test_dataloader 도 되게 해야함

def evaluate(
    cfg,
    model,
    val_dataloader,
    rank,
    dataset_type,
    is_unseen,
    epoch
):
    EDM_MAP = np.load(cfg.DATA.mapping, allow_pickle=True).item()
    loss_function = nn.BCELoss()
    y, y_h, y_s, val_ap = [], [], [], []
    with torch.no_grad():
        model.eval()
        # report용 각 loss 담는 그릇 필요

        epoch_atomic_loss = 0.0
        epoch_val_loss = 0.0
        epoch_obj_loss = 0.0
        epoch_act_loss = 0.0
        for batch in tqdm(val_dataloader, total=len(val_dataloader), desc=dataset_type):
            videos = batch["input"]["vid_feature"].cuda()
            labels = batch["target"]
            # videos = batch[0].cuda() # (B, T, C, H, W)
            # labels = batch[1].cuda() # (B, N_class)
            logits = model(videos) 
            val_atomic_loss = loss_function(logits["atomic_prob"], labels["b_target_aaidx"].float().cuda()).cpu().detach().item()
            val_obj_loss = loss_function(logits["object_prob"], labels["b_target_objidx"].cuda()).cpu().detach().item()
            val_act_loss = loss_function(logits["action_prob"], labels["b_target_actidx"].cuda()).cpu().detach().item()
            val_loss = val_atomic_loss + val_obj_loss + val_act_loss

            epoch_atomic_loss += val_atomic_loss
            epoch_obj_loss += val_obj_loss
            epoch_act_loss += val_act_loss
            epoch_val_loss += val_loss
            for idx in range(videos.shape[0]):
                pred_score = logits['atomic_prob'][idx].cpu().detach().numpy()

                pred_label = (pred_score > 0.5)
                true_label = labels['b_target_aaidx'][idx].cpu().detach().numpy()
                num_classes = labels['b_target_aaidx'][idx].shape[-1]

                y.append(true_label)
                y_h.append(pred_label)
                y_s.append(pred_score)
        
        val_ap = compute_multiple_aps(y, y_s)
        epoch_atomic_loss = epoch_atomic_loss / len(val_dataloader)
        epoch_obj_loss = epoch_obj_loss / len(val_dataloader)
        epoch_act_loss = epoch_act_loss / len(val_dataloader)
        epoch_val_loss = epoch_val_loss / len(val_dataloader)


    evaluate_result = {
        "mean AP" : val_ap,
        f"{dataset_type}_atomic_loss" : epoch_atomic_loss,
        f"{dataset_type}_obj_loss" : epoch_obj_loss,
        f"{dataset_type}_act_loss" : epoch_act_loss,
        f"{dataset_type}_total_loss" : epoch_val_loss
    }

    # "label_name" : 
    label_ap ={}
    for key, val in EDM_MAP["AA_map"].items():
        # key : "sphere_slide", value : 0
        key = f"{dataset_type}/" + key
        if val_ap[val] == -1:
            label_ap[key] = 0
        else:
            label_ap[key] = val_ap[val]

    print(f"=================={dataset_type} RESULT======================")
    if is_unseen == False:
        parsed_val_ap = val_ap[A_LABEL]
        mAP_key = "Seen mAP" 
    else:
        parsed_val_ap = val_ap[B_LABEL]
        mAP_key = "Unseen mAP"
        
    print(f"{mAP_key} : {parsed_val_ap[parsed_val_ap != -1].mean().item()}")
    print(evaluate_result["mean AP"])
    for key, val in label_ap.items():
        print(f"{key} : {val}")
    print(f"atomic loss : {evaluate_result[f'{dataset_type}_atomic_loss']}")
    print(f"obj loss : {evaluate_result[f'{dataset_type}_obj_loss']}")
    print(f"act loss : {evaluate_result[f'{dataset_type}_act_loss']}")
    print(f"total val loss : {evaluate_result[f'{dataset_type}_total_loss']}")
    
        
    if cfg.WANDB.use_wandb and rank == 0:
        wandb_log = {
            f"{dataset_type}/{mAP_key}" : parsed_val_ap[parsed_val_ap != -1].mean().item(),
            f"{dataset_type}/atomic_loss" : epoch_atomic_loss,
            f"{dataset_type}/obj_loss" : epoch_obj_loss,
            f"{dataset_type}/act_loss" : epoch_act_loss,
            f"{dataset_type}/total_loss" : epoch_val_loss
        }
        wandb_log.update(label_ap)
        wandb.log(wandb_log, step=epoch)
    
    return parsed_val_ap[parsed_val_ap != -1].mean().item()



def has_nan_or_inf(tensor):
    """
    Checks if a tensor contains any NaN or Infinite values.

    Args:
        tensor (torch.Tensor): The tensor to check.

    Returns:
        bool: True if the tensor contains NaN or Infinite values, otherwise False.
    """
    return torch.isnan(tensor).any().item() or torch.isinf(tensor).any().item()

def is_between_0_and_1(tensor):
    """
    Checks if all elements in a tensor are between 0 and 1, inclusive.

    Args:
        tensor (torch.Tensor): The tensor to check.

    Returns:
        bool: True if all elements are between 0 and 1 (inclusive), otherwise False.
    """
    return ((tensor >= 0) & (tensor <= 1)).all().item()


def train(
    cfg,
    model,
    rank,
    optimizer,
    lr_scheduler,
    start_epoch,
    ddp_train_sampler,
    train_dataloader,
    val_dataloader,
    test_dataloader,
    val_swap_dataloader,
    test_swap_dataloader
):

    loss_function = nn.BCELoss()#multi-one hot label 로 target을 구성하려면 이거 써야함


    for epoch in range(start_epoch, cfg.TRAIN.EPOCHS):
        if dist.is_available() and dist.is_initialized():
            ddp_train_sampler.set_epoch(epoch)
            
        model = model.train()

        epoch_total_loss = 0.0
        epoch_atomic_loss = 0.0
        epoch_obj_loss = 0.0
        epoch_act_loss = 0.0
        for idx, batch in enumerate(tqdm(train_dataloader, desc=f"Epoch {epoch}")):

            videos = batch["input"]["vid_feature"].cuda()
            labels = batch["target"]
            # videos = batch[0].cuda() # (B, T, C, H, W)
            # labels = batch[1].cuda() # (B, N_class)
            optimizer.zero_grad()
            logits = model(videos) #c2c로 넣어야됨

            atomic_loss = loss_function(logits["atomic_prob"], labels["b_target_aaidx"].float().cuda())
            obj_loss = loss_function(logits["object_prob"], labels["b_target_objidx"].cuda())
            act_loss = loss_function(logits["action_prob"], labels["b_target_actidx"].cuda())


            loss = atomic_loss + obj_loss + act_loss
            loss.backward()
            optimizer.step()
            epoch_total_loss += loss.cpu().detach().item()
            epoch_atomic_loss += atomic_loss.cpu().detach().item()
            epoch_obj_loss += obj_loss.cpu().detach().item()
            epoch_act_loss += act_loss.cpu().detach().item()
            
        if lr_scheduler != None:
            lr_scheduler.step()

        if cfg.WANDB.use_wandb and rank == 0:
            wandb_log = {
                "train/atomic_loss" : epoch_atomic_loss / len(train_dataloader),
                "train/obj_loss" : epoch_obj_loss / len(train_dataloader),
                "train/act_loss" : epoch_act_loss / len(train_dataloader),
                "train/total_loss" : epoch_total_loss / len(train_dataloader),
                "train/lr_scratch" : optimizer.param_groups[0]["lr"],
                "train/lr_ve" : optimizer.param_groups[1]["lr"]
            }
            wandb.log(wandb_log, step=epoch)

        if (epoch + 1) % cfg.TRAIN.EVAL_FREQ == 0 and rank == 0:
            # val_map = evaluate(cfg, model, val_dataloader, rank=rank,dataset_type='val', is_unseen=False)
            test_map = evaluate(cfg, model, test_dataloader, rank=rank,dataset_type='test', is_unseen=False, epoch=epoch)
            if "CG" in cfg.DATA.task:
                # val_swap_map = evaluate(cfg, model, val_swap_dataloader, rank=rank,dataset_type='val_swap',is_unseen=True)
                test_swap_map = evaluate(cfg, model, test_swap_dataloader, rank=rank,dataset_type='test_swap',is_unseen=True, epoch=epoch)
                
                if test_map == 0 or test_swap_map == 0:
                    harmonic_mean = 0
                else:
                    harmonic_mean = (2*test_map * test_swap_map) / (test_map+test_swap_map)
                if cfg.WANDB.use_wandb and rank == 0:
                    print(f"Test Harmonic mean : {harmonic_mean}")
                    wandb_log = {
                        f"harmonic/map_harmonic_mean" : harmonic_mean
                    }
                    wandb.log(wandb_log, step=epoch)
                    


def main():
    # initialize config
    cfg = init_config()

    # ddp setting
    dist.init_process_group("nccl")
    rank = dist.get_rank() % torch.cuda.device_count()
    torch.cuda.set_device(rank)
    setup_for_distributed(rank == 0)

    if cfg.WANDB.use_wandb and rank == 0:
        wandb.init(
            # set the wandb project where this run will be logged
            project=cfg.WANDB.wandb_project,
            name=cfg.WANDB.wandb_run_name,
            # track hyperparameters and run metadata
            config=cfg,
        )

    # set random seed
    if hasattr(cfg, "SEED"):
        set_random_seed(cfg.seed, rank)

    # initialize model
    cfg, model, optimizer, scheduler, start_epoch = init_model(cfg)

    # check model trainable parameters
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    scale = 1000000
    print("===============================================")
    print(f"Trainable model parameters : {count_parameters(model) / scale}M")
    print("===============================================")

    # initialized dataloader
    ddp_train_sampler, train_dataloader, val_dataloader, test_dataloader, val_swap_dataloader, test_swap_dataloader = init_dataloader(cfg)

    # train loop
    train(
        cfg=cfg,
        model=model,
        rank=rank,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        start_epoch=start_epoch,
        ddp_train_sampler=ddp_train_sampler,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        test_dataloader=test_dataloader,
        val_swap_dataloader=val_swap_dataloader,
        test_swap_dataloader=test_swap_dataloader
    )


if __name__ == "__main__":
    main()