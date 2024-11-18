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
EDM_MAP = np.load("/data/CATER/c2c_cater/mapping/composite_mappings.npy", allow_pickle=True).item()



# test_dataloader 도 되게 해야함

def evaluate(
    cfg,
    model,
    val_dataloader
):
    # val set으로 추가하고 metric return 하도록 
    loss_function = nn.BCELoss()
    y, y_h, y_s, val_ap = [], [], [], []
    with torch.no_grad():
        model.eval()
        # report용 각 loss 담는 그릇 필요

        epoch_atomic_loss = 0.0
        epoch_val_loss = 0.0
        epoch_obj_loss = 0.0
        epoch_act_loss = 0.0
        for batch in tqdm(val_dataloader, total=len(val_dataloader), desc='VALID'):
            videos = batch["input"]["vid_feature"].cuda()
            labels = batch["target"]
            # videos = batch[0].cuda() # (B, T, C, H, W)
            # labels = batch[1].cuda() # (B, N_class)
            logits = model(videos) #c2c로 넣어야됨
            # TODO : 아래와 같은 꼴로 계산되어야함 -> 이렇게 나오도록 logits을 design
            # breakpoint()
            val_atomic_loss = loss_function(logits["atomic_prob"], labels["b_target_aaidx"].float().cuda()).cpu().detach().item()
            val_obj_loss = loss_function(logits["object_prob"], labels["b_target_objidx"].cuda()).cpu().detach().item()
            val_act_loss = loss_function(logits["action_prob"], labels["b_target_actidx"].cuda()).cpu().detach().item()
            val_loss = val_atomic_loss + val_obj_loss + val_act_loss

            epoch_atomic_loss += val_atomic_loss
            epoch_obj_loss += val_obj_loss
            epoch_act_loss += val_act_loss
            epoch_val_loss += val_loss
            for idx in range(videos.shape[0]):
                pred_score = logits['atomic_prob'][idx].cpu().detach().numpy() # batch size => 1
                #NOTE -> task에 따라 평가해야하므로 vid_action 이런걸로 바꾸자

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
        "val_atomic_loss" : epoch_atomic_loss,
        "val_obj_loss" : epoch_obj_loss,
        "val_act_loss" : epoch_act_loss,
        "val_total_loss" : epoch_val_loss
    }

    #TODO
    # -> ap를 각 class에 맞게 어떤 label이 어떤 값을 가지는지..
    # "label_name" : 
    label_ap ={}
    for key, val in EDM_MAP["AA_map"].items():
        # key : "sphere_slide", value : 0
        key = "val/" + key
        if val_ap[val] == -1:
            label_ap[key] = 0
        else:
            label_ap[key] = val_ap[val]

    print("==================EVAL RESULT======================")
    print(f"mAP : {val_ap[val_ap != -1].mean().item()}")
    print(evaluate_result["mean AP"])
    for key, val in label_ap.items():
        print(f"{key} : {val}")
    print(f"atomic loss : {evaluate_result['val_atomic_loss']}")
    print(f"obj loss : {evaluate_result['val_obj_loss']}")
    print(f"act loss : {evaluate_result['val_act_loss']}")
    print(f"total val loss : {evaluate_result['val_total_loss']}")
    
    if cfg.WANDB.use_wandb:
        wandb_log = {
            "val/mAP" : val_ap[val_ap != -1].mean().item(),
            "val/atomic_loss" : epoch_atomic_loss,
            "val/obj_loss" : epoch_obj_loss,
            "val/act_loss" : epoch_act_loss,
            "val/total_loss" : epoch_val_loss
        }
        wandb_log.update(label_ap)
        wandb.log(wandb_log)


    # return evaluate_result


def evaluate_test(
    cfg,
    model,
    val_dataloader
):
    # val set으로 추가하고 metric return 하도록 
    loss_function = nn.BCELoss()
    y, y_h, y_s, val_ap = [], [], [], []
    with torch.no_grad():
        model.eval()
        # report용 각 loss 담는 그릇 필요

        epoch_atomic_loss = 0.0
        epoch_val_loss = 0.0
        epoch_obj_loss = 0.0
        epoch_act_loss = 0.0
        for batch in tqdm(val_dataloader, total=len(val_dataloader), desc='TEST'):
            videos = batch["input"]["vid_feature"].cuda()
            labels = batch["target"]
            # videos = batch[0].cuda() # (B, T, C, H, W)
            # labels = batch[1].cuda() # (B, N_class)
            logits = model(videos) #c2c로 넣어야됨
            # TODO : 아래와 같은 꼴로 계산되어야함 -> 이렇게 나오도록 logits을 design
            # breakpoint()
            val_atomic_loss = loss_function(logits["atomic_prob"], labels["b_target_aaidx"].float().cuda()).cpu().detach().item()
            val_obj_loss = loss_function(logits["object_prob"], labels["b_target_objidx"].cuda()).cpu().detach().item()
            val_act_loss = loss_function(logits["action_prob"], labels["b_target_actidx"].cuda()).cpu().detach().item()
            val_loss = val_atomic_loss + val_obj_loss + val_act_loss

            epoch_atomic_loss += val_atomic_loss
            epoch_obj_loss += val_obj_loss
            epoch_act_loss += val_act_loss
            epoch_val_loss += val_loss
            for idx in range(videos.shape[0]):
                pred_score = logits['atomic_prob'][idx].cpu().detach().numpy() # batch size => 1
                #NOTE -> task에 따라 평가해야하므로 vid_action 이런걸로 바꾸자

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
        "val_atomic_loss" : epoch_atomic_loss,
        "val_obj_loss" : epoch_obj_loss,
        "val_act_loss" : epoch_act_loss,
        "val_total_loss" : epoch_val_loss
    }

    #TODO
    # -> ap를 각 class에 맞게 어떤 label이 어떤 값을 가지는지..
    # "label_name" : 
    label_ap ={}
    for key, val in EDM_MAP["AA_map"].items():
        # key : "sphere_slide", value : 0
        key = "test/" + key
        if val_ap[val] == -1:
            label_ap[key] = 0
        else:
            label_ap[key] = val_ap[val]

    print("==================TEST RESULT======================")
    print(f"mAP : {val_ap[val_ap != -1].mean().item()}")
    print(evaluate_result["mean AP"])
    for key, val in label_ap.items():
        print(f"{key} : {val}")
    print(f"atomic loss : {evaluate_result['val_atomic_loss']}")
    print(f"obj loss : {evaluate_result['val_obj_loss']}")
    print(f"act loss : {evaluate_result['val_act_loss']}")
    print(f"total val loss : {evaluate_result['val_total_loss']}")
    
    if cfg.WANDB.use_wandb:
        wandb_log = {
            "test/mAP" : val_ap[val_ap != -1].mean().item(),
            "test/atomic_loss" : epoch_atomic_loss,
            "test/obj_loss" : epoch_obj_loss,
            "test/act_loss" : epoch_act_loss,
            "test/total_loss" : epoch_val_loss
        }
        wandb_log.update(label_ap)
        wandb.log(wandb_log)




def evaluate_swap(
    cfg,
    model,
    val_dataloader
):
    # val set으로 추가하고 metric return 하도록 
    loss_function = nn.BCELoss()
    y, y_h, y_s, val_ap = [], [], [], []
    with torch.no_grad():
        model.eval()
        # report용 각 loss 담는 그릇 필요

        epoch_atomic_loss = 0.0
        epoch_val_loss = 0.0
        epoch_obj_loss = 0.0
        epoch_act_loss = 0.0
        for batch in tqdm(val_dataloader, total=len(val_dataloader), desc='VALID_SWAP'):
            videos = batch["input"]["vid_feature"].cuda()
            labels = batch["target"]
            # videos = batch[0].cuda() # (B, T, C, H, W)
            # labels = batch[1].cuda() # (B, N_class)
            logits = model(videos) #c2c로 넣어야됨
            # TODO : 아래와 같은 꼴로 계산되어야함 -> 이렇게 나오도록 logits을 design
            # breakpoint()
            val_atomic_loss = loss_function(logits["atomic_prob"], labels["b_target_aaidx"].float().cuda()).cpu().detach().item()
            val_obj_loss = loss_function(logits["object_prob"], labels["b_target_objidx"].cuda()).cpu().detach().item()
            val_act_loss = loss_function(logits["action_prob"], labels["b_target_actidx"].cuda()).cpu().detach().item()
            val_loss = val_atomic_loss + val_obj_loss + val_act_loss

            epoch_atomic_loss += val_atomic_loss
            epoch_obj_loss += val_obj_loss
            epoch_act_loss += val_act_loss
            epoch_val_loss += val_loss
            for idx in range(videos.shape[0]):
                pred_score = logits['atomic_prob'][idx].cpu().detach().numpy() # batch size => 1
                #NOTE -> task에 따라 평가해야하므로 vid_action 이런걸로 바꾸자

                pred_label = (pred_score > 0.5)
                true_label = labels['b_target_aaidx'][idx].cpu().detach().numpy()
                num_classes = labels['b_target_aaidx'][idx].shape[-1]

                y.append(true_label)
                y_h.append(pred_label)
                y_s.append(pred_score)
        
        # breakpoint()
        # b_label = [10, 3, 1, 6, 8]
        # flag = False
        # for each_y in y:
        #     for each_label in b_label:
        #         if each_y[each_label] != 0:
        #             flag= True
        # breakpoint()

        val_ap = compute_multiple_aps(y, y_s)
        epoch_atomic_loss = epoch_atomic_loss / len(val_dataloader)
        epoch_obj_loss = epoch_obj_loss / len(val_dataloader)
        epoch_act_loss = epoch_act_loss / len(val_dataloader)
        epoch_val_loss = epoch_val_loss / len(val_dataloader)


    evaluate_result = {
        "mean AP" : val_ap,
        "val_atomic_loss" : epoch_atomic_loss,
        "val_obj_loss" : epoch_obj_loss,
        "val_act_loss" : epoch_act_loss,
        "val_total_loss" : epoch_val_loss
    }

    #TODO
    # -> ap를 각 class에 맞게 어떤 label이 어떤 값을 가지는지..
    # "label_name" : 
    label_ap ={}
    for key, val in EDM_MAP["AA_map"].items():
        # key : "sphere_slide", value : 0
        key = "val_swap/" + key
        if val_ap[val] == -1:
            label_ap[key] = 0
        else:
            label_ap[key] = val_ap[val]

    print("==================EVAL SWAP RESULT======================")
    print(f"mAP : {val_ap[val_ap != -1].mean().item()}")
    print(evaluate_result["mean AP"])
    for key, val in label_ap.items():
        print(f"{key} : {val}")
    print(f"atomic loss : {evaluate_result['val_atomic_loss']}")
    print(f"obj loss : {evaluate_result['val_obj_loss']}")
    print(f"act loss : {evaluate_result['val_act_loss']}")
    print(f"total val loss : {evaluate_result['val_total_loss']}")
    
    if cfg.WANDB.use_wandb:
        wandb_log = {
            "val_swap/mAP" : val_ap[val_ap != -1].mean().item(),
            "val_swap/atomic_loss" : epoch_atomic_loss,
            "val_swap/obj_loss" : epoch_obj_loss,
            "val_swap/act_loss" : epoch_act_loss,
            "val_swap/total_loss" : epoch_val_loss
        }
        wandb_log.update(label_ap)
        wandb.log(wandb_log)


    # return evaluate_result

def evaluate_swap_test(
    cfg,
    model,
    val_dataloader
):
    # val set으로 추가하고 metric return 하도록 
    loss_function = nn.BCELoss()
    y, y_h, y_s, val_ap = [], [], [], []
    with torch.no_grad():
        model.eval()
        # report용 각 loss 담는 그릇 필요

        epoch_atomic_loss = 0.0
        epoch_val_loss = 0.0
        epoch_obj_loss = 0.0
        epoch_act_loss = 0.0
        for batch in tqdm(val_dataloader, total=len(val_dataloader), desc='VALID'):
            videos = batch["input"]["vid_feature"].cuda()
            labels = batch["target"]
            # videos = batch[0].cuda() # (B, T, C, H, W)
            # labels = batch[1].cuda() # (B, N_class)
            logits = model(videos) #c2c로 넣어야됨
            # TODO : 아래와 같은 꼴로 계산되어야함 -> 이렇게 나오도록 logits을 design
            # breakpoint()
            val_atomic_loss = loss_function(logits["atomic_prob"], labels["b_target_aaidx"].float().cuda()).cpu().detach().item()
            val_obj_loss = loss_function(logits["object_prob"], labels["b_target_objidx"].cuda()).cpu().detach().item()
            val_act_loss = loss_function(logits["action_prob"], labels["b_target_actidx"].cuda()).cpu().detach().item()
            val_loss = val_atomic_loss + val_obj_loss + val_act_loss

            epoch_atomic_loss += val_atomic_loss
            epoch_obj_loss += val_obj_loss
            epoch_act_loss += val_act_loss
            epoch_val_loss += val_loss
            for idx in range(videos.shape[0]):
                pred_score = logits['atomic_prob'][idx].cpu().detach().numpy() # batch size => 1
                #NOTE -> task에 따라 평가해야하므로 vid_action 이런걸로 바꾸자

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
        "val_atomic_loss" : epoch_atomic_loss,
        "val_obj_loss" : epoch_obj_loss,
        "val_act_loss" : epoch_act_loss,
        "val_total_loss" : epoch_val_loss
    }

    #TODO
    # -> ap를 각 class에 맞게 어떤 label이 어떤 값을 가지는지..
    # "label_name" : 
    label_ap ={}
    for key, val in EDM_MAP["AA_map"].items():
        # key : "sphere_slide", value : 0
        key = "test_swap/" + key
        if val_ap[val] == -1:
            label_ap[key] = 0
        else:
            label_ap[key] = val_ap[val]

    print("==================TEST SWAP RESULT======================")
    print(f"mAP : {val_ap[val_ap != -1].mean().item()}")
    print(evaluate_result["mean AP"])
    for key, val in label_ap.items():
        print(f"{key} : {val}")
    print(f"atomic loss : {evaluate_result['val_atomic_loss']}")
    print(f"obj loss : {evaluate_result['val_obj_loss']}")
    print(f"act loss : {evaluate_result['val_act_loss']}")
    print(f"total val loss : {evaluate_result['val_total_loss']}")
    
    if cfg.WANDB.use_wandb:
        wandb_log = {
            "test_swap/mAP" : val_ap[val_ap != -1].mean().item(),
            "test_swap/atomic_loss" : epoch_atomic_loss,
            "test_swap/obj_loss" : epoch_obj_loss,
            "test_swap/act_loss" : epoch_act_loss,
            "test_swap/total_loss" : epoch_val_loss
        }
        wandb_log.update(label_ap)
        wandb.log(wandb_log)


    # return evaluate_result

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
    optimizer,
    lr_scheduler,
    start_epoch,
    train_dataloader,
    val_dataloader,
    test_dataloader,
    val_swap_dataloader,
    test_swap_dataloader
):
    # loss_function = nn.CrossEntropy()
    # loss_function = nn.MultiLabelSoftMarginLoss() # 그냥 class label을 우겨넣으려면 이거 쓰면 됨 나머지 -1 padding 
    loss_function = nn.BCELoss()#multi-one hot label 로 target을 구성하려면 이거 써야함

    # 손실 계산
    # loss = criterion(logits, multi_one_hot_targets)

    # if dist.get_rank() == 0: #NOTE : tensorboard용인듯? # TODO : wandb로 바꾸기
    #     writer = SummaryWriterWrapper(log_dir=cfg.TRAIN.SAVE_DIR)

    for epoch in range(start_epoch, cfg.TRAIN.EPOCHS):
        model = model.train()

        epoch_total_loss = 0.0
        epoch_atomic_loss = 0.0
        epoch_obj_loss = 0.0
        epoch_act_loss = 0.0
        for idx, batch in enumerate(tqdm(train_dataloader, desc=f"Epoch {epoch}")):
            # if idx == 27 or idx == 40 or idx == 26:
            #     breakpoint()
            videos = batch["input"]["vid_feature"].cuda()
            labels = batch["target"]
            # videos = batch[0].cuda() # (B, T, C, H, W)
            # labels = batch[1].cuda() # (B, N_class)
            optimizer.zero_grad()
            logits = model(videos) #c2c로 넣어야됨
            # TODO : 아래와 같은 꼴로 계산되어야함 -> 이렇게 나오도록 logits을 design
            # if has_nan_or_inf(logits["object_prob"]) == True:
            #     breakpoint()
            # try:
            # for key, each_logit in logits.items():
            #     if torch.isnan(each_logit).sum().item() != 0:
            #         raise ValueError("Nan detected")
            # for key, each_label in labels.items():
            #     if is_between_0_and_1(each_label) == False:
            #         raise ValueError("target not in range")
            # if idx == 27 or idx == 40 or idx == 26:
            #     breakpoint()
            atomic_loss = loss_function(logits["atomic_prob"], labels["b_target_aaidx"].float().cuda())
            obj_loss = loss_function(logits["object_prob"], labels["b_target_objidx"].cuda())
            act_loss = loss_function(logits["action_prob"], labels["b_target_actidx"].cuda())

            # if torch.isfinite(atomic_loss) == False or torch.isfinite(obj_loss) == False or torch.isfinite(act_loss) == False:
            #     breakpoint()
            #     print('WARNING: non-finite loss, ending training ')
            #     exit(1)
            # except:
            #     print(logits["object_prob"])
            #     print(labels["b_target_objidx"])
            loss = atomic_loss + obj_loss + act_loss
            loss.backward()
            optimizer.step()
            epoch_total_loss += loss.cpu().detach().item()
            epoch_atomic_loss += atomic_loss.cpu().detach().item()
            epoch_obj_loss += obj_loss.cpu().detach().item()
            epoch_act_loss += act_loss.cpu().detach().item()
        if lr_scheduler != None:
            lr_scheduler.step()

        if cfg.WANDB.use_wandb:
            wandb_log = {
                "train/atomic_loss" : epoch_atomic_loss / len(train_dataloader),
                "train/obj_loss" : epoch_obj_loss / len(train_dataloader),
                "train/act_loss" : epoch_act_loss / len(train_dataloader),
                "train/total_loss" : epoch_total_loss / len(train_dataloader),
                "train/lr_scratch" : optimizer.param_groups[0]["lr"],
                "train/lr_ve" : optimizer.param_groups[1]["lr"]
            }
            wandb.log(wandb_log)

        if (epoch + 1) % cfg.TRAIN.EVAL_FREQ == 0:
            evaluate(cfg, model, val_dataloader) # none이면 eval 안하도록 -> 나중에 tuning용
            evaluate_test(cfg, model, test_dataloader) # none이면 eval 안하도록 -> 나중에 tuning용
            if "CG" in cfg.DATA.task:
                evaluate_swap(cfg, model, val_swap_dataloader)
                evaluate_swap_test(cfg, model, test_swap_dataloader)


        # if (epoch + 1) % cfg.TRAIN.CKPT_FREQ == 0:
        #     save_checkpoint(cfg, model, optimizer, lr_scheduler, epoch, filename=None) # filename 지정안하면 epoch으로 사용

        # best metric에 따른 logging 추가


def main():
    # initialize config
    cfg = init_config()

    # ddp setting
    dist.init_process_group("nccl")
    rank = dist.get_rank() % torch.cuda.device_count()
    torch.cuda.set_device(rank)
    setup_for_distributed(rank == 0)

    if cfg.WANDB.use_wandb:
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

    # breakpoint()
    # initialized dataloader
    train_dataloader, val_dataloader, test_dataloader, val_swap_dataloader, test_swap_dataloader = init_dataloader(cfg)

    # train loop
    train(
        cfg=cfg,
        model=model,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        start_epoch=start_epoch,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        test_dataloader=test_dataloader,
        val_swap_dataloader=val_swap_dataloader,
        test_swap_dataloader=test_swap_dataloader
    )


if __name__ == "__main__":
    main()