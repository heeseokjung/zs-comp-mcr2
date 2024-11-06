import os

import torch
import torch.nn as nn
import torch.distributed as dist
from tqdm import tqdm

from utils.main_utils import *
from utils.logging import SummaryWriterWrapper
from utils.metric import compute_multiple_aps, sigmoid


def evaluate(
    cfg,
    model,
    val_dataloader,
    test_dataloader=None,
):
    # val set으로 추가하고 metric return 하도록 
    loss_function = nn.BCEWithLogitsLoss()
    y, y_h, y_s, val_ap = [], [], [], []
    with torch.no_grad():
        model.eval()
        # report용 각 loss 담는 그릇 필요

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
            val_atomic_loss = loss_function(logits["atomic_logit"], labels["b_target_aaidx"].cuda()).cpu().detach().item()
            val_obj_loss = loss_function(logits["object_logit"], labels["b_target_objidx"].cuda()).cpu().detach().item()
            val_act_loss = loss_function(logits["action_logit"], labels["b_target_actidx"].cuda()).cpu().detach().item()
            val_loss = val_atomic_loss + val_obj_loss + val_act_loss

            epoch_obj_loss += val_obj_loss
            epoch_act_loss += val_act_loss
            epoch_val_loss += val_loss
            for idx in range(videos.shape[0]):
                pred_score = sigmoid(logits['atomic_logit'][idx].cpu().detach().numpy())  # batch size => 1
                #NOTE -> task에 따라 평가해야하므로 vid_action 이런걸로 바꾸자

                pred_label = (pred_score > 0.5)
                true_label = labels['b_target_aaidx'][idx].cpu().detach().numpy()
                num_classes = labels['b_target_aaidx'][idx].shape[-1]

                y.append(true_label)
                y_h.append(pred_label)
                y_s.append(pred_score)
        
        val_ap = compute_multiple_aps(y, y_s)
        epoch_obj_loss = epoch_obj_loss / len(val_dataloader)
        epoch_act_loss = epoch_act_loss / len(val_dataloader)
        epoch_val_loss = epoch_val_loss / len(val_dataloader)


    evaluate_result = {
        "mean AP" : val_ap,
        "val_obj_loss" : epoch_obj_loss,
        "val_act_loss" : epoch_act_loss,
        "val_total_loss" : epoch_val_loss
    }
    print("==================EVAL RESULT======================")
    print("mAP")
    print(evaluate_result["mean AP"])
    print(f"obj loss : {evaluate_result["val_obj_loss"]}")
    print(f"act loss : {evaluate_result["val_act_loss"]}")
    print(f"total val loss : {evaluate_result["val_total_loss"]}")



    # return evaluate_result




def train(
    cfg,
    model,
    optimizer,
    lr_scheduler,
    start_epoch,
    train_dataloader,
    val_dataloader,
    test_dataloader,
):
    # loss_function = nn.CrossEntropy()
    # loss_function = nn.MultiLabelSoftMarginLoss() # 그냥 class label을 우겨넣으려면 이거 쓰면 됨 나머지 -1 padding 
    loss_function = nn.BCEWithLogitsLoss() #multi-one hot label 로 target을 구성하려면 이거 써야함

    # 손실 계산
    # loss = criterion(logits, multi_one_hot_targets)

    # if dist.get_rank() == 0: #NOTE : tensorboard용인듯? # TODO : wandb로 바꾸기
    #     writer = SummaryWriterWrapper(log_dir=cfg.TRAIN.SAVE_DIR)

    for epoch in range(start_epoch, cfg.TRAIN.EPOCHS):
        model = model.train()
        for batch in tqdm(train_dataloader, desc=f"Epoch {epoch}"):
            videos = batch["input"]["vid_feature"].cuda()
            labels = batch["target"]
            # videos = batch[0].cuda() # (B, T, C, H, W)
            # labels = batch[1].cuda() # (B, N_class)
            optimizer.zero_grad()
            logits = model(videos) #c2c로 넣어야됨
            # TODO : 아래와 같은 꼴로 계산되어야함 -> 이렇게 나오도록 logits을 design
            # breakpoint()
            atomic_loss = loss_function(logits["atomic_logit"], labels["b_target_aaidx"].cuda())
            obj_loss = loss_function(logits["object_logit"], labels["b_target_objidx"].cuda())
            act_loss = loss_function(logits["action_logit"], labels["b_target_actidx"].cuda())
            loss = atomic_loss + obj_loss + act_loss
            loss.backward()
            optimizer.step()
            if lr_scheduler != None:
                lr_scheduler.step()
            # lr_scheduler.step()

        if (epoch + 1) % cfg.TRAIN.EVAL_FREQ == 0:
            evaluate(cfg, model, val_dataloader, test_dataloader=None) # none이면 eval 안하도록 -> 나중에 tuning용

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

    # set random seed
    if hasattr(cfg, "SEED"):
        set_random_seed(cfg.seed, rank)

    # initialize model
    cfg, model, optimizer, scheduler, start_epoch = init_model(cfg)

    # breakpoint()
    # initialized dataloader
    train_dataloader, val_dataloader, test_dataloader = init_dataloader(cfg)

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
    )


if __name__ == "__main__":
    main()