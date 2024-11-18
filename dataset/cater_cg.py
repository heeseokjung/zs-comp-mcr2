import os
import ndjson
import decord
import torch
import numpy as np
from torchvision import transforms
from torch.utils.data import Dataset


class CaterCG1Dataset(Dataset):
    def __init__(self, cfg,phase, split, vid_path, task, frames_duration):
        super().__init__()

        self.cfg = cfg
        self.split = split
        self.vid_path=vid_path
        self.task=task
        self.frames_duration=frames_duration
        self.transform = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        self.clip_list = self.get_clip_list()
        self.target_info = self.get_target_info()
        breakpoint()

    def get_target_info(self):
        """
            target 정보
        """
        return np.load(self.cfg.DATA.target, allow_pickle=True).item()

    def get_clip_list(self):
        """
        Split txt 에 기반해서 읽어올 vid list 의 path를 담은 list를 return
        """
        except_vid_list = ['CATER_new_006531', 'CATER_new_006532', 'CATER_new_006536', 'CATER_new_000075', 'CATER_new_004798', 'CATER_new_004820', 'CATER_new_000385', 'CATER_new_004803']
        with open(self.split, "r") as f:
            clip_list = [line.strip() for line in f if line.strip().split("__")[0] not in except_vid_list]
        return clip_list

    def sample_frame_indices(self, clip_len, frame_sample_rate, seg_len): # from Hugging Face (ViViT)
        '''
        Sample a given number of frame indices from the video.
        Args:
            clip_len (`int`): Total number of frames to sample.
            frame_sample_rate (`int`): Sample every n-th frame.
            seg_len (`int`): Maximum allowed index of sample's last frame.
        Returns:
            indices (`List[int]`): List of sampled frame indices
        '''

        converted_len = int(clip_len * frame_sample_rate)
        end_idx = np.random.randint(converted_len, seg_len)
        start_idx = end_idx - converted_len
        indices = np.linspace(start_idx, end_idx, num=clip_len)
        indices = np.clip(indices, start_idx, end_idx - 1).astype(np.int64)

        return indices
    
    def load_clip(self, clip):
        vid = clip.split("__")[0]
        path = os.path.join(self.vid_path, f"{vid}.avi")
        # vr = decord.VideoReader(path, width=self.cfg.data.img_size, height=self.cfg.data.img_size)
        start_frame, end_frame = int(clip.split("__")[1]), int(clip.split("__")[2])

        vr = decord.VideoReader(path, width=224, height=224)
        # indices = self.sample_frame_indices(
        #     # clip_len=self.cfg.data.total_frames,
        #     clip_len = self.frames_duration,
        #     frame_sample_rate=self.cfg.DATA.SAMPLE_RATE,
        #     seg_len=len(vr),
        # )
        # 총 프레임 수
        num_frames = end_frame-start_frame+1  # 301 프레임
        indices = np.linspace(start_frame, end_frame, 8, dtype=int)

        frames = vr.get_batch(indices)  # (8, 3, H, W)
        clip = vr.get_batch(indices).asnumpy()
        clip = torch.from_numpy(clip).float() / 255. # T x H x W x C / 0 ~ 1
        clip = clip.permute(0, 3, 1, 2) # T x C x H x W
        # clip = clip.permute(3, 0, 1, 2) # C, T, H, W
        clip = self.transform(clip)
        # clip = clip.permute(1, 0, 2, 3)

        return clip
    
    def process_labels(self, indices): 
        labels = torch.zeros(self.cfg.data.num_class)
        labels[indices] = 1.
        
        return labels

    def get_aa_target(self, clip):
        
        return self.target_info[clip]["aa_label"]

    def get_obj_target(self, clip):
        return self.target_info[clip]["object"]

    def get_act_target(self, clip):
        return self.target_info[clip]["action"]


    def __len__(self):
        # 총 사용할 비디오 list
        return len(self.clip_list)

    def __getitem__(self, idx):
        # load + sample + transform된 비디오 텐서
        # object, action, aa idx gt target NOTE : mapping이 여기서 필요한가? 아니라면 모델단으로..
        clip = self.clip_list[idx]
        vid_feature = self.load_clip(clip) # T x C x H x W

        clip_level_target_aaidx = self.get_aa_target(clip) #onehot
        clip_level_target_objidx = self.get_obj_target(clip)
        clip_level_target_actidx = self.get_act_target(clip)

        result = {
            "vid_feature" : vid_feature, #torch.Tensor of size : ?
            "vid_level_target_aaidx" : torch.tensor(clip_level_target_aaidx), # tensor (14,)
            "vid_level_target_objidx" : [label-1 for label in clip_level_target_objidx], #NOTE : obj mapping상 0번은 None이기 때문에 obj가 5개인데 label이 5까지 있음 -> 이런경우 막기 위함
            "vid_level_target_actidx" : [label-1 for label in clip_level_target_actidx], #NOTE : act mapping상 0번은 None이기 때문에 act가 4개인데 label이 4까지 있음 -> 막기 위해.. 
        }
        return result

    def cater_collate_fn(self, batch):

        num_obj_classes = 5
        num_act_classes = 4 
        #TODO -> 이거 getitem level에서 넣도록 바꿔야함 (급하니까 우선..)
        b_vid_feature = []
        b_target_aaidx = []

        b_target_objidx = torch.zeros(len(batch), num_obj_classes) #multi_one_hot target
        b_target_actidx = torch.zeros(len(batch), num_act_classes)

        for idx, each_batch in enumerate(batch):
            b_vid_feature.append(each_batch["vid_feature"])
            b_target_aaidx.append(each_batch["vid_level_target_aaidx"])

            for each_obj_label in each_batch["vid_level_target_objidx"]: #one-hot으로 만드는.. 근데 multi-margin loss은 one-hot필요없고 걍 class label 만있으면 되지않나
                b_target_objidx[idx, each_obj_label] = 1
            for each_act_label in each_batch["vid_level_target_actidx"]:
                b_target_actidx[idx, each_act_label] = 1

        b_vid_feature = torch.stack(b_vid_feature, dim=0) # [B, T, C, H, W]
        b_target_aaidx = torch.stack(b_target_aaidx, dim=0) 

        b_result = {
            "input" : {
                "vid_feature" : b_vid_feature, #[B, T, C, H, W]
            },
            "target" : {
                "b_target_aaidx" : b_target_aaidx, #[B, 14]
                "b_target_objidx" : b_target_objidx, #[B, 5]
                "b_target_actidx" : b_target_actidx, #[B, 4]
            }
        }
        return b_result

# class CaterTrainDataset(CaterDatset):
#     def __init__(self, cfg):
#         super().__init__(cfg)

#         with open(
#             os.path.join(
#                 cfg.data.path,
#                 "preprocessed",
#                 cfg.task,
#                 f"{cfg.train.split}.ndjson"
#             ), "r"
#         ) as f:
#             self.anno = ndjson.load(f)

#     def __len__(self):
#         return len(self.anno)
    
#     def __getitem__(self, idx):
#         vid = self.anno[idx]["video_id"]
#         labels = self.process_labels(self.anno[idx]["labels"])
#         video = self.load_video(vid)

#         return {
#             "vid": vid,
#             "labels": labels,
#             "video": video,
#         }


# class CaterEvalDataset(CaterDatset):
#     def __init__(self, cfg):
#         super().__init__(cfg)

#         with open(
#             os.path.join(
#                 cfg.data.path,
#                 "preprocessed",
#                 cfg.task,
#                 f"{cfg.eval.split}.ndjson"
#             ), "r"
#         ) as f:
#             self.anno = ndjson.load(f)

#     def __len__(self):
#         return len(self.anno)
    
#     def __getitem__(self, idx):
#         vid = self.anno[idx]["video_id"]
#         labels = self.process_labels(self.anno[idx]["labels"])
#         video = self.load_video(vid)

#         return {
#             "vid": vid,
#             "labels": labels,
#             "video": video,
#         }