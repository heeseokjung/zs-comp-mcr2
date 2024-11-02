import os
import ndjson
import decord
import torch
import numpy as np
from torchvision import transforms
from torch.utils.data import Dataset


class CaterDatset(Dataset):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.transform = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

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
    
    def load_video(self, vid):
        path = os.path.join(self.cfg.data.path, "videos", f"{vid}.avi")
        vr = decord.VideoReader(path, width=self.cfg.data.img_size, height=self.cfg.data.img_size)
        indices = self.sample_frame_indices(
            clip_len=self.cfg.data.total_frames,
            frame_sample_rate=self.cfg.data.sample_rate,
            seg_len=len(vr),
        )

        video = vr.get_batch(indices).asnumpy()
        video = torch.from_numpy(video).float() / 255. # T x H x W x C / 0 ~ 1
        video = video.permute(0, 3, 1, 2) # T x C x H x W
        video = self.transform(video)

        return video
    
    def process_labels(self, indices): 
        labels = torch.zeros(self.cfg.data.num_class)
        labels[indices] = 1.
        
        return labels


class CaterTrainDataset(CaterDatset):
    def __init__(self, cfg):
        super().__init__(cfg)

        with open(
            os.path.join(
                cfg.data.path,
                "preprocessed",
                cfg.task,
                f"{cfg.train.split}.ndjson"
            ), "r"
        ) as f:
            self.anno = ndjson.load(f)

    def __len__(self):
        return len(self.anno)
    
    def __getitem__(self, idx):
        vid = self.anno[idx]["video_id"]
        labels = self.process_labels(self.anno[idx]["labels"])
        video = self.load_video(vid)

        return {
            "vid": vid,
            "labels": labels,
            "video": video,
        }


class CaterEvalDataset(CaterDatset):
    def __init__(self, cfg):
        super().__init__(cfg)

        with open(
            os.path.join(
                cfg.data.path,
                "preprocessed",
                cfg.task,
                f"{cfg.eval.split}.ndjson"
            ), "r"
        ) as f:
            self.anno = ndjson.load(f)

    def __len__(self):
        return len(self.anno)
    
    def __getitem__(self, idx):
        vid = self.anno[idx]["video_id"]
        labels = self.process_labels(self.anno[idx]["labels"])
        video = self.load_video(vid)

        return {
            "vid": vid,
            "labels": labels,
            "video": video,
        }