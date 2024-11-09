"""
    clip level 의 GT 만들기 

    구조

    "/data/CATER/c2c_cater/target/clip_level_gt.npy"

    clip_name : {
            "object" : [1, 3, 4] 
            "action" : [2, 5]
            "temporal_relation" : [0, 2]
            "aa_label" : (one-hot) [1, 0, 0, 0, 1, 1, ...]  -> (14,)
            "composite_label" : (one-hot) [1, 0, 0, ...] -> (301,)
    }

    - aa_label로부터 어떤 object, 어떤 action이 있는지 알 수 있음 (mapping필요)
    - composite_label로부터도 어떤 temporal_relation이 있는지 알 수 있음
"""
import os
import numpy as np 
# import tqdm
# from tqdm import tqdm


# def create_vid_level_gt(video_path, aa_label_gt, composite_label_gt, mapping_path, save_path):
#     # get_each_gt info
#     aa_label = np.load(aa_label_gt, allow_pickle=True).item()
#     composite_label = np.load(composite_label_gt, allow_pickle=True).item()
#     mapping = np.load(mapping_path, allow_pickle=True).item()

#     obj_map = mapping["obj_map"] # string -> index
#     act_map = mapping["act_map"] # string -> index
#     temporal_map = mapping["TR_map"]
#     reverse_act_map = {} # aa index -> string
#     for key, val in mapping["AA_map"].items():
#         reverse_act_map[val] = key
#     reverse_composite_map = {} #composite index -> string
#     for key, val in mapping["CA_map"].items():
#         reverse_composite_map[val] = key

#     save_name = os.path.join(save_path, "vid_level_gt.npy")

#     result = {}
#     # breakpoint()

#     # get all 5500 video name
#     vid_names = [vid.split(".avi")[0] for vid in os.listdir(video_path)]

#     assert len(vid_names) == 5500

#     for vid_name in vid_names:
#         result[vid_name] = {}
#         # aa , composite 그대로 넣기
#         result[vid_name]["aa_label"] = aa_label[vid_name]
#         result[vid_name]["composite_label"] = composite_label[vid_name]

#         # aa_label로부터 object, action 찾기
#         obj_set, act_set = set(), set()
#         obj_idx, act_idx = list(), list()
#         # aa_label(one-hot) 중 1인 index 찾기
#         aa_indices = np.where(aa_label[vid_name] == 1)[0]
#         # index -> string 찾은다음 "_" 기준으로 obj_action 나눠서 set에 넣기
#         # pick_place 예외 주의
#         for each_index in aa_indices:
#             each_index = int(each_index)
#             string_aa = reverse_act_map[each_index]
#             sliced = string_aa.split("_")
#             if len(sliced) == 3:
#                 obj_set.add(sliced[0])
#                 act_set.add("pick_place")
#             else:
#                 obj_set.add(sliced[0])
#                 act_set.add(sliced[-1])
#         for each_obj in obj_set:
#             obj_idx.append(obj_map[each_obj])
#         for each_act in act_set:
#             act_idx.append(act_map[each_act])
#         result[vid_name]["object"] = obj_idx
#         result[vid_name]["action"] = act_idx

#         #get temporal info
#         # composite label -> string label에서 during, before, after 있는지 찾고 있는걸 넣는걸로..
#         temporal_set = set()
#         composite_indices = np.where(composite_label[vid_name] == 1)[0]
#         temporal_members = ["before", "during", "after"]
#         for each_index in composite_indices:
#             each_index = int(each_index)
#             string_composite = reverse_composite_map[each_index]
#             for each_temporal in temporal_members:
#                 if each_temporal in string_composite:
#                     temporal_idx = temporal_map[each_temporal]
#                     temporal_set.add(temporal_idx)
#         result[vid_name]["temporal_relation"] = list(temporal_set)


#     np.save(save_name, result, allow_pickle=True)


#     return




def clip_level_gt():
    # object, action -> 아래 두 개로 set때리면 됨
    # /data/CATER/legacy/max2action/preprocessed/target/clip2objtgt.npy
    # /data/CATER/legacy/max2action/preprocessed/target/clip2acttgt.npy

    # aa, composite
    # -> /data/CATER/legacy/max2action/preprocessed/target/clip2aatgt.npy 
    # -> /data/CATER/legacy/max2action/preprocessed/target/clip2catgt.npy

    # split 필요
    # /data/CATER/legacy/max2action/preprocessed/splits/cg_swap_atomic (train, val, test, val_swap, test_swap)
    # -> clip level 학습이 잘 되는지 확인하기 위함임..
    # 따라서 그냥 val 과 val_swap 둘 다 필요함
    # /data/CATER/legacy/max2action/preprocessed/splits/cg_swap (train, val_swap, test_swap)
    
    # 우선, train, val, test, val_swap, test_swap 다 넣어보고 , set 개수 파악해보기
    
    # cg_swap_atomic은 composite label 이 없을 수 있음. 

    # 1. cg_swap_atomic 아래 clip에 대해 clip2aatgt 가 잇는지 찾아보기

    """
        clip level 의 GT 만들기 

        구조

        "/data/CATER/c2c_cater/target/clip_level_gt.npy"

        clip_name : {
                "object" : [1, 3, 4] 
                "action" : [2, 5]
                "aa_label" : (one-hot) [1, 0, 0, 0, 1, 1, ...]  -> (14,)
        }

        - aa_label로부터 어떤 object, 어떤 action이 있는지 알 수 있음 (mapping필요)
        - composite_label로부터도 어떤 temporal_relation이 있는지 알 수 있음
    """
    mapping = np.load("/data/CATER/legacy/max2action/preprocessed/mapping/composite_mappings.npy", allow_pickle=True).item()
    obj_map = mapping["obj_map"] # string -> index
    act_map = mapping["act_map"] # string -> index
    reverse_act_map = {} # aa index -> string
    for key, val in mapping["AA_map"].items():
        reverse_act_map[val] = key

    split = ["train","val", "test", "val_swap", "test_swap"]
    atomic_base = "/data/CATER/legacy/max2action/preprocessed/splits/cg_swap_atomic"
    clip_set = set()
    for each_split in split:
        split_path = os.path.join(atomic_base, each_split, each_split+'_split.txt')
    
        with open(split_path, "r") as f:
            clip_list = [line.strip() for line in f]
        
        for each_clip in clip_list:
            clip_set.add(each_clip)

    # total len of clip_set : 7921
    clip2aatgt = np.load("/data/CATER/legacy/max2action/preprocessed/target/clip2aatgt.npy", allow_pickle=True).item() #len : 7921
    # clip2catgt = np.load("/data/CATER/legacy/max2action/preprocessed/target/clip2catgt.npy", allow_pickle=True).item() #len : 73862

    # 일단은 train / val_swap / test_swap 에 대해서만.. 
    # TR 때문에 task1 cg / task2 cg 따로따로 만들어야함
    result = {}
    for each_clip in clip_set:
        result[each_clip] = {}
        # aa , composite 그대로 넣기
        result[each_clip]["aa_label"] = clip2aatgt[each_clip]

        # aa_label로부터 object, action 찾기
        obj_set, act_set = set(), set()
        obj_idx, act_idx = list(), list()
        # aa_label(one-hot) 중 1인 index 찾기
        aa_indices = np.where(clip2aatgt[each_clip] == 1)[0]
        # index -> string 찾은다음 "_" 기준으로 obj_action 나눠서 set에 넣기
        # pick_place 예외 주의
        for each_index in aa_indices:
            each_index = int(each_index)
            string_aa = reverse_act_map[each_index]
            sliced = string_aa.split("_")
            if len(sliced) == 3:
                obj_set.add(sliced[0])
                act_set.add("pick_place")
            else:
                obj_set.add(sliced[0])
                act_set.add(sliced[-1])
        for each_obj in obj_set:
            obj_idx.append(obj_map[each_obj])
        for each_act in act_set:
            act_idx.append(act_map[each_act])
        result[each_clip]["object"] = obj_idx
        result[each_clip]["action"] = act_idx

    
    np.save("/data/CATER/c2c_cater/target/task1_cg.npy", result, allow_pickle=True)

    breakpoint()
    return


if __name__ == "__main__":
    # save_path = "/data/CATER/c2c_cater/target"
    # video_path = "/data/CATER/legacy/max2action/videos"
    # aa_label_gt = "/data/CATER/deploy/cater/preproc/target/task1.npy"
    # composite_label_gt = "/data/CATER/deploy/cater/preproc/target/task2.npy"

    # mapping_path = "/data/CATER/legacy/max2action/preprocessed/mapping/composite_mappings.npy"

    # /data/CATER/legacy/max2action/preprocessed/target/clip2aatgt.npy
    

    # create_vid_level_gt(video_path, aa_label_gt, composite_label_gt, mapping_path, save_path)
    clip_level_gt()