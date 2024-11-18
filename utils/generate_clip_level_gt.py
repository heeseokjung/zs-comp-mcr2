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






def clip_level_gt_task2():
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
    atomic_base = "/data/CATER/legacy/max2action/preprocessed/splits/cg_swap"
    clip_set = set()
    for each_split in split:
        split_path = os.path.join(atomic_base, each_split, each_split+'_split.txt')
    
        with open(split_path, "r") as f:
            clip_list = [line.strip() for line in f]
        
        for each_clip in clip_list:
            clip_set.add(each_clip)

    # total len of clip_set : 7921
    clip2aatgt = np.load("/data/CATER/legacy/max2action/preprocessed/target/clip2aatgt.npy", allow_pickle=True).item() #len : 7921
    clip2catgt = np.load("/data/CATER/legacy/max2action/preprocessed/target/clip2catgt.npy", allow_pickle=True).item() #len : 73862
    # clip2catgt = np.load("/data/CATER/legacy/max2action/preprocessed/target")
    # breakpoint()
    # 일단은 train / val_swap / test_swap 에 대해서만.. 
    # TR 때문에 task1 cg / task2 cg 따로따로 만들어야함
    result = {}
    for each_clip in clip_set:
        result[each_clip] = {}
        # aa , composite 그대로 넣기
        result[each_clip]["aa_label"] = clip2aatgt[each_clip]
        result[each_clip]["ca_label"] = clip2catgt[each_clip]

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

    
    np.save("/data/CATER/c2c_cater/target/task2_cg.npy", result, allow_pickle=True)

    breakpoint()
    return



def clip_level_gt_task2_real():
    """
        clip level 의 GT 만들기 

        구조

        "/data/CATER/c2c_cater/target/clip_level_gt.npy"

        clip_name : {
                "object" : [1, 3, 4] 
                "action" : [2, 5]
                "aa_label" : (one-hot) [1, 0, 0, 0, 1, 1, ...]  -> (14,)
                "ca_label" : (one-hot) [1,0,1,...] -> (301,)
                "not_exist_label" : (one-hot) [0,1,0, ...] -> (301,) (ca_label의 반대)
                "TR_label" : (binary) (14, 14, 3) 
        }

        - 기타 : [14, 14, 3] 을 flatten했을 때, 어떤 값을 어디로 가져와야할지 즉, length 301의 list A
          => A[0] : [a, b, c] -> [14, 14, 3] 의 각 해당 index logit을 가져올 예정
    """
    # 1. task2 모든 clip에 대해 CA 가 있어야 함
    # 2. task 2 모든 clip에 대해 aa가 있어야 함 (0 에서 13까지의 label도 가능) -> 이걸로 object act idx 만듬
    # 3. task2 모든 clip에 대한 aa_aa_to_ca
    # 4. 모든 clip에 대한 aa_aa_2_tr [14, 14, 3] 
        # aa_aa_to_ca 가 나오면
        # [14, 14, 3] 의 값이 0인 matrix를 만든다음
        # 예를 들어 sphere_slide before sphere_slide -> 1, 1 , 0
    all_clip_info = np.load("/data/CATER/c2c_cater/clip_info/clip_data_sorted.npy", allow_pickle=True).item()
    mapping = np.load("/data/CATER/legacy/max2action/preprocessed/mapping/composite_mappings.npy", allow_pickle=True).item()
    obj_map = mapping["obj_map"] # string -> index
    act_map = mapping["act_map"] # string -> index
    reverse_AA_map = {} # aa index -> string
    for key, val in mapping["AA_map"].items(): #int -> string
        reverse_AA_map[val] = key

    reverse_CA_map = {}
    for key, val in mapping["CA_map"].items(): #int -> string
        reverse_CA_map[val] = key

    aa_aa_tr_to_caidx_lookup = mapping["aa_aa_tr_to_caidx_lookup"] #(15, 15, 3)

    split = ["train","val", "test", "val_swap", "test_swap"]
    atomic_base = "/data/CATER/legacy/max2action/preprocessed/splits/cg_swap"
    clip_set = set()
    for each_split in split:
        split_path = os.path.join(atomic_base, each_split, each_split+'_split.txt')
    
        with open(split_path, "r") as f:
            clip_list = [line.strip() for line in f]
        
        for each_clip in clip_list:
            clip_set.add(each_clip)
    # total len of clip_set : 7921
    # all_clip_info["CATER_new_000206__74__167__11__11__106"]["contained_composite_action_dur"] -> duration안에 존재하는 composite action의 시작과 끝 duration
    # all_clip_info["CATER_new_000206__74__167__11__11__106"]["contained_temporal_relation"] -> 위의 composite action의 시간관계

    result = {}
    for each_clip in clip_set:
        result[each_clip] = {}
        # aa , composite 그대로 넣기
        # aa build
        aa_target, ca_target = np.zeros(14), np.zeros(301)
        for each_aa_label in all_clip_info[each_clip]["contained_atomic_action"]:
            aa_target[int(each_aa_label)] = 1
        for each_ca_label in all_clip_info[each_clip]["contained_composite_action"]:
            ca_target[int(each_ca_label)] = 1
        result[each_clip]["aa_label"] = aa_target
        result[each_clip]["ca_label"] = ca_target
        result[each_clip]["not_exist_label"] = 1-ca_target
        
        # aa_label로부터 object, action 찾기
        obj_set, act_set = set(), set()
        obj_idx, act_idx = list(), list()
        # aa_label(one-hot) 중 1인 index 찾기
        aa_indices = np.where(aa_target)[0]
        # index -> string 찾은다음 "_" 기준으로 obj_action 나눠서 set에 넣기
        # pick_place 예외 주의
        for each_index in aa_indices:
            each_index = int(each_index)
            string_aa = reverse_AA_map[each_index]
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


        # generate TR target
        TR_target = np.zeros((14, 14, 3))
        for x in range(TR_target.shape[0]):
            for y in range(TR_target.shape[1]):
                for z in range(TR_target.shape[2]):
                    if aa_aa_tr_to_caidx_lookup[x][y][z].item() in all_clip_info[each_clip]["contained_composite_action"]:
                        TR_target[x][y][z] = 1
        
        result[each_clip]["TR_label"] = TR_target

    breakpoint()
    # 어떤 index를 조합해야 CA가 되는지... 0부터 300 까지 index를 찾기
    # (14, 14, 3)에서 (301) 로 만들기 위함
    # sphere_slide_before_sphere_slide 은 의미상 sphere_slide_after_sphere_slide와 같기에
    # {
    #    0 : [[0, 0, 0], [0, 1, 0] ..] 이런식으로 key는 CA label, value는 (14, 14, 3)의 index에 해당하는 nested list로 구성. -> logit을 평균내서 구성하자
    # }
    value_index_pairs = []
    for a in range(aa_aa_tr_to_caidx_lookup.shape[0]):
        for b in range(aa_aa_tr_to_caidx_lookup.shape[1]):
            for c in range(aa_aa_tr_to_caidx_lookup.shape[2]):
                value = aa_aa_tr_to_caidx_lookup[a][b][c].item()
                if value != -1:
                    value_index_pairs.append((value, [a, b, c]))


    task2_indexing = {}
    for each_pair in value_index_pairs:
        value, index_list = each_pair
        if value in task2_indexing.keys():
            task2_indexing[value].append(index_list)
        else:
            task2_indexing[value] = [index_list]

    
    # => 301이 아니라 588이 나옴. 중복 때문인듯?
    breakpoint()
    np.save("/data/CATER/c2c_cater/mapping/cg_task2_aa_aa_tr_ca_index.npy", task2_indexing, allow_pickle=True)
    np.save("/data/CATER/c2c_cater/target/task2_cg.npy", result, allow_pickle=True)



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
    # clip_level_gt_task2()
    clip_level_gt_task2_real()





    # 1. task2 모든 clip에 대해 CA 가 있어야 함
    # 2. task 2 모든 clip에 대해 aa가 있어야 함 (0 에서 13까지의 label도 가능) -> 이걸로 object act idx 만듬
    # 3. task2 모든 clip에 대한 aa_aa_to_ca
    # 4. 모든 clip에 대한 aa_aa_2_tr [14, 14, 3] 
        # aa_aa_to_ca 가 나오면
        # [14, 14, 3] 의 값이 0인 matrix를 만든다음
        # 예를 들어 sphere_slide before sphere_slide -> 1, 1 , 0