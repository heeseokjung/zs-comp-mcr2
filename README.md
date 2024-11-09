# CATER CG Apply


- 원본 비디오 위치 : /data/CATER/legacy/max2action/videos (avi format) -> 5500개
- validation 성능 metric code (io check)
- SPLIT
    - CATER task 1, 2
        - /data/CATER/legacy/max2action/preprocessed/splits/atomic (train, val, test) -> (train 3079, val_swap : 770, test_swap : 1651)
        - /data/CATER/legacy/max2action/preprocessed/splits/composite (train, val, test) -> (train 3079, val_swap : 770, test_swap : 1651)
    - CATER CG task 1, 2
        - task1 : /data/CATER/legacy/max2action/preprocessed/splits/cg_swap_atomic (train, val, test, val_swap, test_swap) -> val_swap, test_swap사용 (train 3079, val_swap : 770, test_swap : 1651)
        - task2 : /data/CATER/legacy/max2action/preprocessed/splits/cg_swap (train, val, test, val_swap, test_swap) -> val_swap, test_swap 사용 (train 3079, val_swap : 770, test_swap : 1651)


#### 비디오에 어떤 label 이 들어있는지.., label x가 실제로 어떤 것을 나타내는지 mapping
- Mapping
    - /data/CATER/legacy/max2action/preprocessed/mapping/composite_mappings.npy
        - load : np.load(path, allow_pickle=True).item()
        - key : dict_keys(['obj_map', 'act_map', 'TR_map', 'AA_map', 'CA_map', 'obj_act_to_aaidx_lookup', 'aa_aa_tr_to_caidx_lookup'])
            - obj, act은 0번은 None임. obj, act각각의 label이 합쳐져서 AA 뭐가 되는지가 obj_act_to_aaidx_lookup임

- answer label
    - common
        - object <-> label mapping
            - /data/CATER/legacy/max2action/preprocessed/target/obj_target.json (string -> int label)
        - symbolic obj (어떤 비디오에 어떤 object가 등장하는지) -> cg도 동일함 (비디오에서 occlusion없기에)
            - 
    - CATER task 1, 2

    - CATER CG task 1, 2
        - task1 : /data/CATER/legacy/max2action/preprocessed/target/clip2aatgt.npy (clip이 key, value는 (14,) array)
        - task2 : /data/CATER/legacy/max2action/preprocessed/target/clip2catgt.npy
        - vid당 object, action 은 없고, unique object이 어떻게 등장하는지는 나옴. 따라서 aa label -> 찢어서 어떤 object , action 등장하는지 파악하기




- misc
    - target/symbolic_obj, symbolic_motion?

    필요한 것 ) 각 vid마다 obj, motion, aa, composite label 뭐뭐인지?

    - obj_act to AA idx
    - 
    

#### TODOLIST
- gt label argument에 붙혀서 올리기
- mapping argument 에 붙혀서 올리기
- verb, object linear head 붙히기
- 그걸로 aaindex 맞추는 것 붙히기

