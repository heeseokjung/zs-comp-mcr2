# CATER CG experiment

1. Download video from CATER dataest (max2action, #num of video : 5500)
   - https://github.com/rohitgirdhar/CATER/blob/master/generate/README.md -> max2action videos.zip

2. Modify configs/CATER-Task1/exp20.yaml
     vid_path: "/data/CATER/legacy/max2action/videos" => downloaded path
    => to saved video path 
    - you can add wandb to config yaml file

3. run ./scripts/train_cg1.sh

