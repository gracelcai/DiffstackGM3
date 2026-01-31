#!/bin/bash
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=gamma-huge-long
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32 
#SBATCH --time=1-23:00:00

module load Python3/3.9.16 cuda/12.8.1
source /nfshomes/glcai/diffstack/diffstack-env/bin/activate

# python3 -m torch.distributed.run --nproc_per_node=1 ./diffstack/train.py \
#                 --data_loc_dict='{"nusc_trainval": "./data/nuscenes"}' \
#                 --train_data=nusc_trainval-train \
#                 --eval_data=nusc_trainval-val \
#                 --predictor=tpp \
#                 --plan_cost=corl_default_angle_fix \
#                 --plan_loss_scaler=100 \
#                 --plan_loss_scaler2=10 \
#                 --experiment=gm3_full \
#                 --train_epochs=20 \
#                 --batch_size=128 \
#                 --eval_batch_size=128 \
#                 --eval_every 10 \
#                 --vis_every 10 \
#                 --device=cuda:0

python3 -m torch.distributed.run --nproc_per_node=1 ./diffstack/train.py \
                --data_loc_dict='{"nusc_mini": "./data/nuscenes"}' \
                --train_data=nusc_mini-mini_train \
                --eval_data=nusc_mini-mini_val \
                --dynamics_model=gm3 \
                --predictor=tpp \
                --plan_cost=corl_default_angle_fix \
                --plan_loss_scaler=100 \
                --plan_loss_scaler2=10 \
                --experiment=gm3_mini \
                --train_epochs=20 \
                --eval_every 5 \
                --vis_every 5 \
                --vis_animate \
                --device=cuda:0

# python3 -m torch.distributed.run --nproc_per_node=1 ./diffstack/train.py \
#                 --data_loc_dict='{"nusc_mini": "./data/nuscenes"}' \
#                 --train_data=nusc_mini-mini_train \
#                 --eval_data=nusc_mini-mini_val \
#                 --dynamics_model=unicycle \
#                 --predictor=tpp \
#                 --plan_cost=corl_default_angle_fix \
#                 --plan_loss_scaler=100 \
#                 --plan_loss_scaler2=10 \
#                 --experiment=unicycle_mini \
#                 --train_epochs=20 \
#                 --eval_every 1 \
#                 --vis_every 1 \
#                 --device=cuda:0

# python3 -m torch.distributed.run --nproc_per_node=1 ./diffstack/train.py \
#                 --data_loc_dict='{"nusc_trainval": "./data/nuscenes"}' \
#                 --train_data=nusc_trainval-train \
#                 --eval_data=nusc_trainval-val \
#                 --dynamics_model=unicycle \
#                 --predictor=tpp \
#                 --plan_cost=corl_default_angle_fix \
#                 --plan_loss_scaler=100 \
#                 --plan_loss_scaler2=10 \
#                 --experiment=unicycle_full \
#                 --train_epochs=20 \
#                 --eval_every 2 \
#                 --vis_every 2 \
#                 --device=cuda:0
