#!/bin/bash
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=huge-long
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=4
#SBATCH --time=23:00:00

module load Python3/3.9.16 cuda/12.8.1
source /nfshomes/glcai/diffstack/diffstack-env/bin/activate

#
# Training script for IMPTC (Intelligent Multi-Person Tracking and Control) dataset
# Trains autonomous bicycle with all other agents (VRUs + vehicles) as neighbors
#

# Set data paths
IMPTC_DATA_PATH="./data/imptc_set_03"

# # Training configuration
EXPERIMENT_NAME="diffstack_imptc_gm3"
DYNAMICS_MODEL="gm3"

# EXPERIMENT_NAME="diffstack_imptc_unicycle"
# DYNAMICS_MODEL="unicycle"

TRAIN_DATA="imptc-train"
EVAL_DATA="imptc-eval"
DATA_SOURCE="imptc"  # Use custom IMPTC dataloader
PREDICTOR="tpp"
PLAN_COST="corl_default_angle_fix"
DEVICE="cuda:0"

# Training hyperparameters
BATCH_SIZE=32
EVAL_BATCH_SIZE=32
TRAIN_EPOCHS=50
LEARNING_RATE=0.001
EVAL_EVERY=10
VIS_EVERY=10

# Loss weights (lower for unicycle to balance pred/plan losses)
PLAN_LOSS_SCALER=5
PLAN_LOSS_SCALER2=5

# Run training
OPTIONAL_ARGS=${OPTIONAL_ARGS:-}

python -m torch.distributed.run --nproc_per_node=1 ./diffstack/train.py \
    --conf=./config/imptc_bicycle.json \
    --data_source=${DATA_SOURCE} \
    --data_loc_dict="{\"imptc\": \"${IMPTC_DATA_PATH}\"}" \
    --train_data=${TRAIN_DATA} \
    --eval_data=${EVAL_DATA} \
    --agent_type_filter=BICYCLE \
    --dynamics_model=${DYNAMICS_MODEL} \
    --device=${DEVICE} \
    --predictor=${PREDICTOR} \
    --plan_cost=${PLAN_COST} \
    --planner=mpc \
    --plan_loss=hcost \
    --plan_loss_scaler=${PLAN_LOSS_SCALER} \
    --plan_loss_scaler2=${PLAN_LOSS_SCALER2} \
    --experiment=${EXPERIMENT_NAME} \
    --train_epochs=${TRAIN_EPOCHS} \
    --batch_size=${BATCH_SIZE} \
    --eval_batch_size=${EVAL_BATCH_SIZE} \
    --learning_rate=${LEARNING_RATE} \
    --grad_clip=1.0 \
    --eval_every ${EVAL_EVERY} \
    --vis_every ${VIS_EVERY} \
    --preprocess_workers=0 \
    --vis_animate \
    ${OPTIONAL_ARGS}
