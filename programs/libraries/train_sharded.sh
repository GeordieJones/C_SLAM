#!/usr/bin/env bash
# Train the depth model across NYU + DIODE + Virtual KITTI 2 without ever holding
# more than one shard on disk:
#   for each shard: build it -> train on it (resuming from the last model) -> delete it
#
# Usage (from programs/libraries):
#   ./train_sharded.sh                 # 5 shards, 4 epochs each
#   NUM_SHARDS=8 EPOCHS=3 ./train_sharded.sh
#   START_SHARD=2 ./train_sharded.sh   # continue an interrupted run from shard 2
#
# Each shard = all NYU + DIODE training frames + a different slice of vKITTI
# (VKITTI_PER_SHARD frames). The held-out test set is built once and kept.
set -euo pipefail

cd "$(dirname "$0")"
NUM_SHARDS=${NUM_SHARDS:-5}
EPOCHS=${EPOCHS:-4}
VKITTI_PER_SHARD=${VKITTI_PER_SHARD:-2500}
START_SHARD=${START_SHARD:-0}
MODEL=${MODEL:-models/nyu_distance_model.nn}
PY=${PY:-../../slam_env/bin/python}
DATA_DIR=../../Python_files/filtered_data
BUILDER=../../Python_files/Dataset_managment/build_shards.py
TEST_SET=$DATA_DIR/depth_test_set.bin

make train_distance eval_depth >/dev/null

if [ ! -f "$TEST_SET" ]; then
    "$PY" "$BUILDER" --test --out "$TEST_SET"
fi

for (( k=START_SHARD; k<NUM_SHARDS; k++ )); do
    # Learning rate: 1e-3 for the first 40% of shards, then 5e-4, then 2e-4 for the last 20%.
    if   (( k * 10 < NUM_SHARDS * 4 )); then LR=0.001
    elif (( k * 10 < NUM_SHARDS * 8 )); then LR=0.0005
    else LR=0.0002; fi

    SHARD=$(printf "%s/shard_%03d.bin" "$DATA_DIR" "$k")
    echo "================ shard $k / $NUM_SHARDS  (lr $LR) ================"
    "$PY" "$BUILDER" --shard "$k" --num-shards "$NUM_SHARDS" --vkitti-per-shard "$VKITTI_PER_SHARD" --out "$SHARD"

    INIT=()
    if (( k > 0 )); then INIT=(--init "$MODEL"); fi   # shard 0 starts a new model
    ./train_distance --data "$SHARD" --epochs "$EPOCHS" --lr "$LR" "${INIT[@]}" --out "$MODEL"

    rm -f "$SHARD"
    ./eval_depth "$MODEL" "$TEST_SET" | tail -n 5
done

echo "Done. Final model: $MODEL"
