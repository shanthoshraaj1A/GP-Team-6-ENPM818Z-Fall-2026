#!/bin/bash
# GP4 Task 5: every result file behind the report, from the two run bags.
#   cd ads_pipeline && bash tools/gp4_task5.sh [bag folder, default $HOME/gp4_data]
# Needs ROS 2 Humble and the built workspace sourced (the bags are MCAP).
set -eu
DATA=${1:-$HOME/gp4_data}
OUT=../results/gp4
python3 -m tools.evaluate_run --bag "$DATA/run_ekf" --out $OUT/metrics_ekf.json
python3 -m tools.evaluate_run --bag "$DATA/run_truth" --out $OUT/metrics_truth.json
python3 -m tools.gp4_analysis --bag "$DATA/run_ekf" --pose ekf --name ekf --out-dir $OUT > /dev/null
python3 -m tools.gp4_analysis --bag "$DATA/run_truth" --pose truth --name truth --out-dir $OUT > /dev/null
python3 -m tools.gp4_moment --bag "$DATA/run_ekf" --at 111.65 --before 7.0 --step 0.5 \
    --out $OUT/failure_ekf_107.txt > /dev/null
python3 -m tools.gp4_moment --bag "$DATA/run_truth" --at 87.85 --before 0.1 --step 0.05 \
    --radius 25 --out $OUT/false_brake_truth_87.txt > /dev/null
python3 -m tools.gp4_track_range --out $OUT/track_range.txt "$DATA/run_ekf" "$DATA/run_truth" > /dev/null
python3 -m tools.gp4_tuning --results $OUT --out $OUT/tuning.txt > /dev/null
python3 -m tools.gp4_plot --results $OUT --out $OUT/speed_states.png
echo "done: $OUT"
