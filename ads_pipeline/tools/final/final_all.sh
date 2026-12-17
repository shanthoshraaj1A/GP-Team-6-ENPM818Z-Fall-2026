#!/bin/bash
# Final Report: every result file behind the report, from the run bags.
#   cd ads_pipeline && bash tools/final/final_all.sh [bag folder, default $HOME/final_data]
# Needs ROS 2 Humble and the built workspace sourced. The runs themselves are made
# with tools/final/final_run.sh (the page's two commands and its scoring).
set -eu
DATA=${1:-$HOME/final_data}
RES=../results/final
MAIN="rain_baseline rain_1 rain_2 crossing_1 crossing_2 intersection_1 intersection_2"
HARD="crossing_tta3p5 crossing_tta3p5_2 crossing_tta3 crossing_tta3_2 crossing_tta2p5 crossing_tta2"
# All runs' table, run-to-run movement, events, timelines, perception by distance.
python3 -m tools.final.final_events --data "$DATA" --results $RES --runs $MAIN > /dev/null
# The boundary runs: events and timelines only, then the boundary table.
python3 -m tools.final.final_events --data "$DATA" --results $RES --only-events --runs $HARD > /dev/null
python3 -m tools.final.final_boundary --results $RES > /dev/null
# Message lag and fusion's fallback, every run.
python3 -m tools.final.final_lag --data "$DATA" --results $RES > /dev/null
# What each node published around the two hits and in the passing repeat.
python3 -m tools.final.final_moment --bag "$DATA/crossing_tta3" --at 20.88 --before 3.5 --step 0.25 \
    --radius 30 --names $RES/crossing_tta3.json --out $RES/moment_crossing_tta3_hit_20.58.txt > /dev/null
python3 -m tools.final.final_moment --bag "$DATA/crossing_tta3p5" --at 21.83 --before 3.75 --step 0.25 \
    --radius 30 --names $RES/crossing_tta3p5.json --out $RES/moment_crossing_tta3p5_hit_21.32.txt > /dev/null
python3 -m tools.final.final_moment --bag "$DATA/crossing_tta3_2" --at 21.72 --before 3.75 --step 0.25 \
    --radius 30 --names $RES/crossing_tta3_2.json --out $RES/moment_crossing_tta3_2_stop_21.72.txt > /dev/null
# Figures and the checklist.
python3 -m tools.final.final_plot --results $RES
dot -Tpng -Gdpi=300 tools/final/architecture.dot -o $RES/fig_architecture.png
python3 -m tools.final.final_check --results $RES --data "$DATA"
echo "done: $RES"
