#!/bin/bash
# GP4 scratch: one rig A run of gp4_launch.py (the page's command), in the container.
#   gp4_run.sh <name> [extra launch args, e.g. pose_topic:=/ground_truth/ego duration:=20.0]
# Bag: /root/gp4_data/<name>; log: <name>.log; command rate: <name>_hz.txt
NAME=$1; shift
source /opt/ros/humble/setup.bash
source /root/enpm818z_ws/install/setup.bash
set -u
cd /root/enpm818z_ws/src/GP1_Team1/ads_pipeline || exit 1
OUT=/root/gp4_data
rm -rf "$OUT/$NAME" "$OUT/$NAME.log" "$OUT/${NAME}_hz.txt"
( sleep 25; exec timeout 1500 ros2 topic hz /control/vehicle_cmd > "$OUT/${NAME}_hz.txt" 2>&1 ) &
HZ=$!
timeout 1500 ros2 launch ads_pipeline gp4_launch.py config:=$PWD/config/carla_config.yaml \
    route_file:=$PWD/routes/A.yaml spawn_index:=71 \
    map_file:=$PWD/ads_pipeline/maps/Town01.xodr \
    weights:=yolov8s.pt out:=$OUT/$NAME "$@" > "$OUT/$NAME.log" 2>&1
echo "launch exit $?"
pkill -INT -f "[r]os2 topic hz /control/vehicle_cmd"
kill $HZ 2>/dev/null
wait 2>/dev/null
grep -E "timeouts in|shutting down" "$OUT/$NAME.log" | sed 's/\[[0-9]\{10\}\.[0-9]*\] //'
