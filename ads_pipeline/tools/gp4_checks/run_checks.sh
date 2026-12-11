#!/bin/bash
# GP4 checks: the small scripts behind numbers quoted in the GP4 pull requests.
#   cd ads_pipeline && bash tools/gp4_checks/run_checks.sh > ../results/gp4/checks.txt
#
# Offline (run here):
#   gp4_route_lengths.py      A* length of each rig's route against the page's table
#   gp4_image_msg_timing.py   image_to_msg (bytes) against array.array, one 1280x720 frame
#   gp4_camera_msg_check.py   camera_msg builds the same message as image_to_msg, faster
#   gp4_tick_time.py          wall time per lock-step tick over a whole run, from its log
# Need a live CARLA (not run here):
#   gp4_run.sh                the page's gp4_launch.py command for rig A; bag, log and
#                             ros2 topic hz /control/vehicle_cmd (results/gp4/lockstep.txt)
#   gp4_latency.py            where a lock-step frame spends its wall time (live probe;
#                             its output was not saved)
#   gp4_follow_ego.py         keeps CARLA's spectator behind the ego car (viewing only)
set -u
for s in gp4_route_lengths.py gp4_image_msg_timing.py gp4_camera_msg_check.py; do
    echo "## python3 tools/gp4_checks/$s"
    python3 tools/gp4_checks/$s
    echo
done
echo "## python3 tools/gp4_checks/gp4_tick_time.py ../results/gp4/logs/run_ekf.log ../results/gp4/logs/run_truth.log"
python3 tools/gp4_checks/gp4_tick_time.py ../results/gp4/logs/run_ekf.log ../results/gp4/logs/run_truth.log
