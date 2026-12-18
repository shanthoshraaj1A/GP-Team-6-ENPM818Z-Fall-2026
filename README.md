# ENPM818Z Final Report | Closed-loop driving in Town01

[Scores for all runs](results/final/runs.csv) · [Crossing boundary runs](results/final/boundary.csv) · [Code changes since gp4-final](results/final/gp4_changes.diff)

For the final report I ran my GP4 pipeline through the course's three Town01 scenarios: two runs each of `intersection`, `crossing` and `rain`, one run of the rain route with no script (`rain_baseline`), and six harder crossing runs for the failure boundary (`tta_s` from 3.5 s down to 2.0 s). The car finished the route in all 13 runs, including the two boundary runs where it hit the pedestrian. The report is `final_report.pdf`, submitted on Canvas.

Everything for the final report is on the `Final-Report` branch, which starts from the tag `gp4-final` (`adf22bd`), and the submission commit is tagged `final-report`. The pipeline changed in two places since `gp4-final`: `sensor_manager.py` gives the car the role name `ego`, so the course's scenario script can find it, and `gp4_launch.py` also records `/perception/detections` and `/perception/fused_objects`.

Each run has three files in `results/final/`: `<run>_metrics.json`, `<run>.json` (the scenario script's log) and `<run>_report.txt`. The baseline has no script, so it has no log. `results/final/final_scenario_hard.py` is the course's scenario script with one number changed (`tta_s` 4.0 to 3.5). The scripts that made the other tables and figures are in `ads_pipeline/tools/final/` and `analysis/`. The bags are not in the repo.

## Final report AI disclosure

**Shanthosh Raaj Mohanram Mageswari, Team 6**

I used Claude Code (Anthropic) to assist with the preparation and refinement of the final report. The report content and figures were developed and implemented by me.

---

## GP4: Planning & Control

For GP4 I closed the loop: the pipeline from GP3 now plans a route, decides what to do, and drives the car in CARLA. I used rig A's values: route `routes/A.yaml` (spawn index 71, 535.2 m, two traffic lights) and `vehicle.toyota.prius` (wheelbase 2.819 m, rear axle 1.399 m behind the car's origin). Everything for GP4 is on the `gp4` branch, and my report is `gp4_report.pdf`.

What I added to `ads_pipeline`:
- Setup: the GP4 starter files (including the GP4 `ground_truth.py`), the planner, behavior and controller nodes in `setup.py`, rig A's `wheelbase` and `rear_offset` in `controller_config.yaml`, and traffic of 40 vehicles and 80 walkers in `carla_config.yaml`
- Task 1: a lock step between CARLA and the controller in `sensor_manager.py` (`ready_to_tick`, `to_carla_control`, the `lock_step` and `cmd_timeout_s` parameters), and two fixes found in the first live runs (camera messages that took about 325 ms each, and a run that never ended by itself)
- Task 2: the A* route search and the two re-planning checks (`astar_waypoints`, `obstacle_on_path`, `off_path` in `planner_core.py`)
- Task 3: Pure Pursuit steering and the speed PID with anti-windup (`pure_pursuit_steer`, `PIDController.compute` in `controller_core.py`)
- Task 4: the behavior tree (`BehaviorTree.build_tree` in `behavior_core.py`)
- Task 5: both runs, the analysis scripts in `ads_pipeline/tools/` (`gp4_task5.sh` runs them all), their results in `results/gp4/`, and the report

Each task is one commit on its own branch (`Task-1` to `Task-5`), merged into `gp4` by a pull request. Unlike GP2 and GP3, there are no mistake commits this time.

## GP4 Breakdown of Work

I am the only member of my team, so all of GP4 (Tasks 1 to 5 and the report) is mine, with the AI use disclosed below.

## GP4 AI Disclosure

### Shanthosh Raaj Mohanram Mageswari

I used Claude Code (Anthropic) for GP4 throughout Tasks 1 to 5 to help debug the code (the lockstep and two live-run fixes in `sensor_manager.py`, the A* search and re-planning checks, Pure Pursuit and the PID, and the behavior tree), fix setup problems (the `ads_msgs` build and starting CARLA on the NVIDIA GPU), and run the builds, tests, and both CARLA runs in the Docker container. It also helped me organize and align the report with the assignment requirements. I reviewed all the changes and executed the Git commands myself.
## GP4 Results

| | EKF pose | True pose |
|---|---|---|
| Route completion | 1.0 | 1.0 |
| Arrived at | 170.90 s | 124.05 s |
| Collisions, pedestrian hits, red-light violations | 0, 0, 0 | 0, 0, 0 |
| Cross-track error, mean | 0.143 m | 0.031 m |
| Lock step | 0 timeouts in 6000 ticks | 0 timeouts in 6000 ticks |

The analysis is in `gp4_report.pdf`, and every number in it comes from a file in `results/gp4/`. The scripts that write those files are in `ads_pipeline/tools/` (`gp4_analysis.py`, `gp4_moment.py`, `gp4_tuning.py`, `gp4_track_range.py`, `gp4_plot.py`), and `tools/gp4_task5.sh` runs them all from the two run bags. The smaller checks quoted in the pull requests are in `tools/gp4_checks/`, with their output in `results/gp4/checks.txt`. The bags themselves are not in the repo.

## How to run GP4

GP4 needs the new `ads_msgs` (with `VehicleCmd`) from the course repo, so pull and build it first. Then switch this repo to the `gp4` branch, build, and run the tests:

```
cd ~/enpm818z_ws/src/enpm818z-fall-2026-carla-ros && git pull
cd ~/enpm818z_ws && colcon build --packages-select ads_msgs && source install/setup.bash
cd ~/enpm818z_ws/src/GP-Team-6-ENPM818Z-Fall-2026 && git checkout gp4
python3 -m pip install --user --break-system-packages ultralytics scipy
cd ~/enpm818z_ws && colcon build --packages-up-to ads_pipeline
source install/setup.bash
cd src/GP-Team-6-ENPM818Z-Fall-2026/ads_pipeline
python3 -m pytest test/ -k gp4
```

Start CARLA 0.9.16 (see the setup notes below), then run the route twice from `ads_pipeline/`, on a freshly started CARLA each time: once with my EKF, as below, and once with the true pose (add `pose_topic:=/ground_truth/ego` and change to `out:=$HOME/gp4_data/run_truth`). While the first run drives, `ros2 topic hz /control/vehicle_cmd` in another terminal gives the command rate for `results/gp4/lockstep.txt`; `tools/gp4_checks/gp4_run.sh` does both for rig A.

```
ros2 launch ads_pipeline gp4_launch.py config:=$PWD/config/carla_config.yaml \
    route_file:=$PWD/routes/A.yaml spawn_index:=71 \
    map_file:=$PWD/ads_pipeline/maps/Town01.xodr \
    weights:=yolov8s.pt out:=$HOME/gp4_data/run_ekf
```

Then score both runs and rebuild every Task 5 result file (this runs `tools.evaluate_run` for `metrics_ekf.json` and `metrics_truth.json` first):

```
bash tools/gp4_task5.sh $HOME/gp4_data
bash tools/gp4_checks/run_checks.sh > ../results/gp4/checks.txt
```

### GP4 setup notes

My ROS 2 Humble runs in the same Docker container as in GP3, with the MCAP storage plugin installed (`apt-get install -y ros-humble-rosbag2-storage-mcap`); the GP4 bags are MCAP too. Two more things were needed on my laptop:

1. **CARLA rendered on the Intel GPU.** Starting it with only the PRIME variables was not enough; this starts it on the NVIDIA GPU (`10de:24ba` is my laptop's NVIDIA GPU; `nvidia-smi` then lists `CarlaUE4-Linux-Shipping`):

   ```
   cd <your CARLA_0.9.16 folder>
   __NV_PRIME_RENDER_OFFLOAD=1 __VK_LAYER_NV_optimus=NVIDIA_only MESA_VK_DEVICE_SELECT=10de:24ba \
     ./CarlaUE4.sh -windowed -ResX=1280 -ResY=720 -quality-level=Low -nosound -vulkan -graphicsadapter=0
   ```

2. **CARLA sometimes crashed while loading the map**, mostly right after a run, and the sensor manager then timed out after 10 s. Restarting CARLA before each run fixed it; wait until the old CARLA has fully exited first, or the new one cannot bind port 2000.
