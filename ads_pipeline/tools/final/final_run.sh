#!/bin/bash
# Final Report: one scenario run with the page's two commands, then its scoring.
#   cd ads_pipeline && bash tools/final/final_run.sh <name> <scenario> [launch args...]
#   <scenario>: intersection | crossing | rain | baseline (rain.yaml, no script)
#   SCRIPT=../results/final/final_scenario_hard.py bash tools/final/final_run.sh crossing_tta3 crossing
# Needs ROS 2 Humble and the workspace sourced, and CARLA on port 2000.
# Bag: $DATA/<name>; launch log: $DATA/<name>.log; scenario log: $DATA/<name>.json.
# Writes ../results/final/<name>_metrics.json, <name>_report.txt, <name>.json and
# logs/<name>.log (the launch log, for the lock step and the failure analysis).
set -u
NAME=$1; SC=$2; shift 2
COURSE=${COURSE:-$HOME/enpm818z_ws/src/enpm818z-fall-2026-carla-ros}
SCRIPT=${SCRIPT:-$COURSE/final_report/final_scenario.py}
DATA=${DATA:-$HOME/final_data}
RES=../results/final
case $SC in
  intersection) ROUTE=intersection; SPAWN=147; DUR=150;;
  crossing)     ROUTE=crossing;     SPAWN=74;  DUR=100;;
  rain|baseline) ROUTE=rain;        SPAWN=140; DUR=150;;
  *) echo "unknown scenario $SC"; exit 2;;
esac
mkdir -p "$DATA" "$RES/logs"
rm -rf "${DATA:?}/$NAME" "$DATA/$NAME.log" "$DATA/$NAME.json" "$DATA/${NAME}_script.txt"

# Terminal 1 of the page.
setsid ros2 launch ads_pipeline gp4_launch.py config:=$PWD/config/carla_config.yaml \
    route_file:=$COURSE/final_report/routes/$ROUTE.yaml spawn_index:=$SPAWN \
    map_file:=$PWD/ads_pipeline/maps/Town01.xodr weights:=yolov8s.pt \
    duration:=$DUR out:=$DATA/$NAME "$@" > "$DATA/$NAME.log" 2>&1 &
LAUNCH=$!
for _ in $(seq 240); do
    grep -q "sensor_manager ready" "$DATA/$NAME.log" && break
    kill -0 $LAUNCH 2>/dev/null || break
    sleep 0.5
done
if ! grep -q "sensor_manager ready" "$DATA/$NAME.log"; then
    echo "RUN FAILED: no 'sensor_manager ready' (CARLA down or crashed?)"
    kill -INT -$LAUNCH 2>/dev/null; sleep 5; kill -9 -$LAUNCH 2>/dev/null
    exit 3
fi

# Terminal 2 of the page (not for the rain baseline).
SCEN=
if [ "$SC" != baseline ]; then
    python3 "$SCRIPT" --scenario $SC --out "$DATA/$NAME.json" > "$DATA/${NAME}_script.txt" 2>&1 &
    SCEN=$!
fi
wait $LAUNCH
echo "launch exit $?"
if [ -n "$SCEN" ]; then
    for _ in $(seq 60); do kill -0 $SCEN 2>/dev/null || break; sleep 0.5; done
    kill -INT $SCEN 2>/dev/null; wait $SCEN 2>/dev/null
fi
sleep 2
for p in detector_node gnss_outage localization_node fusion_node tracker_node \
         planner_node behavior_node controller_node sensor_manager; do
    pkill -9 -f "lib/ads_pipeline/$p" 2>/dev/null
done

# Scoring, as on the page.
python3 -m tools.evaluate_run --bag "$DATA/$NAME" --out "$RES/${NAME}_metrics.json"
if [ "$SC" = baseline ]; then
    python3 "$COURSE/final_report/scenario_report.py" --bag "$DATA/$NAME" | tee "$RES/${NAME}_report.txt"
else
    python3 "$COURSE/final_report/scenario_report.py" --bag "$DATA/$NAME" \
        --events "$DATA/$NAME.json" | tee "$RES/${NAME}_report.txt"
    cp "$DATA/$NAME.json" "$RES/"
fi
cp "$DATA/$NAME.log" "$RES/logs/$NAME.log"
grep -h "timeouts in" "$DATA/$NAME.log" | sed 's/\[[0-9]\{10\}\.[0-9]*\] //'
[ -n "$SCEN" ] && grep -E "NOT spawned|no vehicle|fewer than" "$DATA/${NAME}_script.txt" "$DATA/$NAME.json"
exit 0
