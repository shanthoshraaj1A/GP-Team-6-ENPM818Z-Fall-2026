"""Run from the tested ads_pipeline folder in a sourced ROS 2 environment.

python3 -B extract.py --data .../final_data --course .../course_repo [run ...]
The JSON lines on stdout contain rescoring checks and rows joined by simulated
time. The source bags, original metrics and scripts are only read.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from tools import bag_io, evaluate_run
from ads_pipeline.bicycle_sim import cross_track
from ads_pipeline.fusion_node import load_rig, box_and_hypothesis
from ads_pipeline.fusion_core import ground_point
from ads_pipeline.behavior_core import ahead_by_class

K, TC, TE, _, _ = load_rig("config/carla_config.yaml")
TOPICS = ["/ground_truth/ego", "/ground_truth/objects", "/planning/path",
          "/behavior/state", "/behavior/target_speed", "/control/vehicle_cmd",
          "/localization/pose", "/perception/tracks", "/perception/detections",
          "/perception/fused_objects", "/ground_truth/collision"]


def pose(p):
    q = p.orientation
    return (p.position.x, p.position.y, math.atan2(2*(q.w*q.z + q.x*q.y),
                                                  1-2*(q.y*q.y + q.z*q.z)))


def extract(name, options):
    root, data = options.results, options.data
    bag = str(data / name)
    print("Checking", name, file=sys.stderr, flush=True)
    log = root / (name + ".json")
    ids = {}
    if name != "rain_baseline":
        assert json.loads(log.read_text()) == json.loads((data / log.name).read_text())
        ids = {str(v): k for k, v in json.loads(log.read_text())["actors"].items()}
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "metrics.json"
        subprocess.run([sys.executable, "-B", "-m", "tools.evaluate_run", "--bag", bag,
                        "--out", str(dest)], stdout=subprocess.PIPE, check=True)
        scores = json.loads(dest.read_text())
        assert scores == json.loads((root / (name+"_metrics.json")).read_text()), name
    args = [sys.executable, "-B", str(options.course/"final_report/scenario_report.py"),
            "--bag", bag]
    if log.exists():
        args.extend(["--events", str(log)])
    report = subprocess.check_output(args, text=True)
    assert report.strip() == (root / (name+"_report.txt")).read_text().strip(), (name,report)
    d = bag_io.read(bag, TOPICS)
    ego = d["/ground_truth/ego"]
    xy = np.array([pose(m.pose.pose)[:2] for t,m in ego])
    paths = [(t, np.array([pose(p.pose)[:2] for p in m.poses]))
             for t,m in d["/planning/path"] if len(m.poses) > 1]
    end = evaluate_run.arrival_index(paths[0][1], xy)
    states, targets = d["/behavior/state"], d["/behavior/target_speed"]
    assert len(states) == len(targets)
    state = {round(t,3): m.data for (_,m),(t,_) in zip(states,targets)}
    index = {topic: {round(t,3): m for t,m in seq} for topic,seq in d.items()}
    lights = evaluate_run.lights_on_sim_clock(evaluate_run.read_light_records(bag))
    light = {round(t,3): [s, round(dist,2) if math.isfinite(dist) else None]
             for t,s,dist,_ in lights}
    collisions = [m.data for _,m in d["/ground_truth/collision"]
                  if float(m.data.split()[0]) <= ego[end][0]]
    rows = []
    for stamp,m in ego[:end+1]:
        t = round(stamp,3)
        def at(topic):
            return index[topic].get(t)
        x,y,yaw = pose(m.pose.pose)
        c,s = math.cos(yaw),math.sin(yaw)
        def rel(p):
            dx,dy = p.x-x,p.y-y
            return [round(dx*c+dy*s,4),round(-dx*s+dy*c,4)]
        tw = m.twist.twist.linear
        v = math.hypot(tw.x,tw.y)
        path = [p for tp,p in paths if tp <= stamp+1e-6]
        cte = cross_track((path or [paths[0][1]])[-1], x, y)
        r = dict(t=t,elapsed=round(stamp-ego[0][0],3),x=x,y=y,yaw=yaw,v=v,
                 cte=cte,paths=len(path),light=light.get(t),state=state.get(t))
        kp = at("/localization/pose")
        r["ekf"] = pose(kp.pose) if kp else None
        truth = at("/ground_truth/objects")
        r["actors"] = {ids[o.id]:rel(o.bbox.center.position)
                       for o in truth.detections if o.id in ids} if truth else {}
        target = at("/behavior/target_speed")
        r["target"] = target.twist.linear.x if target else None
        cmd = at("/control/vehicle_cmd")
        r["cmd"] = [cmd.throttle,cmd.brake,cmd.steer] if cmd else None
        det, fus, tr = (at("/perception/"+k) for k in ["detections","fused_objects","tracks"])
        r["boxes"] = [] if det else None
        if det:
            for o in det.detections:
                box,h = box_and_hypothesis(o)
                point = ground_point(box,K,TC,TE[2,3],60.) if h.class_id=="pedestrian" else None
                r["boxes"].append([h.class_id, h.score, *box, None if point is None
                                   else round(float(np.linalg.norm(point[:2])),3)])
        r["fused"] = [[o.results[0].hypothesis.class_id, *rel(o.bbox.center.position)]
                      for o in fus.detections] if fus else None
        r["tracks"] = [[o.id,o.class_id,*rel(o.position),o.velocity.x,o.velocity.y]
                       for o in tr.objects] if tr else None
        if path and kp and tr and tr.objects and name.startswith("crossing"):
            route = path[-1]
            k = np.argmin(np.linalg.norm(route - r["ekf"][:2],axis=1))
            tracks = [dict(xy=(o.position.x,o.position.y),v=(o.velocity.x,o.velocity.y),
                           cls=o.class_id) for o in tr.objects]
            dist = ahead_by_class(route[k:],tracks,2.,1.,2.)
            r["predicted_m"] = dist if math.isfinite(dist) else None
        rows.append(r)
    return dict(run=name,metrics=scores,report=report,collision_messages=collisions,
                frames=rows,paths=[[round(t,3),len(p)] for t,p in paths],
                checks=["metrics","scenario_report","events" if ids or log.exists() else "baseline"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path.home()/"final_data")
    parser.add_argument("--course",type=Path,default=Path.home()/"enpm818z_ws/src/enpm818z-fall-2026-carla-ros")
    parser.add_argument("--results",type=Path,default=Path("../results/final"))
    parser.add_argument("runs",nargs="*")
    a=parser.parse_args()
    runs=a.runs or sorted(f.name[:-13] for f in a.results.glob("*_metrics.json"))
    for run in runs:
        with redirect_stdout(io.StringIO()):
            result=extract(run,a)
        print(json.dumps(result,allow_nan=False),flush=True)
