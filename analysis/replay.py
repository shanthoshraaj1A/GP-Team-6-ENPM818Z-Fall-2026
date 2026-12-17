"""Test a single change to fusion on the recorded crossing. No new driving run.

Run with the tested ads_pipeline folder on PYTHONPATH. The baseline replays
recorded pedestrian measurements. In the variant the rig's camera-only ground
projection supplies a pedestrian when the fusion array contains none. Both use
the identical recorded poses, detector boxes, tracker and physical trajectory.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import numpy as np
import yaml
from ads_pipeline.lidar_projection import build_intrinsic_matrix, build_extrinsic
from ads_pipeline.fusion_core import ground_point, to_map
from ads_pipeline.map_tracker import MapTracker


def replay(frames, config):
    p = yaml.safe_load(config.read_text())["sensor_manager"]["ros__parameters"]
    cam = p["camera"]
    lid = p["mounts"]["lidar_top"]
    rgb = p["mounts"]["camera_rgb_front"]
    K = build_intrinsic_matrix(cam["width"],cam["height"],cam["fov"])
    TC = build_extrinsic([lid[k] for k in "xyz"],[rgb[k] for k in "xyz"],rgb["pitch"])
    TE = np.eye(4)
    TE[:3,3] = [lid["x"],-lid["y"],lid["z"]]
    trackers = [MapTracker(),MapTracker()]
    t_prev = frames[0]["t"]
    output = []
    for r in frames:
        t = r["t"]
        if t > 20.582:
            break
        dt = t - t_prev
        t_prev = t
        def world(a,b):
            c,s = math.cos(r["yaw"]),math.sin(r["yaw"])
            return np.array([r["x"]+c*a-s*b, r["y"]+s*a+c*b])
        measured = [dict(xy=world(a,b),cls=cls) for cls,a,b in r["fused"]]
        variant = measured.copy()
        if r["ekf"] and not any(d["cls"]=="pedestrian" for d in measured):
            for cls,score,*box in r["boxes"]:
                if cls=="pedestrian":
                    pt = ground_point(box[:4],K,TC,lid["z"],60.)
                    if pt is not None:
                        variant.append(dict(xy=to_map(pt,TE,r["ekf"])[:2],cls=cls))
        base,alt = [tr.step(d,dt) for tr,d in zip(trackers,[measured,variant])]
        # Verify the original tracker before interpreting the alternative.
        assert {str(b["track_id"]) for b in base} == {o[0] for o in r["tracks"]}, t
        if 19.532 <= t <= 20.582:
            truth = world(*r["actors"]["crossing_ped"])
            def near(out):
                return any(b["cls"]=="pedestrian" and np.linalg.norm(b["xy"]-truth)<=2.5 for b in out)
            output.append(dict(t=t,base_match=near(base),variant_match=near(alt),
                               added=len(variant)-len(measured)))
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("config", type=Path)
    options=parser.parse_args()
    with (gzip.open(options.capture,"rt") if options.capture.suffix==".gz" else options.capture.open()) as source:
        case=next(d for d in map(json.loads,source) if d["run"]=="crossing_tta3")
    print(json.dumps(replay(case["frames"],options.config),indent=2))
