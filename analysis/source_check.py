"""Reconstruct the report's counts and signal times from the original recordings.

Use the team's ads_pipeline directory and a sourced ROS 2 environment. The only
inputs are the GP2 recordings, project configuration, scenario log and raw bags.
The full-precision replay uses map positions before any CSV or JSON conversion.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import sys

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

sys.path.insert(0, str(Path.cwd()))
from ads_pipeline.fusion_node import box_and_hypothesis, load_rig
from ads_pipeline.fusion_core import ground_point, to_map
from ads_pipeline.map_tracker import MapTracker

EGO = "/ground_truth/ego"
LAMP = "/ground_truth/traffic_light"
PATH = "/planning/path"
CASE = "crossing_tta3"
EXTRA = ["/perception/detections", "/perception/fused_objects", "/perception/tracks",
         "/localization/pose", "/ground_truth/objects", "/control/vehicle_cmd",
         "/ground_truth/collision"]


def clear_drive():
    folder = Path("recordings/clear")
    expected = {f"{i:05}" for i in range(600)}
    counts = {}
    for key in ("rgb", "meta", "depth", "semantic"):
        suffix = {"meta":"*.json","depth":"*.npz"}.get(key,"*.png")
        paths = list((folder/key).glob(suffix))
        assert {p.stem for p in paths} == expected and all(p.stat().st_size for p in paths), key
        counts[key] = len(paths)
    truth = json.loads((folder/"gt.json").read_text())
    assert len(truth) == len(expected)
    counts["annotations"] = dict(Counter(o["cls"] for frame in truth for o in frame))
    for key in ("yolo", "detr"):
        det = json.loads((folder/f"detections_{key}.json").read_text())
        assert len(det["frames"]) == len(det["ms_per_image"]) == len(expected)
        counts[key] = dict(frames=len(det["frames"]), weights=det["weights"],
                           median_ms=median(det["ms_per_image"]))
    return counts


def read_bag(folder):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(folder), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    topics = [EGO, LAMP, PATH] + (EXTRA if folder.name == CASE else [])
    classes = {x.name: get_message(x.type) for x in reader.get_all_topics_and_types()
               if x.name in topics}
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    records = []
    while reader.has_next():
        topic, blob, wall = reader.read_next()
        records.append((wall, topic, deserialize_message(blob, classes[topic])))
    return sorted(records, key=lambda entry: entry[0])


def stamp(msg):
    t = msg.header.stamp
    return t.sec * 10**9 + t.nanosec


def xy(pt):
    return pt.x, pt.y


def score_window(records):
    route = next(m for _, name, m in records if name == PATH and len(m.poses) > 1)
    goal = xy(route.poses[-1].pose.position)
    ego = [m for _, name, m in records if name == EGO]
    final = next(i for i, m in enumerate(ego) if math.dist(goal, xy(m.pose.pose.position)) < 2.0)
    stop = stamp(ego[final])
    assert len({stamp(m) for m in ego}) == len(ego)
    # The light has no header. Associate it with the preceding recorded ego,
    # exactly the convention used to score stop-line violations.
    car, old, last_dist, events = None, None, math.nan, []
    for _, name, m in records:
        if name == EGO:
            car = m
        elif name == LAMP and car is not None and stamp(car) <= stop:
            state, active, distance = m.data.split()
            dist = float(distance)
            if (old == "Red" and state == "Green") or last_dist >= 0 > dist:
                v = math.hypot(*xy(car.twist.twist.linear))
                events.append(dict(event="crossing" if last_dist >= 0 > dist else "green",
                                   sim_s=round(stamp(car)/1e9, 3), state=state,
                                   speed_mps=round(v, 4), stop_line_m=round(dist, 5) if active=="1" else None))
            old, last_dist = state, dist
    return dict(all_ego=len(ego), scored_ego=final+1, first_s=round(stamp(ego[0])/1e9,3),
                arrival_s=round(stop/1e9,3), lights=events)


def raw_replay(records, script):
    topics = {name: {} for name in EXTRA[:-1]}
    for _, name, msg in records:
        if name in topics:
            topics[name][stamp(msg)] = msg
    det, fused, tracks, poses, objects, commands = [topics[k] for k in EXTRA[:-1]]
    first_contact = min(float(m.data.split()[0]) for _, k, m in records if k == EXTRA[-1])
    actor = str(script["actors"]["crossing_ped"])
    start = next(e["sim_t"] for e in script["events"] if e["what"] == "walker starts to cross")
    brake = min(t for t,m in commands.items() if t/1e9 >= start and m.brake > .01)
    K, TC, TE, _, _ = load_rig("config/carla_config.yaml")
    baseline, variant = MapTracker(), MapTracker()
    previous, verified, window = None, 0, []
    for t, msg in fused.items():
        sim = round(t/1e9, 3)
        if sim > first_contact:
            break
        dt = 0. if previous is None else (t-previous)/1e9
        previous = t
        measurements = [dict(cls=o.results[0].hypothesis.class_id, xy=xy(o.bbox.center.position))
                        for o in msg.detections if o.results]
        alternative = measurements.copy()
        if t in poses and t in det and not any(o["cls"] == "pedestrian" for o in measurements):
            p = poses[t].pose
            q = p.orientation
            yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
            for box in det[t].detections:
                corners, hyp = box_and_hypothesis(box)
                if hyp.class_id == "pedestrian":
                    foot = ground_point(corners, K, TC, TE[2,3], 60.)
                    if foot is not None:
                        pt = to_map(foot, TE, (*xy(p.position),yaw))
                        alternative.append(dict(cls="pedestrian",xy=pt[:2]))
        measured = baseline.step(measurements, dt)
        adjusted = variant.step(alternative, dt)
        actual = {o.id: o for o in tracks[t].objects}
        assert set(actual)=={str(b["track_id"]) for b in measured}, t
        for obj in measured:
            original = actual[str(obj["track_id"])]
            assert obj["cls"]==original.class_id and math.dist(obj["xy"],xy(original.position))<1e-5
        verified += 1
        if t >= brake:
            truth = next(xy(o.bbox.center.position) for o in objects[t].detections if o.id==actor)
            def matches(items):
                return any(b["cls"]=="pedestrian" and math.dist(b["xy"],truth)<=2.5 for b in items)
            window.append(dict(t=sim,base_match=matches(measured),variant_match=matches(adjusted),
                               added=len(alternative)-len(measurements)))
    assert window[-1]["t"]==first_contact
    pre = window[:-1]
    return dict(run=CASE, contact_s=first_contact, verified_track_messages=verified,
                before_contact=len(pre), baseline_matches=sum(r["base_match"] for r in pre),
                variant_matches=sum(r["variant_match"] for r in pre), frames=window)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    output = dict(clear=clear_drive(), runs={})
    for folder in sorted(args.data.iterdir()):
        if not (folder/"metadata.yaml").is_file() or not folder.name.startswith(("crossing_", "rain_", "intersection_")):
            continue
        records = read_bag(folder)
        row = score_window(records)
        output["runs"][folder.name] = row
        print(folder.name, row["scored_ego"], [ev["sim_s"] for ev in row["lights"]], file=sys.stderr, flush=True)
        if folder.name == CASE:
            output["replay"] = raw_replay(records,json.loads((args.data/(CASE+".json")).read_text()))
    output["scored_ego"] = sum(r["scored_ego"] for r in output["runs"].values())
    print(json.dumps(output, indent=2, allow_nan=False))
