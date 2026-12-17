"""Read-only checks of the report package. Python 3 and Poppler are sufficient."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import re
import subprocess

root=Path(__file__).resolve().parents[1]
evidence=root/"results/final"
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--timelines",type=Path,help="Team results/final directory containing timeline_*.csv")
args=parser.parse_args()


def rows(name):
    with (evidence/name).open() as f:
        return list(csv.DictReader(f))


def read(name):
    return json.loads((evidence/name).read_text())


def check_row(page, name, expected):
    lines=[ln.split() for ln in page.splitlines() if ln.split() and ln.split()[0]==name]
    assert len(lines)==1 and lines[0][1:]==expected, (name,lines,expected)


pdf = subprocess.check_output(["pdftotext","-layout",str(root/"final_report.pdf"),"-"],text=True)
assert pdf==subprocess.check_output(["pdftotext","-layout",str(root/"report/main.pdf"),"-"],text=True)
pages = [p for p in pdf.split("\f") if p.strip()]
flat = [" ".join(p.replace("−","-").split()) for p in pages]
assert len(pages)==9 and "??" not in pdf
for i,title in enumerate(["ARCHITECTURE","DESIGN DECISIONS","RESULTS","RESULTS","RESULTS",
                          "FAILURE ANALYSIS","FAILURE ANALYSIS","WHAT THE NUMBERS MEAN","LESSONS LEARNED"]):
    assert title in pages[i], (i+1,title)

with gzip.open(evidence/"drives.jsonl.gz","rt") as f:
    drives={d["run"]:d for d in map(json.loads,f)}
assert len(drives)==13 and len(rows("runs.csv"))==13
assert len(rows("boundary.csv"))==8 and len(rows("changes.csv"))==7
validation={row["run"]:row for row in rows("validation.csv")}
scores={row["run"]:row for row in rows("runs.csv")}
assert drives.keys()==scores.keys()==validation.keys()
audit=read("source_checks.json")
launches=read("launch_evidence.json")
assert audit["runs"].keys()==drives.keys()==launches.keys()
assert sum(r["scored_ego"] for r in audit["runs"].values())==audit["scored_ego"]==10928
assert "10,928 ego frames" in flat[2] and "600 clear frames" in flat[1]
for file in ("gp2/clear_results.json","gp3/q_tuning.txt","gp4/tuning.txt"):
    assert (root/"results"/file).read_bytes()==(evidence/"development"/Path(file).name).read_bytes()
clear=read("development/clear_results.json")
assert clear["gt_counts"]==audit["clear"]["annotations"]
assert all(audit["clear"][k]==clear["frames"]==600 for k in ("rgb","meta","depth","semantic"))
for k in ("yolo","detr"):
    model=clear["models"][k]
    assert audit["clear"][k]["frames"]==600
    assert model["ms_per_image_median"]==audit["clear"][k]["median_ms"]
    numbers=f'{model["ms_per_image_median"]:.2f} {model["ap50"]["pedestrian"]:.3f}'
    assert f'{numbers} {model["tracking"]["id_switches"]} {model["tracking"]["false_tracks"]}' in flat[1]
steering=(evidence/"development/tuning.txt").read_text()
for lookahead in (3,5,8):
    matches=re.findall(rf"lookahead {lookahead} m: .*?mean ([0-9.]+) m(?:, steering-command change per step \(std\) ([0-9.]+))?",steering)
    assert len(matches)==2
    assert f"{lookahead}m{matches[0][0]}m{matches[1][0]}m{matches[1][1]}" in flat[1].replace(" ","")
for name,d in drives.items():
    m=read(name+"_metrics.json")
    assert m==d["metrics"]
    report=(evidence/(name+"_report.txt")).read_text()
    assert report.strip()==d["report"].strip()
    if name!="rain_baseline":
        events=read(name+".json")["events"]
        actions=[e["what"] for e in events]
        if name.startswith("intersection"):
            assert actions.count("walker starts to cross")==2 and "red-light runner released" in actions
        elif name.startswith("crossing"):
            assert actions.count("walker starts to cross")==1
        else:
            assert "weather set" in actions
    hits,total=map(int,re.search(r'perception: (\d+) of (\d+)',report).groups())
    expected=dict(m,tracked=hits,sightings=total,tracked_pct=100*hits/total)
    assert all(float(scores[name][k])==v for k,v in expected.items()), name
    check_row(pages[2],name,[f'{m["route_completion"]:.2f}',str(m["collisions"]),
          str(m["pedestrian_hits"]),str(m["red_light_violations"]),str(m["replans"]),
          f'{m["cross_track_mean_m"]:.3f}',f'{m["cross_track_max_m"]:.3f}',f'{m["mean_speed_mps"]:.3f}',
          f'{m["duration_s"]:.2f}',f"{hits}/{total}",f"{100*hits/total:.1f}"])
    logpath=evidence/"logs"/(name+".log")
    log=logpath.read_text() if logpath.exists() else "\n".join(launches[name])
    assert all(line in log for line in launches[name])
    record=validation[name]
    source=audit["runs"][name]
    assert source["all_ego"]==int(record["ticks"])
    assert source["scored_ego"]==len(d["frames"])
    assert source["first_s"]==d["frames"][0]["t"] and source["arrival_s"]==d["frames"][-1]["t"]
    assert f'Lock step: 0 timeouts in {record["ticks"]} ticks' in log
    assert len(d["frames"])==int(record["frames"])
    assert all(frame[k] is not None for frame in d["frames"]
               for k in ("state","target","cmd","boxes","tracks","fused")), name
    if args.timelines:
        with (args.timelines/("timeline_"+name+".csv")).open() as f:
            logframes={float(r["t"]):r for r in csv.DictReader(f)}
        assert len(logframes)==int(record["ticks"])
        for frame in d["frames"]:
            logframe=logframes[frame["t"]]
            assert frame["state"]==logframe["state"]
            values={k:frame[k] for k in ("x","y","v","target")}
            values.update(zip(("throttle","brake","steer"),frame["cmd"]))
            values.update({k:len(frame[k]) for k in ("boxes","fused","tracks")})
            for k,v in values.items():
                units=10**(-len(logframe[k].partition(".")[2]))
                assert abs(v-float(logframe[k]))<0.50001*units, (name,frame["t"],k)
    assert ("ExternalShutdownException" in log)==(record["detector_shutdown_exception"]=="True")
    if "ExternalShutdownException" in log:
        assert log.index("simulated time done") < log.index("ExternalShutdownException")
        assert log.index("Recording stopped") < log.index("ExternalShutdownException")
for original in rows("runs_table.csv"):
    name=original["run"]
    assert all(float(original[k])==v for k,v in drives[name]["metrics"].items())
    frames=drives[name]["frames"]
    assert round(.05*sum(r["state"]=="EMERGENCY_STOP" for r in frames),2)==float(original["estop_s"])
    assert round(.05*sum(r["v"]<.1 for r in frames),2)==float(original["stopped_s"])

def walker_gap(r):
    return math.hypot(*r["actors"].get("crossing_ped",(math.inf,math.inf)))

for b in rows("boundary.csv"):
    run=b["run"]
    assert b["hits"]==scores[run]["pedestrian_hits"]
    assert b["collisions"]==scores[run]["collisions"]
    trigger=next(e for e in read(run+".json")["events"] if e["what"]=="walker triggered")
    assert trigger["sim_t"]==float(b["trigger_s"])
    assert trigger["ego_to_crossing_m"]==float(b["trigger_gap_m"])
    assert trigger["ego_speed"]==float(b["trigger_v"])
    frames=[r for r in drives[run]["frames"] if r["t"]>=float(b["start_s"])]
    stop=next((r for r in frames if r["v"]<.1 and walker_gap(r)<15),None)
    closest=min(frames,key=walker_gap)
    assert (stop["t"] if stop else None)==(float(b["stop_s"]) if b["stop_s"] else None)
    assert abs(walker_gap(closest)-float(b["closest_m"]))<.0052
    assert next(r["t"] for r in frames if r["cmd"][1]>.01)==float(b["brake_s"])
    if run=="crossing_tta3_2":
        assert f'The gap was {walker_gap(stop):.2f} m at the stop' in flat[6]
        assert f'minimum of {walker_gap(closest):.2f} m at {closest["t"]:.3f} s' in flat[6]
        assert all(r["state"]=="EMERGENCY_STOP" for r in frames if float(b["brake_s"])<=r["t"]<=stop["t"])
    elif run=="crossing_tta3p5_2":
        assert f'stopped {walker_gap(stop):.2f} m' in flat[6]
    elif run in ("crossing_1","crossing_2"):
        far=next(e["sim_t"] for e in read(run+".json")["events"] if e["what"]=="walker reached the far side")
        stamps=[trigger["sim_t"],float(b["start_s"]),float(b["brake_s"]),stop["t"],closest["t"],far]
        assert "Crossing "+run[-1]+" "+" ".join(f"{t:.3f}" for t in stamps) in flat[3]
    outcome=(["Hit"] if int(b["hits"]) else (["Stop"] if b["stop_s"] else ["Pass","by"]))
    check_row(pages[6].split("Table 9")[0],b["run"],[b["tta_s"],f'{float(b["trigger_s"]):.3f}',b["trigger_gap_m"],
              f'{float(b["trigger_v"]):.2f}',f'{float(b["brake_s"]):.3f}',f'{float(b["closest_m"]):.2f}',
              f'{float(b["closest_v"]):.2f}',f'{float(b["min_v"]):.2f}']+outcome)

def center_distance(frame,runner=False):
    # The scripted junction center is fixed in Town01 map coordinates.
    dx,dy=frame["x"]-156.5,frame["y"]+2.3
    if runner:
        ahead,left=frame["actors"]["red_light_runner"]
        c,s=math.cos(frame["yaw"]),math.sin(frame["yaw"])
        dx+=ahead*c-left*s
        dy+=ahead*s+left*c
    return math.hypot(dx,dy)

for name in ("intersection_1","intersection_2"):
    green=audit["runs"][name]["lights"][0]
    assert green["event"]=="green" and f'{green["sim_s"]:.3f}' in flat[3]
    assert any(r["t"]==green["sim_s"] and r["light"][0]=="Green" for r in drives[name]["frames"])
    frames=[r for r in drives[name]["frames"] if "red_light_runner" in r["actors"]]
    car=min(frames,key=center_distance)
    runner=min(frames,key=lambda r:center_distance(r,True))
    assert runner["actors"]["red_light_runner"][0]<0
    assert f'{car["t"]:.3f}' in flat[3] and f'{runner["t"]-car["t"]:.2f}' in flat[3]
    for actor in rows("actors.csv"):
        if actor["run"]==name:
            assert " ".join(f"{float(actor[key]):.{prec}f}" for key,prec in
                            [("sim_s",3),("gap_m",2),("speed_mps",2)]) in flat[3]

for name,label in [("rain_baseline","Baseline"),("rain_1","Rain 1"),("rain_2","Rain 2")]:
    frames=drives[name]["frames"]
    sightings,boxes,_=read("perception.json")[name]["vehicle 20-40"]
    assert f"{boxes} of {sightings}" in flat[4]
    signal_times=[]
    for a,b in zip(frames,frames[1:]):
        if not a["light"] or not b["light"]:
            continue
        old,dist=a["light"]
        new,next_dist=b["light"]
        if old=="Red" and new=="Green":
            assert round(b["v"],2)==0
            signal_times.append(b["t"])
        if None not in (dist,next_dist) and next_dist<0<=dist:
            assert new=="Green"
            signal_times.append(b["t"])
    assert len(signal_times)==4
    assert signal_times==[ev["sim_s"] for ev in audit["runs"][name]["lights"]]
    assert label+" "+" ".join(f"{t:.3f}" for t in signal_times) in flat[4]

pairs={"Crossing":("crossing_1","crossing_2"),"Intersection":("intersection_1","intersection_2"),
       "Rain":("rain_1","rain_2"),"Rain 1 vs. base":("rain_baseline","rain_1"),
       "Rain 2 vs. base":("rain_baseline","rain_2"),
       "Crossing 3.5 s":("crossing_tta3p5","crossing_tta3p5_2"),
       "Crossing 3.0 s":("crossing_tta3","crossing_tta3_2")}
assert set(pairs)=={b["comparison"] for b in rows("changes.csv")}
for b in rows("changes.csv"):
    first,second=pairs[b["comparison"]]
    for key in b.keys()-{"comparison"}:
        assert round(float(scores[second][key])-float(scores[first][key]),10)==float(b[key]), (first,second,key)
    parts=[b["comparison"]]
    for k,n in [("cross_track_mean_m",4),("mean_speed_mps",4),("duration_s",2),("tracked_pct",2)]:
        val=float(b[k])
        parts.append(f"{val:+.{n}f}" if val else "0")
    assert " ".join(parts) in " ".join(pages[2].replace("−","-").split()),parts
assert sum(int(r["ticks"]) for r in rows("validation.csv"))==31000
assert sum(len(d["frames"]) for d in drives.values())==10928
assert {k for k,d in drives.items() if d["metrics"]["pedestrian_hits"]}=={"crossing_tta3","crossing_tta3p5"}
case=drives["crossing_tta3"]
assert case["collision_messages"][0].startswith("20.582 ")
gap=[r for r in case["frames"] if 19.932<=r["t"]<20.282]
assert len(gap)==7 and all(r["state"]=="LANE_FOLLOW" and not r["tracks"] for r in gap)
assert all(r["boxes"][0][-1] and not r["fused"] for r in gap[:5])
replay=[r for r in read("replay.json") if r["t"]<20.582]
assert audit["replay"]["frames"]==read("replay.json")
assert audit["replay"]["verified_track_messages"]==360
assert all(not read("replay.json")[-1][k] for k in ("base_match","variant_match"))
assert len(replay)==21 and sum(r["base_match"] for r in replay)==9 and all(r["variant_match"] for r in replay)
print("9 pages, 6 sections, 13 score rows, 7 paired comparisons and 8 crossing rows verified.")
print("Checked 10,928 scored frames, 31,000 launch ticks, contact timing and the 21-frame replay.")
print("Both PDFs agree. Verified stop gaps, actor timings, rain detection counts and traffic lights.")
print("Recorded source audit agrees with the GP2 counts, scored frames and full-precision tracker replay.")
if args.timelines:
    print("All 10,928 scored frames agree with the original 13 team timelines.")
