"""Check the fallback time test against full-resolution camera stamps in MCAP.

Uses the preceding 20 Hz camera stamp as a hypothetical same-tick LiDAR key.
The bags contain no raw clouds. This measures eligibility, never callback order.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import median
import struct
from mcap.reader import make_reader

out = Path(__file__).resolve().parents[1] / "results/final"


def check(data, drive):
    name=drive["run"]
    times=[]
    for bag in sorted((data/name).glob("*.mcap")):
        with bag.open("rb") as f:
            for schema,ch,msg in make_reader(f).iter_messages(topics=["/perception/detections"]):
                assert schema.name=="vision_msgs/msg/Detection2DArray" and msg.data[:2]==b"\x00\x01"
                sec,nsec=struct.unpack_from("<iI", msg.data,4)  # CDR encapsulation, then Header.stamp
                times.append(sec+nsec*1e-9)
    times.sort()
    idx={round(t,3):i for i,t in enumerate(times)}
    gaps=[]
    for r in drive["frames"][1:]:  # Exclude the initial 100 ms startup gap.
        k=idx[r["t"]]
        if not k:
            continue
        assert abs(times[k]-times[k-1]-0.05)<1e-6
        gaps.append(1000*abs(times[k] - round(times[k-1],3)))
    return dict(run=name,eligible=sum(v<=50 for v in gaps),frames_with_predecessor=len(gaps),
                minimum_ms=round(min(gaps),6),median_ms=round(median(gaps),6),
                maximum_ms=round(max(gaps),6),fallback_warnings=(out/"logs"/(name+".log")).read_text().count("no sweep at"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    a=parser.parse_args()
    with gzip.open(out/"drives.jsonl.gz","rt") as f:
        rows=[check(a.data,d) for d in map(json.loads,f)]
    with (out/"timing.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
