"""Final Report: how late each perception message is, in simulated time.

    cd ads_pipeline
    python3 -m tools.final.final_lag --data $HOME/final_data --results ../results/final

A message's stamp is the sim time of the camera frame it was computed from.
The bag also has the wall time it was recorded at. /ground_truth/ego is
published at every tick with the tick's sim time, so its (wall time, sim time)
pairs give the sim time at any wall time. The lag of a message is the sim time
when it was recorded minus its stamp: how old the frame was when the result
came out. fusion_node keeps the last 40 LiDAR sweeps (2.0 s) and drops every
box of a detector message whose sweep is no longer there (none within 0.05 s),
so a detector lag above about 2 s empties /perception/fused_objects.

Writes lag.txt: per run, the lag of /perception/detections,
/perception/fused_objects and /perception/tracks (median, 90th percentile,
max over the scored drive), the share of detector messages older than 2.0 s,
the share of detector messages WITH boxes whose fused message is empty, and
whether fusion's fallback to the previous LiDAR sweep was allowed in the run.
"""
import argparse
import glob
import os

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from tools.evaluate_run import arrival_index

TOPICS = ['/ground_truth/ego', '/perception/detections', '/perception/fused_objects',
          '/perception/tracks', '/planning/path']


def read(bag):
    info = rosbag2_py.Info().read_metadata(bag, '')
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=info.storage_identifier),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in TOPICS if t in types]))
    out = {t: [] for t in TOPICS}
    while reader.has_next():
        topic, data, t_rec = reader.read_next()
        msg = deserialize_message(data, get_message(types[topic]))
        h = getattr(msg, 'header', None)
        out[topic].append((t_rec * 1e-9, h.stamp.sec + h.stamp.nanosec * 1e-9 if h else None, msg))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.expanduser('~/final_data'))
    ap.add_argument('--results', default='../results/final')
    ap.add_argument('--runs', nargs='*', default=None)
    a = ap.parse_args()
    names = a.runs or sorted(os.path.basename(p)[:-len('_metrics.json')]
                             for p in glob.glob(os.path.join(a.results, '*_metrics.json')))
    lines = ['lag = sim time when the message was recorded - the stamp of the frame it came from (s);',
             'scored drive only. fusion_node drops a detector message whose LiDAR sweep left its 2.0 s buffer.']
    for name in names:
        d = read(os.path.join(a.data, name))
        ego = d['/ground_truth/ego']
        wall = np.array([w for w, _, _ in ego])
        sim = np.array([s for _, s, _ in ego])
        xy = np.array([[m.pose.pose.position.x, m.pose.pose.position.y] for _, _, m in ego])
        paths = [np.array([[q.pose.position.x, q.pose.position.y] for q in m.poses])
                 for _, _, m in d['/planning/path'] if len(m.poses) >= 2]
        t_end = sim[arrival_index(paths[0], xy)] if paths else sim[-1]
        lines.append(f'{name}:')
        for topic in TOPICS[1:4]:
            msgs = [(w, s) for w, s, _ in d[topic] if s <= t_end]
            lag = np.array([np.interp(w, wall, sim) - s for w, s in msgs])
            lines.append(f'  {topic}: median {np.median(lag):.2f}, 90 % {np.percentile(lag, 90):.2f}, '
                         f'max {lag.max():.2f} s ({len(lag)} messages)')
        det = [(w, s, len(m.detections)) for w, s, m in d['/perception/detections'] if s <= t_end]
        lag = np.array([np.interp(w, wall, sim) - s for w, s, _ in det])
        late = int(np.sum(lag > 2.0))
        lines.append(f'  detector messages older than 2.0 s when published: {late} of {len(det)} '
                     f'({100 * late / len(det):.0f} %)')
        fused = {round(s, 3): len(m.detections) for _, s, m in d['/perception/fused_objects']}
        with_box = [(s, n) for _, s, n in det if n > 0]
        empty = sum(1 for s, _ in with_box if fused.get(round(s, 3), 0) == 0)
        if with_box:
            lines.append(f'  detector messages with boxes whose fused message is empty: {empty} of '
                         f'{len(with_box)} ({100 * empty / len(with_box):.0f} %)')
        first = next((np.interp(w, wall, sim) - s for w, s, _ in det), float('nan'))
        lines.append(f'  first detector message: {first:.2f} s old')
        # fusion_node.cloud_at: when the sweep of stamp t is not there yet, it takes the
        # nearest one only if abs(key - t) <= 0.05, where key is the sweep's stamp
        # rounded to 3 decimals and t is not rounded. For the previous sweep
        # (t - 0.05) that holds or not for a whole run, by the run's clock offset.
        stamps = [s for _, s, _ in det]
        allowed = sum(1 for t in stamps if abs(round(t - 0.05, 3) - t) <= 0.05)
        resid = np.median([(t - 0.05) - round(t - 0.05, 3) for t in stamps]) * 1e3
        log = os.path.join(a.results, 'logs', f'{name}.log')
        warns = open(log).read().count('no sweep at') if os.path.exists(log) else -1
        lines.append(f'  fusion fallback to the previous sweep allowed in {allowed} of {len(stamps)} detector '
                     f'messages (stamp minus its 3-decimal key: {resid:+.3f} ms); '
                     f'"no sweep" warnings in the log (one per 5 s at most): {warns}')
    text = '\n'.join(lines) + '\n'
    open(os.path.join(a.results, 'lag.txt'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
