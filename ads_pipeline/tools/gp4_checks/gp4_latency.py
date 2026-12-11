"""GP4 scratch: where a lock-step frame spends its wall time.

For each sim stamp, the wall time each topic carrying that stamp arrived,
relative to /ground_truth/ego (published right after world.tick()).
Also the gap from the command to the next tick's /ground_truth/ego (the
tick itself). Runs for --secs seconds, then prints medians.
"""
import sys
import time
from collections import defaultdict

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from ads_msgs.msg import TrackedObjectArray, VehicleCmd
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, PointCloud2
from vision_msgs.msg import Detection2DArray, Detection3DArray

TOPICS = [('/ground_truth/ego', Odometry), ('/carla/camera/rgb/image', Image),
          ('/carla/lidar/points', PointCloud2), ('/perception/detections', Detection2DArray),
          ('/perception/fused_objects', Detection3DArray), ('/perception/tracks', TrackedObjectArray),
          ('/behavior/target_speed', TwistStamped), ('/control/vehicle_cmd', VehicleCmd)]


class Probe(Node):
    def __init__(self):
        super().__init__('gp4_latency_probe')
        self.seen = defaultdict(dict)
        for name, typ in TOPICS:
            self.create_subscription(typ, name, lambda m, n=name: self.on(n, m), 10)

    def on(self, name, msg):
        s = round(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, 3)
        self.seen[s].setdefault(name, time.monotonic())


rclpy.init()
p = Probe()
end = time.monotonic() + float(sys.argv[1] if len(sys.argv) > 1 else 20)
while time.monotonic() < end:
    rclpy.spin_once(p, timeout_sec=0.05)
stamps = sorted(s for s, d in p.seen.items() if '/ground_truth/ego' in d)
print(f'{len(stamps)} ticks seen')
for name, _ in TOPICS[1:]:
    lat = [p.seen[s][name] - p.seen[s]['/ground_truth/ego'] for s in stamps if name in p.seen[s]]
    if lat:
        print(f'{name:28s} after the tick: median {1000 * np.median(lat):7.1f} ms '
              f'(n={len(lat)}, max {1000 * max(lat):.0f})')
    else:
        print(f'{name:28s} never seen with a tick stamp')
gaps = []
for a, b in zip(stamps, stamps[1:]):
    if '/control/vehicle_cmd' in p.seen[a]:
        gaps.append(p.seen[b]['/ground_truth/ego'] - p.seen[a]['/control/vehicle_cmd'])
if gaps:
    print(f'command -> next tick published: median {1000 * np.median(gaps):.1f} ms (the tick itself)')
