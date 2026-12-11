"""GP4 scratch: camera_msg builds the same message as image_to_msg, faster."""
import os
import time

from sensor_msgs.msg import Image

from ads_pipeline.sensor_manager import camera_msg
from l2_carla_demo.conversions import image_to_msg


class FakeImage:
    width, height, timestamp = 1280, 720, 12.35
    raw_data = memoryview(os.urandom(1280 * 720 * 4))


t = time.perf_counter()
a = image_to_msg(FakeImage(), 'camera_rgb_front', Image)
t1 = time.perf_counter()
b = camera_msg(FakeImage(), 'camera_rgb_front')
t2 = time.perf_counter()
print(f'image_to_msg {1000 * (t1 - t):.1f} ms, camera_msg {1000 * (t2 - t1):.1f} ms')
print('identical message:', a == b)
