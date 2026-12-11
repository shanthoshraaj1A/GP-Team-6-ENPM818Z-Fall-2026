"""GP4 scratch: time image_to_msg on a 1280x720 BGRA frame (no CARLA needed)."""
import array
import time

from sensor_msgs.msg import Image

from l2_carla_demo.conversions import image_to_msg


class FakeImage:
    width, height, timestamp = 1280, 720, 12.35
    raw_data = memoryview(bytes(1280 * 720 * 4))


t = time.perf_counter()
image_to_msg(FakeImage(), 'camera_rgb_front', Image)
print(f'image_to_msg (msg.data = bytes):     {1000 * (time.perf_counter() - t):7.1f} ms')
t = time.perf_counter()
m = Image()
m.data = array.array('B', bytes(FakeImage.raw_data))
print(f'msg.data = array.array("B", bytes):  {1000 * (time.perf_counter() - t):7.1f} ms')
print('python optimize flag (-O):', not __debug__)
