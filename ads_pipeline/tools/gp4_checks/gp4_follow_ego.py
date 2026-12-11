"""GP4 scratch: keep CARLA's spectator camera behind the ego car (view only).

It never ticks the world; it only moves the spectator after each tick that
sensor_manager makes. The ego is the vehicle the RGB camera is attached to.
It survives map reloads between runs. Stop it with Ctrl+C or kill.
"""
import math
import time

import carla

client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world, ego, spec = client.get_world(), None, None
end = time.time() + 4 * 3600


def find_ego(w):
    for pattern in ('sensor.camera.rgb', 'sensor.other.collision'):
        for s in w.get_actors().filter(pattern):
            if s.parent is not None and s.parent.type_id.startswith('vehicle.'):
                return s.parent
    return None


while time.time() < end:
    try:
        world.wait_for_tick(5.0)
        if ego is None or not ego.is_alive:
            world = client.get_world()       # a run reloads the map
            ego, spec = find_ego(world), world.get_spectator()
            if ego is None:
                continue
            print(f'following {ego.type_id} (id {ego.id})', flush=True)
        tf = ego.get_transform()
        yaw = math.radians(tf.rotation.yaw)
        loc = carla.Location(x=tf.location.x - 8.0 * math.cos(yaw),
                             y=tf.location.y - 8.0 * math.sin(yaw),
                             z=tf.location.z + 4.0)
        spec.set_transform(carla.Transform(loc, carla.Rotation(pitch=-15.0, yaw=tf.rotation.yaw)))
    except RuntimeError:
        world, ego = client.get_world(), None   # no tick in 5 s, or the world changed
