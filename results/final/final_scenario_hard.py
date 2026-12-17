"""Final Report scenarios: what a route alone cannot set up.

Start your GP4 pipeline first (gp4_launch.py), then, in another terminal:

    python3 final_scenario.py --scenario intersection|crossing|rain --port 2000

This script is a second CARLA client. It never ticks the world and never
changes the synchronous settings: your sensor_manager owns both. It only
spawns a few actors, sets the weather, moves its own pedestrians and writes
a log of what it did. It stops by itself when the ego car is gone.

Map coordinates (x, y) are the course's: x as CARLA's, y = -y_carla.
"""
import argparse
import json
import math
import signal
import sys
import threading
import time

import carla

# ---------------------------------------------------------------------------
# The three scenarios. Every number is chosen for the scenario, not measured.
# tta_s: a walker (or the runner) starts when your car, at its present speed,
# would reach the crossing point (the junction center) in this many seconds.
# So the person is in your lane at about the same moment at any speed.
# ego_light_pole: the runner is released only while your car's light (the
# pole at this map point) is green, so it does not run in front of a car
# that is waiting at a red light.
# ---------------------------------------------------------------------------
HEAVY_RAIN = dict(cloudiness=100.0, precipitation=100.0,
                  precipitation_deposits=100.0, wetness=100.0,
                  wind_intensity=100.0, fog_density=40.0, fog_distance=5.0,
                  sun_altitude_angle=20.0)

SCENARIOS = {
    # A signalized T junction (Town01 has no 4-way junction). Your car turns
    # left at junction 54. A car on the west arm, the oncoming one, runs its
    # red light straight through the junction, across your left turn. Two
    # people cross the road your car turns into.
    'intersection': dict(
        cars=[
            dict(name='red_light_runner', spawn=203, mode='runner',
                 center=(156.5, -2.3), release_tta_s=8.0,
                 ego_light_pole=(168.0, 4.0)),
        ],
        walkers=[
            dict(name='ped_1', at=(154.0, -27.0), tta_s=4.0, delay_s=0.0, speed=1.2),
            dict(name='ped_2', at=(154.0, -29.0), tta_s=4.0, delay_s=1.0, speed=1.2),
        ]),
    # One person steps off the curb on the car's right, mid-block, when the
    # car would reach the crossing point in tta_s seconds, and walks across.
    'crossing': dict(
        cars=[],
        walkers=[
            dict(name='crossing_ped', at=(232.0, -55.84),
                 tta_s=3.5, delay_s=0.0, speed=1.2),
        ]),
    # Heavy rain with fog, for the whole run.
    'rain': dict(cars=[], walkers=[], weather=HEAVY_RAIN),
}


# ---------------------------------------------------------------------------
def to_carla(x, y):
    return carla.Location(x=x, y=-y, z=0.0)


def time_to_arrival(ego_loc, ego_speed, point_xy, max_m=70.0):
    """Seconds for the ego car to reach a map point in a straight line at its
    present speed; inf when it is farther than max_m or standing still."""
    d = math.hypot(ego_loc.x - point_xy[0], -ego_loc.y - point_xy[1])
    if d > max_m or ego_speed < 0.3:
        return math.inf, d
    return d / ego_speed, d


def spawn_car(world, bp, spawn_tf, back_m=(0.0, 6.0, 12.0, 18.0)):
    """Try the spawn point; when another car (your traffic) stands on it,
    try the road 6, 12 and 18 m behind it. Returns (car, meters moved back)."""
    wp = world.get_map().get_waypoint(spawn_tf.location)
    for back in back_m:
        w = wp if back == 0.0 else (wp.previous(back) or [None])[0]
        if w is None:
            continue
        tf = w.transform
        tf.location.z += 0.5
        car = world.try_spawn_actor(bp, tf)
        if car is not None:
            return car, back
    return None, None


def find_ego(client, wait_s):
    """The vehicle with role_name 'ego' in the current world, or None."""
    end = time.time() + wait_s
    while time.time() < end:
        try:
            world = client.get_world()
            for v in world.get_actors().filter('vehicle.*'):
                if v.attributes.get('role_name') == 'ego':
                    return world, v
        except RuntimeError:
            pass
        time.sleep(0.5)
    return None, None


def crossing_points(world, at, along_m=0.0, side_in=4.0, side_out=8.0):
    """Start and end of a walk across the road at map point `at`, moved along
    the road by along_m: from the right-hand curb of the lane there to the far
    sidewalk. Offsets are from the lane center (the sidewalks there are 3 to
    6 m out on the right and 7 to 8 m or more on the left; checked in Town01)."""
    wp = world.get_map().get_waypoint(to_carla(*at))
    r = wp.transform.get_right_vector()
    f = wp.transform.get_forward_vector()
    c = wp.transform.location
    c = carla.Location(c.x + f.x * along_m, c.y + f.y * along_m, c.z)
    start = carla.Location(c.x + r.x * side_in, c.y + r.y * side_in, c.z + 0.5)
    end = carla.Location(c.x - r.x * side_out, c.y - r.y * side_out, c.z + 0.5)
    return start, end


class Scenario:
    def __init__(self, client, world, ego, name, tm_port):
        self.client, self.world, self.ego, self.name = client, world, ego, name
        self.cfg = SCENARIOS[name]
        self.tm_port = tm_port
        self.actors = []
        self.walkers, self.cars = [], []
        self.log = dict(scenario=name, events=[], actors={})
        self.lock = threading.Lock()
        self.last_sim_t = 0.0

    def event(self, sim_t, what, **kw):
        with self.lock:
            self.log['events'].append(dict(sim_t=round(sim_t, 3), what=what, **kw))
        print(f'[{sim_t:7.2f} s] {what} {kw if kw else ""}', flush=True)

    # --- setup -------------------------------------------------------------
    def setup(self, sim_t):
        w = self.world
        if 'weather' in self.cfg:
            w.set_weather(carla.WeatherParameters(**self.cfg['weather']))
            self.event(sim_t, 'weather set', **self.cfg['weather'])
        bps = w.get_blueprint_library()
        spawns = w.get_map().get_spawn_points()
        if self.cfg['cars']:
            tm = self.client.get_trafficmanager(self.tm_port)
        for c in self.cfg['cars']:
            bp = bps.filter('vehicle.audi.a2')[0]
            bp.set_attribute('role_name', c['name'])
            v, back = spawn_car(w, bp, spawns[c['spawn']])
            if v is None:
                self.event(sim_t, 'car NOT spawned (spot occupied)', name=c['name'])
                continue
            self.actors.append(v)
            c = dict(c, actor=v, released=False, light=None)
            if 'ego_light_pole' in c:
                c['light'] = self.light_near(c['ego_light_pole'])
                if c['light'] is None:
                    self.event(sim_t, 'no traffic light at ego_light_pole: the runner will not wait for green',
                               name=c['name'])
            if c['mode'] == 'autopilot':
                v.set_autopilot(True, self.tm_port)
            else:
                v.apply_control(carla.VehicleControl(hand_brake=True))
            self.cars.append(c)
            self.log['actors'][c['name']] = v.id
            self.event(sim_t, 'car spawned', name=c['name'], id=v.id, spawn=c['spawn'], moved_back_m=back)
        peds = bps.filter('walker.pedestrian.*')
        for i, p in enumerate(self.cfg['walkers']):
            bp = peds[(i * 3) % len(peds)]
            if bp.has_attribute('is_invincible'):
                bp.set_attribute('is_invincible', 'false')
            ped = None
            # Your own pedestrians may stand on the spot: try the road 1.5 and 3 m either way.
            for along in (0.0, 1.5, -1.5, 3.0, -3.0):
                start, end = crossing_points(w, p['at'], along)
                ped = w.try_spawn_actor(bp, carla.Transform(start))
                if ped is not None:
                    break
            if ped is None:
                self.event(sim_t, 'walker NOT spawned', name=p['name'])
                continue
            self.actors.append(ped)
            d = carla.Vector3D(end.x - start.x, end.y - start.y, 0.0)
            length = math.hypot(d.x, d.y)
            d = carla.Vector3D(d.x / length, d.y / length, 0.0)
            self.walkers.append(dict(p, actor=ped, start=start, end=end, dir=d,
                                     length=length, t_go=None, done=False))
            self.log['actors'][p['name']] = ped.id
            self.event(sim_t, 'walker spawned', name=p['name'], id=ped.id,
                       moved_along_m=along,
                       from_map=(round(start.x, 1), round(-start.y, 1)),
                       to_map=(round(end.x, 1), round(-end.y, 1)))

    def light_near(self, pole_xy, max_m=4.0):
        """The traffic light whose pole stands within max_m of a map point."""
        lights = self.world.get_actors().filter('traffic.traffic_light')
        best = min(lights, key=lambda l: math.hypot(l.get_location().x - pole_xy[0],
                                                    -l.get_location().y - pole_xy[1]), default=None)
        if best is None:
            return None
        d = math.hypot(best.get_location().x - pole_xy[0], -best.get_location().y - pole_xy[1])
        return best if d <= max_m else None

    # --- one tick ----------------------------------------------------------
    def on_tick(self, snap):
        try:
            self._on_tick(snap)
        except RuntimeError as exc:          # an actor was destroyed under us
            print(f'tick skipped: {exc}', flush=True)

    def _on_tick(self, snap):
        t = snap.timestamp.elapsed_seconds
        self.last_sim_t = t
        try:
            e = self.ego.get_location()
            v = self.ego.get_velocity()
        except RuntimeError:
            return
        speed = math.hypot(v.x, v.y)
        for c in self.cars:
            if c['mode'] == 'runner' and not c['released']:
                tta, d = time_to_arrival(e, speed, c['center'])
                green = c['light'] is None or c['light'].get_state() == carla.TrafficLightState.Green
                if tta <= c['release_tta_s'] and green:
                    c['released'] = True
                    c['actor'].apply_control(carla.VehicleControl(hand_brake=False))
                    c['actor'].set_autopilot(True, self.tm_port)
                    tm = self.client.get_trafficmanager(self.tm_port)
                    tm.ignore_lights_percentage(c['actor'], 100.0)
                    tm.set_route(c['actor'], ['Straight'] * 3)
                    tm.vehicle_percentage_speed_difference(c['actor'], 0.0)
                    # It never brakes for your car: else both would wait for each other.
                    tm.collision_detection(c['actor'], self.ego, False)
                    self.event(t, 'red-light runner released', name=c['name'],
                               ego_to_junction_m=round(d, 1), ego_speed=round(speed, 2))
        for p in self.walkers:
            if p['done']:
                continue
            loc = p['actor'].get_location()
            if p['t_go'] is None:
                tta, d = time_to_arrival(e, speed, p['at'])
                if tta <= p['tta_s']:
                    p['t_go'] = t + p['delay_s']
                    self.event(t, 'walker triggered', name=p['name'],
                               ego_to_crossing_m=round(d, 1), ego_speed=round(speed, 2))
                continue
            if t < p['t_go']:
                continue
            walked = (loc.x - p['start'].x) * p['dir'].x + (loc.y - p['start'].y) * p['dir'].y
            if p.get('t_started') is None:
                p['t_started'] = t
                self.event(t, 'walker starts to cross', name=p['name'])
            if walked >= p['length'] - 0.3:
                p['actor'].apply_control(carla.WalkerControl(speed=0.0))
                p['done'] = True
                self.event(t, 'walker reached the far side', name=p['name'])
            else:
                p['actor'].apply_control(carla.WalkerControl(p['dir'], p['speed']))

    # --- end ---------------------------------------------------------------
    def cleanup(self):
        for a in self.actors:
            try:
                if a.is_alive:
                    a.destroy()
            except RuntimeError:
                pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--scenario', required=True, choices=sorted(SCENARIOS))
    ap.add_argument('--host', default='localhost')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--tm-port', type=int, default=8000,
                    help="the Traffic Manager port of your sensor_manager (YAML: traffic_manager_port)")
    ap.add_argument('--wait', type=float, default=300.0,
                    help='seconds to wait for the ego car to appear')
    ap.add_argument('--out', default=None,
                    help='write the log here (default: final_<scenario>.json)')
    a = ap.parse_args()
    out = a.out or f'final_{a.scenario}.json'

    client = carla.Client(a.host, a.port)
    client.set_timeout(20.0)
    print(f'waiting for the ego car at {a.host}:{a.port} (start gp4_launch.py)', flush=True)
    world, ego = find_ego(client, a.wait)
    if ego is None:
        sys.exit('no vehicle with role_name "ego" appeared: start gp4_launch.py first')
    if SCENARIOS[a.scenario]['cars']:
        # The Traffic Manager lives in your sensor_manager. It exists only if
        # your YAML spawns traffic; without it, this script would start a second one.
        t_end = time.time() + 60
        while len(world.get_actors().filter('vehicle.*')) < 10 and time.time() < t_end:
            time.sleep(1.0)
        if len(world.get_actors().filter('vehicle.*')) < 10:
            sys.exit('fewer than 10 vehicles in the world: set traffic.vehicles: 40 in your YAML')
        time.sleep(3.0)
    sc = Scenario(client, world, ego, a.scenario, a.tm_port)

    # A shell may start this script with SIGINT ignored: handle both signals.
    def stop(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)

    cb = None
    try:
        sc.setup(world.get_snapshot().timestamp.elapsed_seconds)
        w = world.get_weather()
        sc.log['weather'] = {k: getattr(w, k) for k in (
            'cloudiness', 'precipitation', 'precipitation_deposits', 'wetness',
            'wind_intensity', 'fog_density', 'fog_distance', 'sun_altitude_angle')}
        cb = world.on_tick(sc.on_tick)
        gone = 0
        while gone < 3:
            time.sleep(1.0)
            try:
                # Ask again each time: the cached actor of a destroyed car can linger.
                vehicles = client.get_world().get_actors().filter('vehicle.*')
                gone = 0 if any(v.id == ego.id for v in vehicles) else gone + 1
            except RuntimeError:
                gone += 1
    except KeyboardInterrupt:
        pass
    finally:
        if cb is not None:
            try:
                world.remove_on_tick(cb)
            except RuntimeError:
                pass
        sc.cleanup()
        sc.log['last_sim_t'] = round(sc.last_sim_t, 3)
        try:
            with open(out, 'w') as f:
                json.dump(sc.log, f, indent=1)
            print(f'log written to {out}')
        except OSError as exc:
            print(f'could not write the log: {exc}')


if __name__ == '__main__':
    main()
