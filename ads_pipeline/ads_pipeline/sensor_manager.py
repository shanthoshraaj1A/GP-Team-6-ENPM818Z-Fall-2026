#!/usr/bin/env python3
"""
sensor_manager.py  --  GP1 Task 2.

Connects to CARLA, spawns the ego vehicle, attaches the sensor suite, and
republishes every stream on a ROS 2 topic.

This file is a SKELETON. The message-format work is already done for you in
carla_conversions.py; what is left is the part GP1 is actually about:
spawning actors, wiring every attribute to a YAML parameter, publishing a TF
tree, and shutting down cleanly.

Search for TODO. There are nine.
"""

import array
import time

import carla
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, NavSatFix, Imu
from tf2_ros import StaticTransformBroadcaster
import yaml

# GP4: the controller's command, applied at the next tick (lock step).
from ads_msgs.msg import VehicleCmd

# The CARLA-to-ROS conversions already exist, in the package that backs the
# L2 lecture demo. They handle the buffer layouts, the left-handed to
# right-handed axis flip, and the timestamps. Import them; do not rewrite
# them. Run `ros2 run l2_carla_demo carla_bridge` to see them in use.
from l2_carla_demo.conversions import (
    image_to_msg,
    camera_info_msg,
    lidar_to_msg,
    radar_to_msg,
    gnss_to_msg,
    imu_to_msg,
    transform_from_carla,
)

# GP3: the traffic around the car, and the ground truth that grades GP3.
from ads_pipeline import traffic
from ads_pipeline.ground_truth import GroundTruth

EGO_FRAME = 'ego_vehicle'


def time_is_up(sim_now, sim_start, max_sim_s):
    """GP3: True once max_sim_s seconds of simulated time have passed since
    sim_start. A max_sim_s of 0 means no limit: the node runs until Ctrl+C.

    The simulated clock is a sum of 0.05 s steps, so it can sit a hair under
    the limit after the last step; the small margin keeps the drive from
    running one tick long.
    """
    return max_sim_s > 0.0 and sim_now - sim_start >= max_sim_s - 1e-6


def ready_to_tick(last_tick_stamp, last_cmd_stamp, waited_s, timeout_s):
    """GP4 lock step: (tick_now, timed_out).

    Tick once the controller has answered the last tick: its command's stamp
    (the frame it answers) is at or after the last tick's stamp, with a 1 ms
    margin for the stamp's rounding. The first tick needs no answer. If no
    answer has come after timeout_s seconds of waiting, tick anyway and say
    so, so a node that stopped publishing cannot freeze the world.
    """
    if last_tick_stamp is None:
        return True, False
    if last_cmd_stamp is not None and last_cmd_stamp >= last_tick_stamp - 1e-3:
        return True, False
    if waited_s >= timeout_s:
        return True, True
    return False, False


def to_carla_control(cmd):
    """GP4: carla.VehicleControl arguments from an ads_msgs/VehicleCmd.

    VehicleCmd.steer is positive to the LEFT (the map frame's way);
    CARLA's steer is positive to the RIGHT, so the sign flips.
    """
    return {'throttle': min(max(float(cmd.throttle), 0.0), 1.0),
            'steer': min(max(-float(cmd.steer), -1.0), 1.0),
            'brake': min(max(float(cmd.brake), 0.0), 1.0)}


class _ImageInfo:
    """A carla.Image's size and time without its pixels (see camera_msg)."""

    def __init__(self, image):
        self.width, self.height = image.width, image.height
        self.timestamp, self.raw_data = image.timestamp, b''


def camera_msg(image, frame_id):
    """GP4: image_to_msg's message, with the pixels set as an array.array.

    image_to_msg sets msg.data to bytes, and ROS 2 Humble's message class
    then checks every byte in Python: about 325 ms for one 1280x720 frame,
    three cameras per tick, so each lock-step tick took about 1.1 s. An
    array.array('B') is taken as it is (about 2 ms). Header, size, encoding
    and step still come from image_to_msg.
    """
    msg = image_to_msg(_ImageInfo(image), frame_id, Image)
    msg.data = array.array('B', bytes(image.raw_data))
    return msg


class SensorManager(Node):

    def __init__(self):
        super().__init__('sensor_manager')

        # ------------------------------------------------------------------
        # Parameters. Declare everything; read nothing from a literal.
        # ------------------------------------------------------------------
        self.declare_parameter('host', 'localhost')
        self.declare_parameter('port', 2000)
        self.declare_parameter('timeout_s', 10.0)
        self.declare_parameter('synchronous_mode', True)
        self.declare_parameter('fixed_delta_seconds', 0.05)
        self.declare_parameter('town', 'Town01')
        self.declare_parameter('vehicle_blueprint', 'vehicle.tesla.model3')
        self.declare_parameter('spawn_index', 0)
        self.declare_parameter('autopilot', False)
        self.declare_parameter('traffic_manager_port', 8000)
        
        # Declare LiDAR parameters
        self.declare_parameter('lidar.channels', 32)
        self.declare_parameter('lidar.range', 100.0)
        self.declare_parameter('lidar.points_per_second', 56000)
        self.declare_parameter('lidar.rotation_frequency', 10.0)
        self.declare_parameter('lidar.upper_fov', 10.0)
        self.declare_parameter('lidar.lower_fov', -30.0)
        self.declare_parameter('lidar.sensor_tick', 0.1)

        # Declare LiDAR mount parameters
        for axis in ('x', 'y', 'z', 'roll', 'pitch', 'yaw'):
            self.declare_parameter(
                f'mounts.lidar_top.{axis}', 0.0)

        # Declare RADAR parameters
        self.declare_parameter('radar.horizontal_fov', 30.0)
        self.declare_parameter('radar.vertical_fov', 30.0)
        self.declare_parameter('radar.range', 100.0)
        self.declare_parameter('radar.points_per_second', 1000)
        self.declare_parameter('radar.sensor_tick', 0.1)

        # Declare RADAR mount parameters
        for axis in ('x', 'y', 'z', 'roll', 'pitch', 'yaw'):
            self.declare_parameter(
                f'mounts.radar_front.{axis}', 0.0)     

        # Declare GNSS parameters
        self.declare_parameter('gnss.noise_lat_stddev', 0.0)
        self.declare_parameter('gnss.noise_lon_stddev', 0.0)
        self.declare_parameter('gnss.noise_alt_stddev', 0.0)
        self.declare_parameter('gnss.sensor_tick', 0.1)        

        # Declare GNSS mount parameters
        for axis in ('x', 'y', 'z', 'roll', 'pitch', 'yaw'):
            self.declare_parameter(
                f'mounts.gnss_link.{axis}', 0.0) 

        # Declare IMU parameters
        self.declare_parameter('imu.noise_accel_stddev_x', 0.0)
        self.declare_parameter('imu.noise_accel_stddev_y', 0.0)
        self.declare_parameter('imu.noise_accel_stddev_z', 0.0)
        self.declare_parameter('imu.noise_gyro_stddev_x', 0.0)
        self.declare_parameter('imu.noise_gyro_stddev_y', 0.0)
        self.declare_parameter('imu.noise_gyro_stddev_z', 0.0)        
        self.declare_parameter('imu.sensor_tick', 0.01)        

        # Declare IMU mount parameters
        for axis in ('x', 'y', 'z', 'roll', 'pitch', 'yaw'):
            self.declare_parameter(
                f'mounts.imu_link.{axis}', 0.0) 
        
        # Declare camera parameters (RGB, depth, semantic segmentation)
        for group in ('camera', 'depth_camera', 'semseg_camera'):
            self.declare_parameter(f'{group}.width', 1280)
            self.declare_parameter(f'{group}.height', 720)
            self.declare_parameter(f'{group}.fov', 90.0)
            self.declare_parameter(f'{group}.sensor_tick', 0.05)

        # Declare camera mount parameters
        for mount in ('camera_rgb_front', 'camera_depth_front',
                      'camera_semseg_front'):
            for axis in ('x', 'y', 'z', 'roll', 'pitch', 'yaw'):
                self.declare_parameter(f'mounts.{mount}.{axis}', 0.0)

        # Declare GP3 parameters: ground truth, traffic, and a drive that
        # ends by itself after max_sim_s seconds of simulated time
        self.declare_parameter('ground_truth', False)
        self.declare_parameter('ignore_lights', False)
        self.declare_parameter('max_sim_s', 0.0)
        self.declare_parameter('traffic.vehicles', 0)
        self.declare_parameter('traffic.walkers', 0)
        self.declare_parameter('traffic.seed', 818)

        # Declare GP4 parameters: lock step with the controller
        self.declare_parameter('lock_step', False)
        self.declare_parameter('cmd_timeout_s', 2.0)

        # CARLA connection parameters
        self.host = self.get_parameter("host").value
        self.port = self.get_parameter("port").value
        self.timeout_s = self.get_parameter("timeout_s").value

        # Simulation parameters
        self.synchronous_mode = self.get_parameter("synchronous_mode").value
        self.fixed_delta_seconds = self.get_parameter("fixed_delta_seconds").value

        # World parameters
        self.town = self.get_parameter("town").value
        
        # Ego Vehicle parameters
        self.vehicle_blueprint = self.get_parameter("vehicle_blueprint").value
        self.spawn_index = self.get_parameter("spawn_index").value
        self.autopilot = self.get_parameter("autopilot").value
        self.traffic_manager_port = self.get_parameter("traffic_manager_port").value

        # LiDAR Sensor Attribute Parameters
        self.lidar_channels = self.get_parameter("lidar.channels").value
        self.lidar_range = self.get_parameter("lidar.range").value
        self.lidar_points_per_second = self.get_parameter("lidar.points_per_second").value
        self.lidar_rotation_frequency = self.get_parameter("lidar.rotation_frequency").value
        self.lidar_upper_fov = self.get_parameter("lidar.upper_fov").value
        self.lidar_lower_fov = self.get_parameter("lidar.lower_fov").value
        self.lidar_sensor_tick = self.get_parameter("lidar.sensor_tick").value
        
        # LiDAR Mount Attribute Parameters
        self.lidar_top_x = self.get_parameter("mounts.lidar_top.x").value
        self.lidar_top_y = self.get_parameter("mounts.lidar_top.y").value
        self.lidar_top_z = self.get_parameter("mounts.lidar_top.z").value
        self.lidar_top_roll = self.get_parameter("mounts.lidar_top.roll").value
        self.lidar_top_pitch = self.get_parameter("mounts.lidar_top.pitch").value
        self.lidar_top_yaw = self.get_parameter("mounts.lidar_top.yaw").value

        # Radar Sensor Attribute Parameters
        self.radar_horizontal_fov = self.get_parameter("radar.horizontal_fov").value
        self.radar_vertical_fov = self.get_parameter("radar.vertical_fov").value
        self.radar_range = self.get_parameter("radar.range").value
        self.radar_points_per_second = self.get_parameter("radar.points_per_second").value
        self.radar_sensor_tick = self.get_parameter("radar.sensor_tick").value

        # Radar Mount Attribute Parameters
        self.radar_front_x = self.get_parameter("mounts.radar_front.x").value
        self.radar_front_y = self.get_parameter("mounts.radar_front.y").value
        self.radar_front_z = self.get_parameter("mounts.radar_front.z").value
        self.radar_front_roll = self.get_parameter("mounts.radar_front.roll").value
        self.radar_front_pitch = self.get_parameter("mounts.radar_front.pitch").value
        self.radar_front_yaw = self.get_parameter("mounts.radar_front.yaw").value

        # GNSS Attribute Parameters
        self.gnss_noise_lat_stddev = self.get_parameter("gnss.noise_lat_stddev").value
        self.gnss_noise_lon_stddev = self.get_parameter("gnss.noise_lon_stddev").value
        self.gnss_noise_alt_stddev = self.get_parameter("gnss.noise_alt_stddev").value
        self.gnss_sensor_tick = self.get_parameter("gnss.sensor_tick").value

        # GNSS Mount Attribute Parameters
        self.gnss_link_x = self.get_parameter("mounts.gnss_link.x").value
        self.gnss_link_y = self.get_parameter("mounts.gnss_link.y").value
        self.gnss_link_z = self.get_parameter("mounts.gnss_link.z").value
        self.gnss_link_roll = self.get_parameter("mounts.gnss_link.roll").value
        self.gnss_link_pitch = self.get_parameter("mounts.gnss_link.pitch").value
        self.gnss_link_yaw = self.get_parameter("mounts.gnss_link.yaw").value

        # IMU Attribute Parameters
        self.imu_noise_accel_stddev_x = self.get_parameter("imu.noise_accel_stddev_x").value
        self.imu_noise_accel_stddev_y = self.get_parameter("imu.noise_accel_stddev_y").value
        self.imu_noise_accel_stddev_z = self.get_parameter("imu.noise_accel_stddev_z").value
        self.imu_noise_gyro_stddev_x = self.get_parameter("imu.noise_gyro_stddev_x").value
        self.imu_noise_gyro_stddev_y = self.get_parameter("imu.noise_gyro_stddev_y").value
        self.imu_noise_gyro_stddev_z = self.get_parameter("imu.noise_gyro_stddev_z").value
        self.imu_sensor_tick = self.get_parameter("imu.sensor_tick").value

        # IMU Mount Attribute Parameters
        self.imu_link_x = self.get_parameter("mounts.imu_link.x").value
        self.imu_link_y = self.get_parameter("mounts.imu_link.y").value
        self.imu_link_z = self.get_parameter("mounts.imu_link.z").value
        self.imu_link_roll = self.get_parameter("mounts.imu_link.roll").value
        self.imu_link_pitch = self.get_parameter("mounts.imu_link.pitch").value
        self.imu_link_yaw = self.get_parameter("mounts.imu_link.yaw").value

        # GP3 Parameters
        self.ground_truth = self.get_parameter("ground_truth").value
        self.ignore_lights = self.get_parameter("ignore_lights").value
        self.max_sim_s = self.get_parameter("max_sim_s").value
        self.traffic_vehicles = self.get_parameter("traffic.vehicles").value
        self.traffic_walkers = self.get_parameter("traffic.walkers").value
        self.traffic_seed = self.get_parameter("traffic.seed").value

        # GP4 Parameters
        self.lock_step = self.get_parameter("lock_step").value
        self.cmd_timeout_s = self.get_parameter("cmd_timeout_s").value
        # GP4 lock step state: the latest command and its stamp, the last
        # tick's simulated time and wall time, and the counts for the log.
        self.last_cmd = None
        self.last_cmd_stamp = None
        self.last_tick_stamp = None
        self.last_tick_wall = None
        self.ticks = 0
        self.timeouts = 0

        self.actors = []
        self.world = None
        # GP4: set by _tick when max_sim_s is up; main() then stops spinning.
        self.done = False
        # GP3: the ground-truth publisher, made in _setup when ground_truth
        # is true; _tick publishes with it after every tick.
        self.gt = None
        # The server settings as we found them. destroy() restores these, so
        # keep the original around from the moment you change anything.
        self._original_settings = None

        # ------------------------------------------------------------------
        # Connect
        # ------------------------------------------------------------------
        try:
            self.client = carla.Client(
                self.get_parameter('host').value,
                self.get_parameter('port').value)
            self.client.set_timeout(self.get_parameter('timeout_s').value)
            # Load the map explicitly. spawn_index indexes into this map's
            # spawn point list, so inheriting whatever the server had loaded
            # would silently move your vehicle somewhere else.
            self.world = self.client.load_world(
                self.get_parameter('town').value)
        except RuntimeError as exc:
            self.get_logger().error(
                f'No CARLA server at {self.host}:{self.port} ({exc}). Could not connect. '
                'Start CarlaUE4 and check host/port in the YAML.')
            raise

        self.blueprints = self.world.get_blueprint_library()
    
        # Everything from here on changes the server. If any of it fails,
        # hand the server back before the exception propagates; main() never
        # gets a node object to clean up when __init__ raises.
        try:
            self._setup()
        except Exception:
            self.destroy()
            raise

        self.get_logger().info('sensor_manager ready')

    def _setup(self):
        self._original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = self.synchronous_mode
        settings.fixed_delta_seconds = (self.fixed_delta_seconds)
        self.world.apply_settings(settings)
        # ------------------------------------------------------------------
        # Publishers. One per stream, on the topics named in the GP1 table.
        # ------------------------------------------------------------------
        self.pub_rgb = self.create_publisher(
            Image, '/carla/camera/rgb/image', 10)
        self.pub_lidar = self.create_publisher(
            PointCloud2, '/carla/lidar/points', 10)
        self.pub_gnss = self.create_publisher(
            NavSatFix, '/carla/gnss/fix', 10)
        self.pub_imu = self.create_publisher(
            Imu, '/carla/imu/data', 10)
        self.pub_radar = self.create_publisher(
            PointCloud2, '/carla/radar/tracks', 10)
        self.pub_depth = self.create_publisher(
            Image, '/carla/camera/depth/image', 10)
        self.pub_semseg = self.create_publisher(
            Image, '/carla/camera/semseg/image', 10)
        self.tf_static = StaticTransformBroadcaster(self)

        self._spawn_vehicle()
        self._publish_static_tf()
        self._attach_sensors()

        # Taken from Task 3 code block
        if self.autopilot:
            # The Traffic Manager drives autopilot vehicles. With the server in
            # synchronous mode it must be synchronous too, or the vehicle stalls.
            # The Traffic Manager drives autopilot vehicles. With the server in
            # synchronous mode it must be synchronous too, or the vehicle stalls.
            tm_port = self.get_parameter('traffic_manager_port').value
            self.traffic_manager = self.client.get_trafficmanager(tm_port)
            self.traffic_manager.set_synchronous_mode(True)
            self.vehicle.set_autopilot(True, tm_port)
            self.get_logger().info('Autopilot enabled.')

        # GP3: the car's true pose and the true boxes around it. They need
        # the vehicle, so this comes after the spawn.
        # GP4: with lock_step on, it also attaches a collision sensor and
        # publishes the light ahead and the speedometer; the sensor is an
        # actor, so destroy() removes it with the rest.
        if self.ground_truth:
            self.gt = GroundTruth(self, self.world, self.vehicle,
                                  gp4=self.lock_step)
            self.actors.extend(self.gt.actors)
            self.get_logger().info('Ground truth enabled.')

        # GP3: traffic. spawn() returns every actor it made, the walkers'
        # controllers included, so destroy() removes them with the rest.
        # exclude_index keeps the other cars off our own spawn point.
        if self.traffic_vehicles > 0 or self.traffic_walkers > 0:
            tm_port = self.get_parameter('traffic_manager_port').value
            traffic_actors = traffic.spawn(
                self.client, self.world, tm_port, self.traffic_vehicles,
                self.traffic_walkers, self.traffic_seed,
                exclude_index=self.spawn_index)
            self.actors.extend(traffic_actors)
            # spawn() made the Traffic Manager synchronous. Keep the handle,
            # so destroy() hands it back even when autopilot is off.
            self.traffic_manager = self.client.get_trafficmanager(tm_port)
            self.get_logger().info(
                f'Spawned {len(traffic_actors)} traffic actors '
                f'(seed {self.traffic_seed}).')

        # GP3: a car that waits at a red light for half the drive gives the
        # EKF and the tracker little to do.
        if self.ignore_lights and self.autopilot:
            self.traffic_manager.ignore_lights_percentage(self.vehicle, 100.0)
            self.get_logger().info('Ego ignores traffic lights.')

        # GP4: in lock step the controller's command is applied before
        # every tick (see _tick).
        if self.lock_step:
            self.create_subscription(
                VehicleCmd, '/control/vehicle_cmd', self._cmd_callback, 10)
            self.get_logger().info(
                f'Lock step on: ticks wait for /control/vehicle_cmd '
                f'(timeout {self.cmd_timeout_s:.1f} s).')

        if self.get_parameter('synchronous_mode').value:
            dt = self.get_parameter('fixed_delta_seconds').value
            # GP3: max_sim_s counts from here (see _tick).
            self.sim_start = self.world.get_snapshot().timestamp.elapsed_seconds
            # GP4: in lock step the timer only polls, every 5 ms; _tick
            # ticks when the controller has answered the last tick.
            self.timer = self.create_timer(0.005 if self.lock_step else dt,
                                           self._tick)

    # Taken from the Task 2 code block
    def _mount(self, name):
        """The carla.Transform for mounts.<name> in the YAML."""
        m = {k.split('.')[-1]: v.value for k, v in
             self.get_parameters_by_prefix(f'mounts.{name}').items()}
        return carla.Transform(
            carla.Location(x=m['x'], y=m['y'], z=m['z']),
            carla.Rotation(roll=m['roll'], pitch=m['pitch'],
                           yaw=m['yaw']))
    
    # ----------------------------------------------------------------------
    def _spawn_vehicle(self):
        """Spawn the ego vehicle at the configured spawn point."""

        bp_name = self.get_parameter('vehicle_blueprint').value
        bp = self.blueprints.find(bp_name)
        # Final Report: final_scenario.py finds our car by role_name 'ego'.
        bp.set_attribute('role_name', 'ego')
        idx = self.get_parameter('spawn_index').value
        spawn = self.world.get_map().get_spawn_points()[idx]
        self.vehicle = self.world.try_spawn_actor(bp, spawn)
        if self.vehicle is None:
            raise RuntimeError(f'spawn point {idx} is occupied')
        self.actors.append(self.vehicle)
        self.get_logger().info(
            f'Spawned {bp_name} at spawn point {idx}.')

    # ----------------------------------------------------------------------
    def _publish_static_tf(self):
        """Publish the sensor mounts as a static TF tree.

        RViz2 cannot draw a point cloud and a camera image in the same scene
        until it knows where those sensors sit relative to each other. Skip
        this and Task 4 shows "Fixed Frame does not exist" and nothing else.
        """
        now = self.world.get_snapshot().timestamp.elapsed_seconds
        lidar_transform = transform_from_carla(self._mount('lidar_top'), EGO_FRAME, 'lidar_top', now)
        radar_transform = transform_from_carla(self._mount('radar_front'), EGO_FRAME, 'radar_front', now)
        gnss_transform = transform_from_carla(self._mount('gnss_link'), EGO_FRAME, 'gnss_link', now)
        imu_transform = transform_from_carla(self._mount('imu_link'), EGO_FRAME, 'imu_link', now)      
        camera_transforms = [
            transform_from_carla(self._mount(name), EGO_FRAME, name, now)
            for name in ('camera_rgb_front', 'camera_depth_front',
                         'camera_semseg_front')]
        self.tf_static.sendTransform([
            lidar_transform,
            radar_transform,
            gnss_transform,
            imu_transform,
            *camera_transforms,
        ])

    # ----------------------------------------------------------------------
    def _attach_sensors(self):
        """Attach every sensor in the suite to the ego vehicle."""
        self._attach_rgb_camera()
        self._attach_depth_camera()
        self._attach_semseg_camera()
        self._attach_lidar()
        self._attach_radar()
        self._attach_gnss()
        self._attach_imu()                

    def _attach_camera(self, blueprint_id, group, mount_name, callback):
        """Attach one camera. Attributes and mount come from the YAML."""
        bp = self.blueprints.find(blueprint_id)
        bp.set_attribute('image_size_x', str(self.get_parameter(f'{group}.width').value))
        bp.set_attribute('image_size_y', str(self.get_parameter(f'{group}.height').value))
        bp.set_attribute('fov', str(self.get_parameter(f'{group}.fov').value))
        bp.set_attribute('sensor_tick', str(self.get_parameter(f'{group}.sensor_tick').value))

        sensor = self.world.spawn_actor(
            bp, self._mount(mount_name), attach_to=self.vehicle,
            attachment_type=carla.AttachmentType.Rigid)
        sensor.listen(callback)
        self.actors.append(sensor)

    def _attach_rgb_camera(self):
        # Attach the RGB camera to the ego vehicle.
        self._attach_camera('sensor.camera.rgb', 'camera',
                            'camera_rgb_front', self._rgb_callback)
        self.get_logger().info("RGB camera sensor attached.")

    def _attach_depth_camera(self):
        # Attach the depth camera. Same mount as RGB, so pixel-aligned.
        self._attach_camera('sensor.camera.depth', 'depth_camera',
                            'camera_depth_front', self._depth_callback)
        self.get_logger().info("Depth camera sensor attached.")

    def _attach_semseg_camera(self):
        # Attach the semantic segmentation camera. Same mount as RGB.
        self._attach_camera('sensor.camera.semantic_segmentation',
                            'semseg_camera', 'camera_semseg_front',
                            self._semseg_callback)
        self.get_logger().info("Semantic segmentation camera sensor attached.")

    def _attach_lidar(self):
        # Attach the LiDAR sensor to the ego vehicle.
        bp = self.blueprints.find('sensor.lidar.ray_cast')
        bp.set_attribute('channels', str(self.lidar_channels))
        bp.set_attribute('range', str(self.lidar_range))
        bp.set_attribute('points_per_second', str(self.lidar_points_per_second))
        bp.set_attribute('rotation_frequency', str(self.lidar_rotation_frequency))
        bp.set_attribute('upper_fov', str(self.lidar_upper_fov))
        bp.set_attribute('lower_fov', str(self.lidar_lower_fov))
        bp.set_attribute('sensor_tick', str(self.lidar_sensor_tick))

        mount = carla.Transform(
            carla.Location(x=self.lidar_top_x, z=self.lidar_top_z),
            carla.Rotation())
        
        sensor = self.world.spawn_actor(
            bp, mount, attach_to=self.vehicle,
            attachment_type=carla.AttachmentType.Rigid)
        
        sensor.listen(self._lidar_callback)
        self.actors.append(sensor)
        self.get_logger().info("LiDAR sensor attached.")

    def _attach_radar(self):
        # Attach the Radar sensor to the ego vehicle.
        bp = self.blueprints.find('sensor.other.radar')
        bp.set_attribute('horizontal_fov', str(self.radar_horizontal_fov))
        bp.set_attribute('vertical_fov', str(self.radar_vertical_fov))
        bp.set_attribute('range', str(self.radar_range))
        bp.set_attribute('sensor_tick', str(self.radar_sensor_tick))

        mount = carla.Transform(
            carla.Location(x=self.radar_front_x, z=self.radar_front_z),
            carla.Rotation())

        sensor = self.world.spawn_actor(
            bp, mount, attach_to=self.vehicle,
            attachment_type=carla.AttachmentType.Rigid)

        sensor.listen(self._radar_callback)
        self.actors.append(sensor)
        self.get_logger().info("Radar sensor attached.")

    def _attach_gnss(self):
        # Attach the GNSS to the ego vehicle.
        bp = self.blueprints.find('sensor.other.gnss')
        bp.set_attribute('noise_lat_stddev', str(self.gnss_noise_lat_stddev))
        bp.set_attribute('noise_lon_stddev', str(self.gnss_noise_lon_stddev))
        bp.set_attribute('noise_alt_stddev', str(self.gnss_noise_alt_stddev))
        bp.set_attribute('sensor_tick', str(self.gnss_sensor_tick))

        mount = carla.Transform(
            carla.Location(x=self.gnss_link_x, y=self.gnss_link_y, z=self.gnss_link_z),
            carla.Rotation())

        sensor = self.world.spawn_actor(
            bp, mount, attach_to=self.vehicle,
            attachment_type=carla.AttachmentType.Rigid)

        sensor.listen(self._gnss_callback)
        self.actors.append(sensor)
        self.get_logger().info("GNSS sensor attached.")

    def _attach_imu(self):
        # Attach the IMU to the ego vehicle.
        bp = self.blueprints.find('sensor.other.imu')
        bp.set_attribute('noise_accel_stddev_x', str(self.imu_noise_accel_stddev_x))
        bp.set_attribute('noise_accel_stddev_y', str(self.imu_noise_accel_stddev_y))
        bp.set_attribute('noise_accel_stddev_z', str(self.imu_noise_accel_stddev_z))
        bp.set_attribute('noise_gyro_stddev_x', str(self.imu_noise_gyro_stddev_x))
        bp.set_attribute('noise_gyro_stddev_y', str(self.imu_noise_gyro_stddev_y))
        bp.set_attribute('noise_gyro_stddev_z', str(self.imu_noise_gyro_stddev_z))        
        bp.set_attribute('sensor_tick', str(self.imu_sensor_tick))

        mount = carla.Transform(
            carla.Location(x=self.imu_link_x, y=self.imu_link_y, z=self.imu_link_z),
            carla.Rotation())

        sensor = self.world.spawn_actor(
            bp, mount, attach_to=self.vehicle,
            attachment_type=carla.AttachmentType.Rigid)

        sensor.listen(self._imu_callback)
        self.actors.append(sensor)
        self.get_logger().info("IMU sensor attached.")

    def _rgb_callback(self, measurement):
        """Republish one camera frame.

        Note what image_to_msg does NOT do: it never touches the wall clock.
        The timestamp comes off the measurement, because that records when
        the data was captured rather than when Python got round to the
        callback. Task 3's timing analysis is meaningless otherwise.
        """
        self.pub_rgb.publish(camera_msg(measurement, 'camera_rgb_front'))

    def _depth_callback(self, measurement):
        # Viewable grey image instead of the raw 24-bit depth encoding.
        measurement.convert(carla.ColorConverter.LogarithmicDepth)
        self.pub_depth.publish(camera_msg(measurement, 'camera_depth_front'))

    def _semseg_callback(self, measurement):
        # Colour image instead of near-black class tags.
        measurement.convert(carla.ColorConverter.CityScapesPalette)
        self.pub_semseg.publish(camera_msg(measurement, 'camera_semseg_front'))

    def _lidar_callback(self, measurement):
        # Republish one LiDAR frame.
        self.pub_lidar.publish(lidar_to_msg(measurement, 'lidar_top'))

    def _radar_callback(self, measurement):
        # Republish one Radar frame.
        self.pub_radar.publish(radar_to_msg(measurement, 'radar_front'))
        
    def _gnss_callback(self, measurement):
        """ Republish one GNSS measurement. """
        self.pub_gnss.publish(gnss_to_msg(measurement, 'gnss_link'))        

    def _imu_callback(self, measurement):
        """ Republish one IMU measurement. """
        self.pub_imu.publish(imu_to_msg(measurement, 'imu_link'))  

    # ----------------------------------------------------------------------
    def _cmd_callback(self, msg):
        """GP4: keep the latest command; its stamp is the frame it answers."""
        self.last_cmd = msg
        self.last_cmd_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _tick(self):
        """Advance the simulation by one step. Synchronous mode only."""
        if self.lock_step:
            # GP4: wait until the controller has answered the last tick, or
            # cmd_timeout_s has passed (then tick anyway and log it).
            waited = (0.0 if self.last_tick_wall is None
                      else time.monotonic() - self.last_tick_wall)
            tick_now, timed_out = ready_to_tick(
                self.last_tick_stamp, self.last_cmd_stamp, waited,
                self.cmd_timeout_s)
            if not tick_now:
                return
            if timed_out:
                self.timeouts += 1
                self.get_logger().warn(
                    f'Lock step: no /control/vehicle_cmd for the tick at '
                    f'{self.last_tick_stamp:.3f} s after {waited:.2f} s; ticking '
                    f'anyway (timeout {self.timeouts})')
            if self.last_cmd is not None:
                self.vehicle.apply_control(
                    carla.VehicleControl(**to_carla_control(self.last_cmd)))

        self.world.tick()
        sim_now = self.world.get_snapshot().timestamp.elapsed_seconds
        if self.lock_step:
            self.last_tick_stamp = sim_now
            self.last_tick_wall = time.monotonic()
            self.ticks += 1

        # GP3: publish the truth right after the tick, with the tick's time,
        # so it carries the same stamp as the sensor data of this tick.
        if self.gt is not None:
            self.gt.publish(sim_now)

        # GP3: after max_sim_s of simulated time, stop ticking and shut the
        # node down, so a recording of the drive ends by itself.
        # GP4: by a flag that main() checks. rclpy.try_shutdown() here, inside
        # the timer's own callback, waited for that callback to end and hung
        # the node (found in the first GP4 run that reached its duration).
        if time_is_up(sim_now, self.sim_start, self.max_sim_s):
            self.get_logger().info(
                f'{self.max_sim_s:.1f} s of simulated time done; shutting down.')
            self.timer.cancel()
            self.done = True

    # ----------------------------------------------------------------------
    def destroy(self):
        """Destroy every actor and hand the server back as we found it."""
        if self.lock_step:
            self.get_logger().info(
                f'Lock step: {self.timeouts} timeouts in {self.ticks} ticks')
        self.get_logger().info(f'destroying {len(self.actors)} actors')

        for actor in reversed(self.actors):
            try:
                if isinstance(actor, carla.Sensor) and actor.is_listening:
                    actor.stop()
                # GP3: a walker's AI controller has to be stopped before it
                # is destroyed.
                if actor.type_id == 'controller.ai.walker':
                    actor.stop()
            except RuntimeError:
                pass
            if actor is not None and actor.is_alive:
                actor.destroy()
        self.actors.clear()

        # From Task 3: Restore Traffic Manager settings
        if getattr(self, 'traffic_manager', None) is not None:
            self.traffic_manager.set_synchronous_mode(False)

        # Hand the clock back. Left in synchronous mode with nothing ticking
        # it, the server looks frozen to the next client.
        if self.world is not None and self._original_settings is not None:
            self.world.apply_settings(self._original_settings)
            self._original_settings = None


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SensorManager()
        # Spin until Ctrl+C or until _tick says the drive's time is up; then
        # destroy() runs with rclpy still up, so the sensors stop before
        # their callbacks can publish on a shut-down context.
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        while rclpy.ok() and not node.done:
            executor.spin_once(timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
