#!/usr/bin/env python3
"""PiKA ROS 2 Humble: select, inspect and record one of the two measured Sense units."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE = Path(os.environ.get("PIKA_WORKSPACE", Path.cwd()))
DEVICE_CONFIG = WORKSPACE / "scripts" / "device_config.json"
SENSE_ROLES = {
    "left_sense": "l",
    "right_sense": "r",
}
RGB = "/camera/color/image_raw"
FISH = "/camera_fisheye/color/image_raw"
DEPTH = "/camera/aligned_depth_to_color/image_raw"
INFOS = [t.rsplit("/", 1)[0] + "/camera_info" for t in (RGB, FISH, DEPTH)]
POSE = "/pika_pose"
GRIP = "/gripper/data"
STATUS = "/pika_localization_status"
STREAMS = [("camera/color/pikaDepthCamera", "*.jpg"),
           ("camera/color/pikaFisheyeCamera", "*.jpg"),
           ("camera/depth/pikaDepthCamera", "*.png"),
           ("localization/pose/pika", "*.json"), ("gripper/encoder/pika", "*.json")]


def read(path):
    return path.read_text().strip() if path.is_file() else ""


def ids(path):
    return read(path / "idVendor"), read(path / "idProduct")


def only(items, label):
    items = list(items)
    if len(items) != 1:
        raise RuntimeError(f"{label}: expected exactly one candidate, got {items}")
    return items[0]


def load_role(role):
    try:
        config = json.loads(DEVICE_CONFIG.read_text())
        values = config["roles"][role]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise RuntimeError(f"Cannot read configured role {role}: {error}") from error
    required = ("d405_serial", "fisheye", "serial", "tracker", "serial_port", "fisheye_port")
    missing = [key for key in required if not values.get(key)]
    if missing:
        raise RuntimeError(f"{role} is incomplete in {DEVICE_CONFIG}: {missing}")
    return values


def resolved_device(path):
    path = Path(path)
    if not path.exists():
        raise RuntimeError(f"Configured device path does not exist: {path}")
    return path.resolve()


def devices(role):
    if role not in SENSE_ROLES:
        raise RuntimeError(f"Unknown Sense role: {role}")
    values = load_role(role)
    video = Path(f"/dev/video{values['fisheye_port']}")
    port = Path(values["serial_port"])
    resolved_device(video)
    resolved_device(port)
    fisheye_device = values["fisheye"].removeprefix("fisheye:").split(":", 1)[0]
    serial_device = values["serial"].removeprefix("serial:").split(":", 1)[0]
    usb = Path("/sys/bus/usb/devices")
    trackers = [
        p.resolve()
        for p in usb.iterdir()
        if ids(p) == ("28de", "2300") and read(p / "serial") == values["tracker"]
    ]
    candidates = []
    for tracker in trackers:
        for hub in tracker.parents:
            if hub.name.startswith("usb") or read(hub / "bDeviceClass").lower() != "09":
                continue
            fish = [p.resolve() for p in hub.iterdir() if p.name == fisheye_device]
            tty = [p.resolve() for p in hub.iterdir() if p.name == serial_device]
            if fish and tty:
                candidates.append((tracker, hub.resolve()))
                break
    tracker, hub = only(candidates, f"{role} configured Tracker hub")
    real_sense = subprocess.run(
        ["rs-enumerate-devices", "-s"], text=True, capture_output=True, check=False
    )
    if real_sense.returncode or values["d405_serial"] not in real_sense.stdout:
        raise RuntimeError(f"Configured D405 is not connected: {values['d405_serial']}")
    return dict(
        sense=role,
        d405=values["d405_serial"],
        tracker=read(tracker / "serial"),
        side=SENSE_ROLES[role],
        hub=str(hub),
        d405_usb="",
        tty=str(port),
        video=str(video),
        fisheye=values["fisheye"],
        serial=values["serial"],
    )


def start(d):
    from ament_index_python.packages import get_package_share_directory as share
    from launch import LaunchDescription, LaunchService
    from launch.actions import ExecuteProcess, IncludeLaunchDescription
    from launch.launch_description_sources import PythonLaunchDescriptionSource
    from launch_ros.actions import Node

    rs = Path(share("realsense2_camera")) / "launch/rs_launch.py"
    fish = Path(share("sensor_tools")) / "scripts/usb_camera.py"
    rs_args = dict(camera_namespace="/", camera_name="camera", serial_no="_" + d["d405"],
                   enable_color="true", enable_depth="true", **{"align_depth.enable": "true"})
    camera = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(rs)),
                                      launch_arguments=rs_args.items())
    # Run the installed Python file directly so its archived executable bit is irrelevant.
    fisheye = ExecuteProcess(cmd=["/usr/bin/python3", str(fish), "--ros-args",
        "-r", "__node:=camera_fisheye", "-p", "camera_port:=" + Path(d["video"]).name[5:],
        "-p", "camera_frame_id:=camera_fisheye_link",
        "-r", "/camera_rgb/color/image_raw:=" + FISH,
        "-r", "/camera_rgb/color/camera_info:=" + INFOS[1]], output="screen")
    encoder = Node(package="sensor_tools", executable="serial_gripper_imu",
        name="serial_gripper_imu", parameters=[{"serial_port": d["tty"], "joint_name": "center_joint"}],
        remappings=[("/data_capture_status", "/data_tools_dataCapture/status"),
                    ("/localization_status", STATUS),
                    ("/teleop_status", "/teleop_status"),
                    ("/arm_control_status", "/arm_control_status")], output="screen")
    locator_parameters = {"left_hand_code": "", "right_hand_code": ""}
    locator_parameters[{"l": "left_hand_code", "r": "right_hand_code"}[d["side"]]] = d["tracker"]
    locator = Node(package="pika_locator", executable="pika_double_locator_node",
        name="pika_double_locator", parameters=[locator_parameters],
        remappings=[(POSE + "_" + d["side"], POSE), (STATUS + "_" + d["side"], STATUS)],
        output="screen")
    service = LaunchService()
    service.include_launch_description(LaunchDescription([camera, fisheye, encoder, locator]))
    return service.run()


def verify(d):
    import rclpy
    from data_msgs.msg import Gripper
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import Image, CameraInfo
    from std_msgs.msg import Bool
    from rclpy.qos import qos_profile_sensor_data
    from realsense2_camera_msgs.srv import DeviceInfo
    from rcl_interfaces.srv import GetParameters

    rclpy.init()
    node = rclpy.create_node("selected_sense_check")
    def call(service, kind, request):
        client = node.create_client(kind, service)
        if not client.wait_for_service(timeout_sec=5):
            raise RuntimeError(f"Service missing: {service}")
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=5)
        if not future.done() or future.result() is None:
            raise RuntimeError(f"No response: {service}")
        return future.result()

    try:
        info = call("/camera/device_info", DeviceInfo, DeviceInfo.Request())
        if info.serial_number != d["d405"]:
            raise RuntimeError(f"Wrong D405: {info.serial_number}, {info.physical_port}")
        tracker_parameter = {"l": "left_hand_code", "r": "right_hand_code"}[d["side"]]
        params = [("serial_gripper_imu", "serial_port", d["tty"]),
                  ("camera_fisheye", "camera_port", int(Path(d["video"]).name[5:])),
                  ("pika_double_locator", tracker_parameter, d["tracker"])]
        for name, param, expected in params:
            value = call("/" + name + "/get_parameters", GetParameters,
                         GetParameters.Request(names=[param])).values[0]
            actual = value.integer_value if isinstance(expected, int) else value.string_value
            if actual != expected:
                raise RuntimeError(f"{name}.{param}: expected {expected}, received {actual}")
        types = {RGB: Image, FISH: Image, DEPTH: Image, POSE: PoseStamped, GRIP: Gripper,
                 STATUS: Bool, **{t: CameraInfo for t in INFOS}}
        valid = set()
        def receiver(topic):
            def receive(msg):
                if topic == STATUS and not msg.data:
                    valid.discard(topic)
                elif topic in (RGB, FISH, DEPTH) and not len(msg.data):
                    valid.discard(topic)
                else:
                    valid.add(topic)
            return receive
        subs = [node.create_subscription(kind, t, receiver(t), qos_profile_sensor_data)
                for t, kind in types.items()]
        end = time.monotonic() + 15
        while time.monotonic() < end and len(valid) < len(types):
            rclpy.spin_once(node, timeout_sec=0.2)
        if set(types) != valid:
            raise RuntimeError(f"No valid sample or tracker not ready: {sorted(set(types) - valid)}")
        for t in types:
            if node.count_publishers(t) != 1:
                raise RuntimeError(f"{t}: expected one publisher, got {node.count_publishers(t)}")
        # Distinguish our selected-side remap from a stale single/split locator.
        for t in [POSE, STATUS]:
            publisher = only(node.get_publishers_info_by_topic(t), t)
            if publisher.node_name != "pika_double_locator" or node.count_publishers(t + "_" + d["side"]):
                raise RuntimeError(f"Unexpected locator or remap for {t}")
        print("PASS: D405 serial/USB path, node parameters, 5 streams, 3 CameraInfo and tracker status.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


def record(d, directory, index):
    from ament_index_python.packages import get_package_share_directory
    import yaml

    if index < 0:
        raise ValueError("Episode index must be nonnegative")
    cfg = Path(get_package_share_directory("data_tools")) / "config/single_pika_data_params.yaml"
    data = yaml.safe_load(cfg.read_text())["/**"]["ros__parameters"]["dataInfo"]
    groups = [(data["camera"]["color"], [RGB, FISH], INFOS[:2]),
              (data["camera"]["depth"], [DEPTH], INFOS[2:]),
              (data["localization"]["pose"], [POSE], []),
              (data["gripper"]["encoder"], [GRIP], [])]
    for group, topics, infos in groups:
        if group["topics"] != topics or (infos and group["configTopics"] != infos):
            raise RuntimeError(f"Unexpected installed capture configuration: {cfg}")
    directory.mkdir(parents=True, exist_ok=True)
    ep = directory / f"episode{index}"
    with (directory / ".sense-capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = directory / f"episode{index}.devices.json"
        if ep.exists() or manifest.exists():
            raise RuntimeError(f"Episode already used: {ep}; choose a new index")
        verify(d)
        manifest.write_text(json.dumps(d, indent=2) + "\n")
        result = subprocess.run(["ros2", "run", "data_tools", "data_tools_dataCapture",
              "--ros-args", "--params-file", str(cfg), "-p", "useService:=false",
              "-p", "datasetDir:=" + str(directory), "-p", f"episodeIndex:={index}",
              "-p", "hz:=20", "-p", "timeout:=5"])
        if result.returncode:
            raise RuntimeError(f"Recorder exit {result.returncode}; inspect {ep}")
        empty = []
        for folder, pattern in STREAMS:
            count = sum(p.name != "config.json" for p in (ep / folder).glob(pattern))
            print(f"{count:6} {folder}")
            if not count:
                empty.append(folder)
        if empty:
            raise RuntimeError(f"Missing saved samples: {empty}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inspect", "start", "verify", "record"])
    parser.add_argument("sense", choices=SENSE_ROLES)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--episode", type=int)
    args = parser.parse_args()
    if args.action == "record" and (args.dataset is None or args.episode is None):
        parser.error("record requires --dataset and --episode")
    d = devices(args.sense)
    print(json.dumps(d, indent=2), flush=True)
    if args.action == "start":
        return start(d)
    if args.action == "verify":
        verify(d)
    if args.action == "record":
        record(d, args.dataset.expanduser().resolve(), args.episode)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
