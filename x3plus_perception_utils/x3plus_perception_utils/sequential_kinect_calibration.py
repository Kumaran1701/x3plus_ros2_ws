#!/usr/bin/env python3

"""Capture paired Astra/Kinect ChArUco views across a physical camera swap.

For each sample ID, capture the board with the Astra, swap cameras without
moving the robot or board, then capture it with the Kinect. Run ``solve`` after
capturing all pairs to write the base_link -> camera_base transform.
"""

import argparse
import logging
import math
import re
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener
from tf_transformations import quaternion_from_matrix, quaternion_matrix


LOGGER = logging.getLogger("sequential_kinect_calibration")
DEFAULT_OUTPUT_DIR = Path("kinect_calibration_samples")


def transform_msg_to_matrix(transform_msg):
    translation = transform_msg.transform.translation
    rotation = transform_msg.transform.rotation
    matrix = quaternion_matrix([rotation.x, rotation.y, rotation.z, rotation.w])
    matrix[:3, 3] = [translation.x, translation.y, translation.z]
    return matrix


def make_charuco_board(settings):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    try:
        return cv2.aruco.CharucoBoard(
            (settings["squares_x"], settings["squares_y"]),
            settings["square_length"],
            settings["marker_length"],
            dictionary,
        ), dictionary
    except (AttributeError, TypeError):
        board = cv2.aruco.CharucoBoard_create(
            settings["squares_x"],
            settings["squares_y"],
            settings["square_length"],
            settings["marker_length"],
            dictionary,
        )
        return board, dictionary


def detect_board_pose(image, camera_matrix, distortion, board, dictionary):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    parameters = cv2.aruco.DetectorParameters()

    if hasattr(cv2.aruco, "ArucoDetector"):
        marker_corners, marker_ids, _ = cv2.aruco.ArucoDetector(
            dictionary, parameters
        ).detectMarkers(gray)
    else:
        marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(
            gray, dictionary, parameters=parameters
        )

    if marker_ids is None or len(marker_ids) < 4:
        raise ValueError("fewer than four ArUco markers detected")

    corner_count, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners,
        marker_ids,
        gray,
        board,
        cameraMatrix=camera_matrix,
        distCoeffs=distortion,
    )
    if corner_count is None or corner_count < 6 or charuco_ids is None:
        raise ValueError("fewer than six ChArUco corners detected")

    board_corners = np.asarray(board.getChessboardCorners(), dtype=np.float32)
    object_points = board_corners[charuco_ids.flatten()]
    image_points = np.asarray(charuco_corners, dtype=np.float32).reshape(-1, 2)
    success, rotation_vector, translation_vector = cv2.solvePnP(
        object_points,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        raise ValueError("solvePnP failed")

    rotation, _ = cv2.Rodrigues(rotation_vector)
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = translation_vector.reshape(3)
    return pose


class CaptureNode(Node):
    def __init__(self, args):
        super().__init__("sequential_kinect_calibration_capture")
        self.args = args
        self.bridge = CvBridge()
        self.latest_image = None
        self.latest_info = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(
            Image, args.image_topic, self.image_callback, qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo, args.info_topic, self.info_callback, qos_profile_sensor_data
        )

    def image_callback(self, message):
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(
                message, desired_encoding="bgr8"
            )
        except Exception as error:
            self.get_logger().error(f"Could not convert image: {error}")

    def info_callback(self, message):
        self.latest_info = message

    def capture(self):
        if self.latest_image is None or self.latest_info is None:
            self.get_logger().warning("Waiting for both image and CameraInfo messages")
            return False

        camera_frame = self.latest_info.header.frame_id
        if not camera_frame:
            self.get_logger().error("CameraInfo has an empty frame_id")
            return False

        if self.args.camera == "astra":
            parent_frame = self.args.base_frame
            child_frame = camera_frame
        else:
            parent_frame = self.args.camera_base_frame
            child_frame = camera_frame

        try:
            transform = self.tf_buffer.lookup_transform(
                parent_frame,
                child_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=2.0),
            )
        except TransformException as error:
            self.get_logger().error(
                f"TF {parent_frame} <- {child_frame} unavailable: {error}"
            )
            return False

        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"sample_{self.args.sample_id}_{self.args.camera}"
        image_path = output_dir / f"{stem}.png"
        metadata_path = output_dir / f"{stem}.yaml"
        if not self.args.overwrite and (image_path.exists() or metadata_path.exists()):
            self.get_logger().error(
                f"{stem} already exists; choose another sample ID or pass --overwrite"
            )
            return False

        if not cv2.imwrite(str(image_path), self.latest_image):
            self.get_logger().error(f"Could not save image to {image_path}")
            return False

        settings = {
            "squares_x": self.args.squares_x,
            "squares_y": self.args.squares_y,
            "square_length": self.args.square_length,
            "marker_length": self.args.marker_length,
            "dictionary": "DICT_4X4_50",
        }
        metadata = {
            "camera": self.args.camera,
            "sample_id": self.args.sample_id,
            "image": image_path.name,
            "frame_id": camera_frame,
            "camera_matrix": np.asarray(self.latest_info.k).reshape(3, 3).tolist(),
            "distortion": list(self.latest_info.d),
            "transform_parent_frame": parent_frame,
            "transform_child_frame": child_frame,
            "parent_from_child": transform_msg_to_matrix(transform).tolist(),
            "board": settings,
        }
        with metadata_path.open("w", encoding="utf-8") as metadata_file:
            yaml.safe_dump(metadata, metadata_file, sort_keys=False)

        self.get_logger().info(f"Saved {self.args.camera} sample {self.args.sample_id}")
        self.get_logger().info(f"Image: {image_path}")
        return True


def run_capture(args):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.sample_id):
        raise ValueError("sample ID may contain only letters, numbers, '_' and '-'")

    if args.image_topic is None:
        args.image_topic = (
            "/camera/color/image_raw"
            if args.camera == "astra"
            else "/rgb/image_raw"
        )
    if args.info_topic is None:
        args.info_topic = (
            "/camera/color/camera_info"
            if args.camera == "astra"
            else "/rgb/camera_info"
        )

    rclpy.init(args=[])
    node = CaptureNode(args)
    LOGGER.info("SPACE captures the current frame; Q exits without capturing")
    captured = False
    try:
        while rclpy.ok() and not captured:
            rclpy.spin_once(node, timeout_sec=0.03)
            if node.latest_image is not None:
                preview = node.latest_image.copy()
                cv2.putText(
                    preview,
                    f"{args.camera.upper()} | sample {args.sample_id} | SPACE capture | Q quit",
                    (16, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Sequential Kinect calibration", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                captured = node.capture()
            elif key == ord("q"):
                break
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    if not captured:
        LOGGER.info("No sample captured")


def load_capture(directory, sample_id, camera):
    stem = f"sample_{sample_id}_{camera}"
    metadata_path = directory / f"{stem}.yaml"
    with metadata_path.open("r", encoding="utf-8") as metadata_file:
        metadata = yaml.safe_load(metadata_file)
    image = cv2.imread(str(directory / metadata["image"]), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image for {stem}")
    return image, metadata


def average_transforms(transforms):
    translations = np.asarray([matrix[:3, 3] for matrix in transforms])
    quaternions = []
    for matrix in transforms:
        quaternion = quaternion_from_matrix(matrix)
        if quaternions and np.dot(quaternion, quaternions[0]) < 0:
            quaternion = -quaternion
        quaternions.append(quaternion)

    mean_quaternion = np.mean(quaternions, axis=0)
    mean_quaternion /= np.linalg.norm(mean_quaternion)
    mean_transform = quaternion_matrix(mean_quaternion)
    mean_transform[:3, 3] = np.mean(translations, axis=0)
    return mean_transform, translations


def run_solve(args):
    directory = Path(args.input_dir)
    astra_metadata = sorted(directory.glob("sample_*_astra.yaml"))
    sample_ids = [path.name[len("sample_") : -len("_astra.yaml")] for path in astra_metadata]
    transforms = []
    board_settings = None
    camera_base_from_kinect_optical = None

    for sample_id in sample_ids:
        try:
            astra_image, astra = load_capture(directory, sample_id, "astra")
            kinect_image, kinect = load_capture(directory, sample_id, "kinect")
        except FileNotFoundError:
            LOGGER.warning("Skipping sample %s: missing paired capture", sample_id)
            continue

        if astra["board"] != kinect["board"]:
            raise ValueError(f"Board settings differ in sample {sample_id}")
        if board_settings is None:
            board_settings = astra["board"]
        elif astra["board"] != board_settings:
            raise ValueError("Board settings differ between samples")

        base_frame = astra["transform_parent_frame"]
        if base_frame != args.base_frame:
            raise ValueError(
                f"Astra sample {sample_id} uses parent frame {base_frame}, "
                f"expected {args.base_frame}"
            )
        if kinect["transform_parent_frame"] != args.camera_base_frame:
            raise ValueError(
                f"Kinect sample {sample_id} must save "
                f"{args.camera_base_frame} <- optical-frame TF"
            )

        board, dictionary = make_charuco_board(board_settings)
        astra_pose = detect_board_pose(
            astra_image,
            np.asarray(astra["camera_matrix"], dtype=np.float64),
            np.asarray(astra["distortion"], dtype=np.float64),
            board,
            dictionary,
        )
        kinect_pose = detect_board_pose(
            kinect_image,
            np.asarray(kinect["camera_matrix"], dtype=np.float64),
            np.asarray(kinect["distortion"], dtype=np.float64),
            board,
            dictionary,
        )

        base_from_astra_optical = np.asarray(astra["parent_from_child"], dtype=float)
        camera_base_from_kinect_optical = np.asarray(
            kinect["parent_from_child"], dtype=float
        )
        base_from_kinect_optical = (
            base_from_astra_optical @ astra_pose @ np.linalg.inv(kinect_pose)
        )
        base_from_camera_base = (
            base_from_kinect_optical @ np.linalg.inv(camera_base_from_kinect_optical)
        )
        transforms.append(base_from_camera_base)
        LOGGER.info("Processed sample %s", sample_id)

    if len(transforms) < args.min_samples:
        raise ValueError(
            f"Need at least {args.min_samples} valid paired samples; "
            f"found {len(transforms)}"
        )

    mean_transform, translations = average_transforms(transforms)
    translation_std = np.std(translations, axis=0)
    rotation_errors = []
    for transform in transforms:
        relative_rotation = mean_transform[:3, :3].T @ transform[:3, :3]
        cosine = np.clip((np.trace(relative_rotation) - 1.0) / 2.0, -1.0, 1.0)
        rotation_errors.append(math.degrees(math.acos(cosine)))
    rotation_rms = math.sqrt(np.mean(np.square(rotation_errors)))

    quaternion = quaternion_from_matrix(mean_transform)
    result = {
        "parent_frame": args.base_frame,
        "child_frame": args.camera_base_frame,
        "translation": {
            "x": float(mean_transform[0, 3]),
            "y": float(mean_transform[1, 3]),
            "z": float(mean_transform[2, 3]),
        },
        "rotation": {
            "x": float(quaternion[0]),
            "y": float(quaternion[1]),
            "z": float(quaternion[2]),
            "w": float(quaternion[3]),
        },
        "sample_count": len(transforms),
        "translation_std_m": [float(value) for value in translation_std],
        "rotation_rms_deg": float(rotation_rms),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        yaml.safe_dump(result, output_file, sort_keys=False)

    LOGGER.info("Wrote transform to %s", output_path)
    LOGGER.info(
        "base_link <- camera_base translation [m]: %.5f, %.5f, %.5f",
        mean_transform[0, 3],
        mean_transform[1, 3],
        mean_transform[2, 3],
    )
    LOGGER.info("Quaternion [x, y, z, w]: %s", np.round(quaternion, 6).tolist())
    LOGGER.info(
        "Sample spread: translation std [m] %s; rotation RMS %.3f deg",
        np.round(translation_std, 5).tolist(),
        rotation_rms,
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Sequential Astra-to-Kinect ChArUco extrinsic calibration"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    capture = commands.add_parser("capture", help="capture one camera/sample pair")
    capture.add_argument("--camera", choices=("astra", "kinect"), required=True)
    capture.add_argument("--sample-id", required=True)
    capture.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    capture.add_argument("--image-topic")
    capture.add_argument("--info-topic")
    capture.add_argument("--base-frame", default="base_link")
    capture.add_argument("--camera-base-frame", default="camera_base")
    capture.add_argument("--squares-x", type=int, default=5)
    capture.add_argument("--squares-y", type=int, default=5)
    capture.add_argument("--square-length", type=float, default=0.035)
    capture.add_argument("--marker-length", type=float, default=0.026)
    capture.add_argument("--overwrite", action="store_true")

    solve = commands.add_parser("solve", help="solve paired captures and average poses")
    solve.add_argument("--input-dir", default=str(DEFAULT_OUTPUT_DIR))
    solve.add_argument("--output", default="kinect_extrinsic.yaml")
    solve.add_argument("--base-frame", default="base_link")
    solve.add_argument("--camera-base-frame", default="camera_base")
    solve.add_argument("--min-samples", type=int, default=3)
    return parser


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    if args.command == "capture":
        run_capture(args)
    else:
        run_solve(args)


if __name__ == "__main__":
    main()