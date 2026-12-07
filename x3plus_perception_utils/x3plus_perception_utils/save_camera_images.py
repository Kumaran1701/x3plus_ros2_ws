#!/usr/bin/env python3

import os
import rclpy
import cv2

from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class SaveCameraSnapshot(Node):

    def __init__(self):
        super().__init__('save_camera_snapshot')

        self.bridge = CvBridge()

        self.save_dir = os.path.expanduser('~/camera_captures')
        os.makedirs(self.save_dir, exist_ok=True)

        self.topics = {
            '/depth/image_raw': 'depth',
            '/depth_to_rgb/image_raw': 'depth_to_rgb',
            '/ir/image_raw': 'ir',
            '/rgb/image_raw': 'rgb'
        }

        self.saved = set()
        self.subscribers = []

        for topic, name in self.topics.items():
            sub = self.create_subscription(
                Image,
                topic,
                lambda msg, n=name: self.image_callback(msg, n),
                10
            )
            self.subscribers.append(sub)

        self.get_logger().info('Waiting for one image from each topic...')

    def image_callback(self, msg, name):

        if name in self.saved:
            return

        try:
            image = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='passthrough'
            )

            filepath = os.path.join(self.save_dir, f'{name}.png')

            if not cv2.imwrite(filepath, image):
                raise RuntimeError('cv2.imwrite failed')

            self.saved.add(name)

            self.get_logger().info(f'Saved {filepath}')

            if len(self.saved) == len(self.topics):
                self.get_logger().info('All four images captured!')
                rclpy.shutdown()

        except Exception as e:
            self.get_logger().error(f'{name}: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = SaveCameraSnapshot()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()