#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    DurabilityPolicy,
    LivelinessPolicy
)

from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import Float32MultiArray

from cv_bridge import CvBridge
import message_filters
from message_filters import ApproximateTimeSynchronizer

import numpy as np
import cv2
from ultralytics import YOLO


class YoloDetectorSimple(Node):
    def __init__(self):
        super().__init__('yolo_detector_simple')

        # =========================
        # Parameters
        # =========================
        self.declare_parameter('model_path', '/home/cyj/models/Datasetv3Small640.pt')

        self.declare_parameter('rgb_topic',   '/zed/zed_node/rgb/color/rect/image')
        self.declare_parameter('depth_topic', '/zed/zed_node/depth/depth_registered')

        # YOLO inference
        self.declare_parameter('imgsz', 640)
        self.declare_parameter('conf', 0.35)
        self.declare_parameter('iou', 0.45)

        # Hammer / WaterBottle만
        self.declare_parameter('allowed_class_names', ['Hammer', 'WaterBottle'])

        # 드랍/지연 개선
        self.declare_parameter('process_hz', 10.0)
        self.declare_parameter('vis_hz', 5.0)
        self.declare_parameter('sync_queue', 2)
        self.declare_parameter('sync_slop', 0.03)

        # GPU/half
        self.declare_parameter('device', 0)
        self.declare_parameter('half', True)

        # Depth
        self.declare_parameter('depth_percentile', 0.4)
        self.declare_parameter('roi_shrink', 0.2)
        self.declare_parameter('min_valid_ratio', 0.08)
        self.declare_parameter('depth_downsample', 2)

        # 시각화
        self.declare_parameter('vis_topic', '/detections/image/compressed')
        self.declare_parameter('text_scale', 0.4)
        self.declare_parameter('text_thickness', 1)
        self.declare_parameter('box_thickness', 2)
        self.declare_parameter('jpeg_quality', 60)

        # =========================
        # Load parameters
        # =========================
        self.model_path = self.get_parameter('model_path').value
        self.rgb_topic  = self.get_parameter('rgb_topic').value
        self.depth_topic = self.get_parameter('depth_topic').value

        self.imgsz = int(self.get_parameter('imgsz').value)
        self.conf  = float(self.get_parameter('conf').value)
        self.iou   = float(self.get_parameter('iou').value)

        self.allowed_class_names = set(self.get_parameter('allowed_class_names').value)

        self.process_hz = float(self.get_parameter('process_hz').value)
        self.vis_hz     = float(self.get_parameter('vis_hz').value)
        self.process_period = 1.0 / max(1e-6, self.process_hz)
        self.vis_period     = 1.0 / max(1e-6, self.vis_hz)

        self.sync_queue = int(self.get_parameter('sync_queue').value)
        self.sync_slop  = float(self.get_parameter('sync_slop').value)

        self.device = int(self.get_parameter('device').value)
        self.half   = bool(self.get_parameter('half').value)

        self.depth_percentile = float(self.get_parameter('depth_percentile').value)
        self.roi_shrink = float(self.get_parameter('roi_shrink').value)
        self.min_valid_ratio = float(self.get_parameter('min_valid_ratio').value)
        self.depth_downsample = int(self.get_parameter('depth_downsample').value)

        self.vis_topic      = self.get_parameter('vis_topic').value
        self.text_scale     = float(self.get_parameter('text_scale').value)
        self.text_thickness = int(self.get_parameter('text_thickness').value)
        self.box_thickness  = int(self.get_parameter('box_thickness').value)
        self.jpeg_quality   = int(self.get_parameter('jpeg_quality').value)

        # =========================
        # QoS
        # =========================
        image_qos_profile = rclpy.qos.qos_profile_sensor_data

        ctrl_qos_profile = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            liveliness=LivelinessPolicy.AUTOMATIC,
            depth=10
        )

        # =========================
        # Publisher
        # =========================
        self.bridge = CvBridge()

        self.ctrl_pub = self.create_publisher(
            Float32MultiArray, '/target/center_error_and_z', ctrl_qos_profile
        )

        self.vis_pub = self.create_publisher(
            CompressedImage, self.vis_topic, image_qos_profile
        )

        # =========================
        # Subscribers (sync)
        # =========================
        self.rgb_sub = message_filters.Subscriber(
            self, Image, self.rgb_topic, qos_profile=image_qos_profile
        )
        self.depth_sub = message_filters.Subscriber(
            self, Image, self.depth_topic, qos_profile=image_qos_profile
        )

        self.ts = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            queue_size=max(1, self.sync_queue),
            slop=max(0.0, self.sync_slop)
        )
        self.ts.registerCallback(self.callback)

        # =========================
        # YOLO model (1개)
        # =========================
        self.model = YOLO(self.model_path)

        names = getattr(self.model, 'names', {})
        if isinstance(names, list):
            names = {i: n for i, n in enumerate(names)}
        self.names = names

        self.allowed_class_ids = sorted([
            cid for cid, nm in self.names.items()
            if nm in self.allowed_class_names
        ])

        self.get_logger().info('[YoloDetectorSimple] Initialized')
        self.get_logger().info(f'Model: {self.model_path}')
        self.get_logger().info(f'RGB: {self.rgb_topic}')
        self.get_logger().info(f'DEPTH: {self.depth_topic}')
        self.get_logger().info(f'VIS: {self.vis_topic}')
        self.get_logger().info(f'All class names: {list(self.names.values())}')
        self.get_logger().info(f'Allowed class names: {sorted(list(self.allowed_class_names))}')
        self.get_logger().info(f'Allowed class ids: {self.allowed_class_ids}')

        if not self.allowed_class_ids:
            self.get_logger().warn(
                'Allowed class ids is empty. Check allowed_class_names vs model.names.'
            )

        # timing
        self.last_process_t = 0.0
        self.last_vis_t = 0.0
        self.last_log_t = 0.0

    def callback(self, rgb_msg: Image, depth_msg: Image):
        now = time.perf_counter()

        if (now - self.last_process_t) < self.process_period:
            return
        self.last_process_t = now

        try:
            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().warn(f'CvBridge error: {e}')
            return

        H, W = rgb.shape[:2]
        cx_img = W / 2.0

        do_vis = (now - self.last_vis_t) >= self.vis_period
        vis = rgb.copy() if do_vis else None

        # YOLO(Hammer/WaterBottle만)
        try:
            predict_kwargs = dict(
                source=rgb,
                imgsz=self.imgsz,
                conf=self.conf,
                iou=self.iou,
                verbose=False
            )
            if self.allowed_class_ids:
                predict_kwargs['classes'] = self.allowed_class_ids

            predict_kwargs['device'] = self.device
            predict_kwargs['half'] = self.half

            results = self.model.predict(**predict_kwargs)[0]
        except Exception as e:
            self.get_logger().warn(f'Inference failed: {e}')
            return

        all_boxes = []
        if results.boxes is not None and len(results.boxes) > 0:
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cls_id = int(box.cls.item())
                conf = float(box.conf.item()) if box.conf is not None else 0.0
                name = self.names.get(cls_id, str(cls_id))

                if self.allowed_class_ids and (cls_id not in self.allowed_class_ids):
                    continue

                all_boxes.append((x1, y1, x2, y2, cls_id, name, conf))

        candidates = []

        for (x1, y1, x2, y2, cls_id, name, conf) in all_boxes:
            x1 = max(0, min(W - 1, x1))
            x2 = max(0, min(W - 1, x2))
            y1 = max(0, min(H - 1, y1))
            y2 = max(0, min(H - 1, y2))

            bw = x2 - x1
            bh = y2 - y1
            if bw <= 1 or bh <= 1:
                continue

            dx = int(self.roi_shrink * bw / 2.0)
            dy = int(self.roi_shrink * bh / 2.0)
            rx1, ry1 = x1 + dx, y1 + dy
            rx2, ry2 = x2 - dx, y2 - dy

            if rx2 <= rx1 or ry2 <= ry1:
                rx1, ry1, rx2, ry2 = x1, y1, x2, y2

            roi = depth[ry1:ry2, rx1:rx2]
            if roi.size == 0:
                continue

            ds = max(1, self.depth_downsample)
            if ds > 1:
                roi = roi[::ds, ::ds]

            valid = np.isfinite(roi) & (roi > 0.0)
            valid_ratio = float(valid.sum()) / max(1, roi.size)
            if valid_ratio < self.min_valid_ratio:
                continue

            q = float(np.clip(self.depth_percentile, 0.0, 1.0))
            Z = float(np.quantile(roi[valid], q))

            u = 0.5 * (x1 + x2)
            e = float((u - cx_img) / cx_img)

            candidates.append((Z, e, x1, y1, x2, y2, name, conf))

            if do_vis and vis is not None:
                label = f'{name} {conf:.2f} | {Z:.2f}m'
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), self.box_thickness)

                (tw, th), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, self.text_thickness
                )
                tx1, ty1 = x1, max(0, y1 - th - 6)
                tx2, ty2 = x1 + tw + 6, y1
                cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (0, 255, 0), -1)
                cv2.putText(
                    vis, label, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, self.text_scale,
                    (0, 0, 0), self.text_thickness, cv2.LINE_AA
                )

        if candidates:
            candidates.sort(key=lambda x: x[0])
            Z_best, e_best, x1, y1, x2, y2, name, conf = candidates[0]

            msg = Float32MultiArray()
            msg.data = [float(e_best), float(Z_best)]
            self.ctrl_pub.publish(msg)

            if do_vis and vis is not None:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), self.box_thickness + 1)
                cx = int(0.5 * (x1 + x2))
                cy = int(0.5 * (y1 + y2))
                cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)

            if (now - self.last_log_t) > 1.0:
                self.get_logger().info(
                    f'Detected(best): {name} (conf={conf:.2f}) | '
                    f'center_error={e_best:.3f}, depth={Z_best:.2f}m'
                )
                self.last_log_t = now

        if do_vis and vis is not None:
            ok, encoded = cv2.imencode(
                '.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
            )
            if ok:
                out = CompressedImage()
                out.header = rgb_msg.header
                out.format = 'jpeg'
                out.data = encoded.tobytes()
                self.vis_pub.publish(out)
                self.last_vis_t = now


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetectorSimple()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

