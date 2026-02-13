#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, LivelinessPolicy

from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import Float32MultiArray

from cv_bridge import CvBridge
import message_filters
from message_filters import ApproximateTimeSynchronizer

import numpy as np
import cv2


class ArucoDepthMinimal(Node):
    def __init__(self):
        super().__init__('aruco_depth_minimal')

        # ---------- Params ----------
        self.declare_parameter('rgb_topic',   '/zed/zed_node/rgb/color/rect/image')
        self.declare_parameter('depth_topic', '/zed/zed_node/depth/depth_registered')
        self.declare_parameter('aruco_dict',  'DICT_4X4_50')

        # -1이면 "아무 ID나" (가장 가까운 것 선택)
        self.declare_parameter('target_id', -1)

        # depth 샘플링 ROI (center 기준 반경 픽셀)
        self.declare_parameter('depth_roi_radius', 3)   # (2r+1)x(2r+1)
        self.declare_parameter('min_valid_count', 5)

        # sync
        self.declare_parameter('sync_queue', 2)
        self.declare_parameter('sync_slop', 0.03)

        # publish / throttle
        self.declare_parameter('publish_hz', 30.0)
        self.declare_parameter('log_hz', 1.0)

        # ---------- Visualization ----------
        # 요청하신 토픽을 기본값으로 고정
        self.declare_parameter('vis_topic', '/detections/image/compressed')
        self.declare_parameter('publish_vis', True)
        self.declare_parameter('vis_jpeg_quality', 100)     # 0~100
        self.declare_parameter('publish_when_no_marker', True)  # 마커 없을 때도 영상 뿌릴지

        self.rgb_topic = self.get_parameter('rgb_topic').value
        self.depth_topic = self.get_parameter('depth_topic').value
        self.aruco_dict_name = self.get_parameter('aruco_dict').value
        self.target_id = int(self.get_parameter('target_id').value)

        self.depth_roi_radius = int(self.get_parameter('depth_roi_radius').value)
        self.min_valid_count = int(self.get_parameter('min_valid_count').value)

        self.sync_queue = int(self.get_parameter('sync_queue').value)
        self.sync_slop = float(self.get_parameter('sync_slop').value)

        self.publish_hz = float(self.get_parameter('publish_hz').value)
        self.publish_period = 1.0 / max(1e-6, self.publish_hz)

        self.log_hz = float(self.get_parameter('log_hz').value)
        self.log_period = 1.0 / max(1e-6, self.log_hz)

        self.vis_topic = self.get_parameter('vis_topic').value
        self.publish_vis = bool(self.get_parameter('publish_vis').value)
        self.vis_jpeg_quality = int(self.get_parameter('vis_jpeg_quality').value)
        self.publish_when_no_marker = bool(self.get_parameter('publish_when_no_marker').value)

        # ---------- QoS ----------
        image_qos = rclpy.qos.qos_profile_sensor_data
        ctrl_qos = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            liveliness=LivelinessPolicy.AUTOMATIC,
            depth=10
        )

        # ---------- Pub/Sub ----------
        self.bridge = CvBridge()
        self.ctrl_pub = self.create_publisher(
            Float32MultiArray, '/target/center_error_and_z', ctrl_qos
        )

        # 시각화 publish (/detections/image/compressed)
        self.vis_pub = None
        if self.publish_vis:
            self.vis_pub = self.create_publisher(CompressedImage, self.vis_topic, image_qos)

        self.rgb_sub = message_filters.Subscriber(self, Image, self.rgb_topic, qos_profile=image_qos)
        self.depth_sub = message_filters.Subscriber(self, Image, self.depth_topic, qos_profile=image_qos)

        self.ts = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            queue_size=max(1, self.sync_queue),
            slop=max(0.0, self.sync_slop)
        )
        self.ts.registerCallback(self.callback)

        # ---------- OpenCV ArUco ----------
        if not hasattr(cv2, "aruco"):
            raise RuntimeError("cv2.aruco가 없습니다. opencv-contrib-python이 필요합니다.")

        dict_id = getattr(cv2.aruco, self.aruco_dict_name, None)
        if dict_id is None:
            raise ValueError(f"Unknown aruco_dict: {self.aruco_dict_name}")

        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        self.aruco_params = cv2.aruco.DetectorParameters()

        self.aruco_detector = None
        if hasattr(cv2.aruco, "ArucoDetector"):
            self.aruco_detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)

        self.last_pub_t = 0.0
        self.last_log_t = 0.0

        self.get_logger().info('[ArucoDepthMinimal] Initialized')
        self.get_logger().info(f'RGB:   {self.rgb_topic}')
        self.get_logger().info(f'DEPTH: {self.depth_topic}')
        self.get_logger().info(f'ArUco dict: {self.aruco_dict_name}')
        self.get_logger().info(f'target_id: {self.target_id} (-1 = any)')
        if self.publish_vis:
            self.get_logger().info(f'VIS:   {self.vis_topic} (compressed jpeg, q={self.vis_jpeg_quality})')

    @staticmethod
    def _depth_to_meters(depth: np.ndarray) -> np.ndarray:
        # ZED depth_registered가 32FC1(m)인 경우가 많지만, 혹시 16UC1(mm)일 때 대비
        if depth.dtype == np.uint16:
            return depth.astype(np.float32) / 1000.0
        return depth.astype(np.float32)

    def _sample_depth(self, depth_m: np.ndarray, u: int, v: int) -> float | None:
        H, W = depth_m.shape[:2]
        r = max(0, self.depth_roi_radius)

        x1 = max(0, u - r); x2 = min(W, u + r + 1)
        y1 = max(0, v - r); y2 = min(H, v + r + 1)

        roi = depth_m[y1:y2, x1:x2]
        if roi.size == 0:
            return None

        valid = np.isfinite(roi) & (roi > 0.0)
        if int(valid.sum()) < self.min_valid_count:
            return None

        return float(np.median(roi[valid]))

    def _publish_vis(self, header, bgr: np.ndarray):
        if self.vis_pub is None:
            return
        q = int(np.clip(self.vis_jpeg_quality, 10, 100))
        ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return

        msg = CompressedImage()
        msg.header = header
        msg.format = 'jpeg'
        msg.data = buf.tobytes()
        self.vis_pub.publish(msg)

    def callback(self, rgb_msg: Image, depth_msg: Image):
        now = time.perf_counter()
        if (now - self.last_pub_t) < self.publish_period:
            return

        try:
            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
            depth_m = self._depth_to_meters(depth)
        except Exception as e:
            self.get_logger().warn(f'CvBridge error: {e}')
            return

        H, W = rgb.shape[:2]
        cx_img = W / 2.0

        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)

        try:
            if self.aruco_detector is not None:
                corners, ids, _ = self.aruco_detector.detectMarkers(gray)
            else:
                corners, ids, _ = cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)
        except Exception as e:
            self.get_logger().warn(f'ArUco detect failed: {e}')
            return

        # 마커 없음
        if ids is None or len(ids) == 0:
            if self.publish_when_no_marker:
                self._publish_vis(rgb_msg.header, rgb)
            return

        # ---- best 선택 ----
        best = None  # (Z, e, marker_id, u, v)

        for i, c in enumerate(corners):
            marker_id = int(ids[i][0])
            if self.target_id != -1 and marker_id != self.target_id:
                continue

            pts = c.reshape(4, 2)
            u = int(np.clip(np.mean(pts[:, 0]), 0, W - 1))
            v = int(np.clip(np.mean(pts[:, 1]), 0, H - 1))

            Z = self._sample_depth(depth_m, u, v)
            if Z is None:
                continue

            e = float((u - cx_img) / cx_img)

            cand = (Z, e, marker_id, u, v)
            if best is None:
                best = cand
            else:
                if self.target_id == -1:
                    # 가장 가까운 것
                    if cand[0] < best[0]:
                        best = cand
                else:
                    # 지정 ID면 첫 valid를 바로 사용
                    best = cand
                    break

        if best is None:
            # detect는 됐는데 depth valid가 부족한 케이스
            # 그래도 시각화는 찍어줄지 선택
            if self.publish_vis:
                vis = rgb.copy()
                cv2.aruco.drawDetectedMarkers(vis, corners, ids)
                cv2.putText(vis, "ArUco detected but depth invalid", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                self._publish_vis(rgb_msg.header, vis)
            return

        Z_best, e_best, id_best, u_best, v_best = best

        # ---- control publish ----
        msg = Float32MultiArray()
        msg.data = [float(e_best), float(Z_best)]
        self.ctrl_pub.publish(msg)

        # ---- visualization publish (/detections/image/compressed) ----
        if self.publish_vis:
            vis = rgb.copy()
            # 모든 마커 테두리/ID 표시
            cv2.aruco.drawDetectedMarkers(vis, corners, ids)

            # best 강조 표시(중심점/텍스트)
            cv2.circle(vis, (u_best, v_best), 6, (0, 255, 0), -1)
            cv2.putText(vis, f"BEST ID={id_best}  Z={Z_best:.3f}m  e={e_best:.3f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # 이미지 중앙 기준선(가로 중앙) 표시
            cv2.line(vis, (int(cx_img), 0), (int(cx_img), H - 1), (255, 255, 0), 1)

            self._publish_vis(rgb_msg.header, vis)

        # ---- timing/log ----
        self.last_pub_t = now

        if (now - self.last_log_t) >= self.log_period:
            self.get_logger().info(f'ID={id_best} | e={e_best:.3f} | Z={Z_best:.3f} m')
            self.last_log_t = now


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDepthMinimal()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
