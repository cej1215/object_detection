#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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
from ultralytics import YOLO


class object_detector_yolo(Node):
    def __init__(self):
        super().__init__('object_detector_yolo')

        # -------------------------
        # Parameters
        # -------------------------
        # 여러 모델도 가능 (list)
        self.declare_parameter('model_paths', ['/home/zenith/bt_node/src/models/Datasetv3Small640.pt'])

        self.declare_parameter('rgb_topic',   '/zed/zed_node/rgb/color/rect/image')
        self.declare_parameter('depth_topic', '/zed/zed_node/depth/depth_registered')

        # Hammer / WaterBottle만
        self.declare_parameter('allowed_class_names', ['Hammer', 'WaterBottle'])

        # 센터 오차
        self.declare_parameter('alignment_threshold', 0.05)

        # 동기화
        self.declare_parameter('sync_queue', 10)
        self.declare_parameter('sync_slop', 0.05)

        # 추론/후처리 하이퍼파라미터
        self.declare_parameter('imgsz', 640)
        self.declare_parameter('conf', 0.35)
        self.declare_parameter('iou', 0.45)

        self.declare_parameter('depth_percentile', 0.4)
        self.declare_parameter('roi_shrink', 0.2)
        self.declare_parameter('min_valid_ratio', 0.08)

        # 오버레이
        self.declare_parameter('text_scale', 0.8)
        self.declare_parameter('text_thickness', 2)
        self.declare_parameter('box_thickness', 2)
        self.declare_parameter('jpeg_quality', 80)

        # -------------------------
        # Load params
        # -------------------------
        self.model_paths = list(self.get_parameter('model_paths').value)
        self.rgb_topic   = self.get_parameter('rgb_topic').value
        self.depth_topic = self.get_parameter('depth_topic').value

        self.allowed_class_names = set(self.get_parameter('allowed_class_names').value)

        self.alignment_threshold = float(self.get_parameter('alignment_threshold').value)

        self.sync_queue = int(self.get_parameter('sync_queue').value)
        self.sync_slop  = float(self.get_parameter('sync_slop').value)

        self.imgsz = int(self.get_parameter('imgsz').value)
        self.conf  = float(self.get_parameter('conf').value)
        self.iou   = float(self.get_parameter('iou').value)

        self.depth_percentile = float(self.get_parameter('depth_percentile').value)
        self.roi_shrink = float(self.get_parameter('roi_shrink').value)
        self.min_valid_ratio = float(self.get_parameter('min_valid_ratio').value)

        self.text_scale = float(self.get_parameter('text_scale').value)
        self.text_thickness = int(self.get_parameter('text_thickness').value)
        self.box_thickness  = int(self.get_parameter('box_thickness').value)
        self.jpeg_quality   = int(self.get_parameter('jpeg_quality').value)

        # -------------------------
        # QoS
        # -------------------------
        # 제어 신호용 QoS
        ctrl_qos_profile = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            liveliness=LivelinessPolicy.AUTOMATIC,
            depth=10
        )
        # 이미지/센서 데이터용 QoS
        image_qos_profile = rclpy.qos.qos_profile_sensor_data

        # -------------------------
        # Publishers
        # -------------------------
        self.bridge = CvBridge()

        self.ctrl_pub = self.create_publisher(
            Float32MultiArray, '/target/center_error_and_z', ctrl_qos_profile
        )

        # ✅ compressed 토픽에는 CompressedImage를 써야 함
        self.vis_pub = self.create_publisher(
            CompressedImage, '/detections/image/compressed', image_qos_profile
        )

        # -------------------------
        # Subscribers (sync)
        # -------------------------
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
        self.ts.registerCallback(self.cb)

        # -------------------------
        # Model load (multi)
        # -------------------------
        self.device = 0 if self._has_cuda() else 'cpu'
        self.models = []
        self.model_names = []
        self.allowed_class_ids_per_model = []

        for p in self.model_paths:
            m = YOLO(p)
            self.models.append(m)

            names = getattr(m, 'names', {})
            if isinstance(names, list):
                names = {i: n for i, n in enumerate(names)}
            self.model_names.append(names)

            allowed_ids = sorted([cid for cid, nm in names.items() if nm in self.allowed_class_names])
            self.allowed_class_ids_per_model.append(allowed_ids)

        self.get_logger().info(f'[object_detector_yolo] device={self.device}')
        self.get_logger().info(f'model_paths={self.model_paths}')
        self.get_logger().info(f'allowed_class_names={sorted(list(self.allowed_class_names))}')
        for i, p in enumerate(self.model_paths):
            self.get_logger().info(f'  model[{i}] allowed_class_ids={self.allowed_class_ids_per_model[i]}')

        if all(len(ids) == 0 for ids in self.allowed_class_ids_per_model):
            self.get_logger().warn(
                "allowed_class_ids가 전부 비었습니다. "
                "모델의 class 이름(model.names)과 allowed_class_names가 정확히 일치하는지 확인하세요."
            )

    def cb(self, rgb_msg: Image, depth_msg: Image):
        # cv 변환
        try:
            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().warn(f'CvBridge error: {e}')
            return

        H, W = rgb.shape[:2]
        cx_img = W / 2.0
        vis = rgb.copy()

        # 두 모델 결과 합치기
        # candidates: (Z, e, x1, y1, x2, y2, name, conf)
        candidates = []

        for mi, model in enumerate(self.models):
            allowed_ids = self.allowed_class_ids_per_model[mi]

            # classes 필터를 predict에 넣으면, 아예 그 클래스만 결과로 나옴(속도/노이즈에 유리)
            predict_kwargs = dict(
                source=rgb,
                imgsz=self.imgsz,
                conf=self.conf,
                iou=self.iou,
                verbose=False,
                device=self.device
            )
            if allowed_ids:
                predict_kwargs['classes'] = allowed_ids

            try:
                r = model.predict(**predict_kwargs)[0]
            except Exception as e:
                self.get_logger().warn(f'Inference failed on model {self.model_paths[mi]}: {e}')
                continue

            names = self.model_names[mi]

            if r.boxes is None or len(r.boxes) == 0:
                continue

            for b in r.boxes:
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                cls_id = int(b.cls.item())
                conf   = float(b.conf.item()) if b.conf is not None else 0.0
                name = names.get(cls_id, str(cls_id))

                # 혹시 predict(classes=...)가 안 먹는 상황 대비(안전 필터)
                if self.allowed_class_names and (name not in self.allowed_class_names):
                    continue

                # 경계 클램프
                x1 = max(0, min(W - 1, x1)); x2 = max(0, min(W - 1, x2))
                y1 = max(0, min(H - 1, y1)); y2 = max(0, min(H - 1, y2))
                bw = x2 - x1; bh = y2 - y1
                if bw <= 1 or bh <= 1:
                    continue

                # ROI shrink
                dx = int(self.roi_shrink * bw / 2.0)
                dy = int(self.roi_shrink * bh / 2.0)
                rx1, ry1 = x1 + dx, y1 + dy
                rx2, ry2 = x2 - dx, y2 - dy
                if rx2 <= rx1 or ry2 <= ry1:
                    rx1, ry1, rx2, ry2 = x1, y1, x2, y2

                roi = depth[ry1:ry2, rx1:rx2]
                if roi.size == 0:
                    continue

                valid = np.isfinite(roi) & (roi > 0.0)
                valid_ratio = float(valid.sum()) / max(1, roi.size)
                if valid_ratio < self.min_valid_ratio:
                    continue

                q = float(np.clip(self.depth_percentile, 0.0, 1.0))
                Z = float(np.quantile(roi[valid], q))

                # center error e in [-1, 1]
                u = 0.5 * (x1 + x2)
                e = float((u - cx_img) / cx_img)

                candidates.append((Z, e, x1, y1, x2, y2, name, conf))

                # overlay(전체 후보는 초록)
                label = f'{name} {conf:.2f} | {Z:.2f} m'
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), self.box_thickness)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                             self.text_scale, self.text_thickness)
                tx1, ty1 = x1, max(0, y1 - th - 6)
                tx2, ty2 = x1 + tw + 6, y1
                cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (0, 255, 0), -1)
                cv2.putText(vis, label, (x1 + 3, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, (0, 0, 0),
                            self.text_thickness, cv2.LINE_AA)

        # 가장 가까운 1개만 제어 토픽 발행
        if candidates:
            candidates.sort(key=lambda x: x[0])  # Z 오름차순
            Z_best, e_best, x1, y1, x2, y2, name, conf = candidates[0]

            msg = Float32MultiArray()
            msg.data = [float(e_best), float(Z_best)]
            self.ctrl_pub.publish(msg)

            if abs(e_best) <= self.alignment_threshold:
                self.get_logger().info(f"Front alignment completed!!! {name} Z={Z_best:.2f} m")
            else:
                self.get_logger().info(f"Detected(best) {name} | center_error={e_best:.3f}, Z={Z_best:.2f} m")

            # best 후보는 빨간 박스로 강조
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), self.box_thickness + 1)
            cx = int(0.5 * (x1 + x2))
            cy = int(0.5 * (y1 + y2))
            cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)
        else:
            label = 'Detecting Hammer/WaterBottle...'
            cv2.putText(vis, label, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, (0, 255, 0),
                        self.text_thickness, cv2.LINE_AA)

        # compressed publish
        ok, encoded = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            out = CompressedImage()
            out.header = rgb_msg.header
            out.format = 'jpeg'
            out.data = encoded.tobytes()
            self.vis_pub.publish(out)

    def _has_cuda(self):
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False


def main(args=None):
    rclpy.init(args=args)
    node = object_detector_yolo()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

