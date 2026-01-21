#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, LivelinessPolicy

from sensor_msgs.msg import Image, CompressedImage
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32MultiArray

from cv_bridge import CvBridge
import message_filters
from message_filters import ApproximateTimeSynchronizer

import numpy as np
import cv2
from ultralytics import YOLO


class ObjectDetectorYolo(Node):
    def __init__(self):
        super().__init__('object_detector_yolo')

        # =========================
        # 1) Parameters
        # =========================
        # YOLO .pt
        self.declare_parameter(
            'model_paths',
            [
                '/home/ksh/zed_ws/src/object_detector/object_detector/models/best.pt',
                '/home/ksh/zed_ws/src/object_detector/object_detector/models/Datasetv3Small640.pt'
            ]
        )

        # ZED topics
        self.declare_parameter('rgb_topic',   '/zed/zed_node/left/image_rect_color')
        self.declare_parameter('depth_topic', '/zed/zed_node/depth/depth_registered')

        # (정렬 기준) e 임계값
        self.declare_parameter('alignment_threshold', 0.05)

        # (탱크턴 제어) cmd_vel 관련
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('turn_w', 0.3)  # rad/s (고정 탱크턴 각속도)
        self.declare_parameter('turn_only_when_detected', True)  # 탐지 없으면 stop(권장 True)

        # 추론/후처리 하이퍼파라미터
        self.declare_parameter('imgsz', 640)
        self.declare_parameter('conf', 0.35)
        self.declare_parameter('iou', 0.45)
        self.declare_parameter('depth_percentile', 0.4)  # ROI 깊이 분위수
        self.declare_parameter('roi_shrink', 0.2)        # bbox 내부 축소 비율
        self.declare_parameter('min_valid_ratio', 0.08)  # ROI 유효 depth 비율 최소

        # depth 스케일(혹시 depth가 mm 단위면 0.001로 바꾸는 용도)
        self.declare_parameter('depth_scale', 1.0)

        # 오버레이
        self.declare_parameter('text_scale', 0.8)
        self.declare_parameter('text_thickness', 2)
        self.declare_parameter('box_thickness', 2)

        # 대표 박스 선택 정책: closest(가까운 것)
        self.declare_parameter('select_policy', 'closest')  # 지금은 closest만 사용

        # =========================
        # 2) Load parameters
        # =========================
        self.model_paths = list(self.get_parameter('model_paths').value)
        self.rgb_topic   = self.get_parameter('rgb_topic').value
        self.depth_topic = self.get_parameter('depth_topic').value

        self.alignment_threshold = float(self.get_parameter('alignment_threshold').value)

        self.cmd_vel_topic = self.get_parameter('cmd_vel_topic').value
        self.turn_w = float(self.get_parameter('turn_w').value)
        self.turn_only_when_detected = bool(self.get_parameter('turn_only_when_detected').value)

        self.imgsz = int(self.get_parameter('imgsz').value)
        self.conf  = float(self.get_parameter('conf').value)
        self.iou   = float(self.get_parameter('iou').value)
        self.depth_percentile = float(self.get_parameter('depth_percentile').value)
        self.roi_shrink = float(self.get_parameter('roi_shrink').value)
        self.min_valid_ratio = float(self.get_parameter('min_valid_ratio').value)

        self.depth_scale = float(self.get_parameter('depth_scale').value)

        self.text_scale = float(self.get_parameter('text_scale').value)
        self.text_thickness = int(self.get_parameter('text_thickness').value)
        self.box_thickness  = int(self.get_parameter('box_thickness').value)

        self.select_policy = str(self.get_parameter('select_policy').value).strip().lower()

        # =========================
        # 3) QoS
        # =========================
        image_qos = rclpy.qos.qos_profile_sensor_data

        ctrl_qos = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            liveliness=LivelinessPolicy.AUTOMATIC,
            depth=10
        )

        # cmd_vel은 보통 기본 QoS(depth=10)면 충분
        cmd_qos = QoSProfile(depth=10)

        # =========================
        # 4) Publishers / Subscribers
        # =========================
        self.bridge = CvBridge()

        # 오버레이: compressed 토픽이므로 CompressedImage로 발행
        self.vis_pub = self.create_publisher(
            CompressedImage, '/detections/image/compressed', image_qos
        )

        # e, Z 정보(대표 1개만, 프레임당 1회)
        self.ctrl_pub = self.create_publisher(
            Float32MultiArray, '/target/center_error_and_z', ctrl_qos
        )

        # 탱크턴 / 정지
        self.cmd_pub = self.create_publisher(
            Twist, self.cmd_vel_topic, cmd_qos
        )

        # message_filters 동기화 구독
        self.rgb_sub = message_filters.Subscriber(
            self, Image, self.rgb_topic, qos_profile=image_qos
        )
        self.depth_sub = message_filters.Subscriber(
            self, Image, self.depth_topic, qos_profile=image_qos
        )

        SYNC_SLOP = 0.05
        self.ts = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            queue_size=10,
            slop=SYNC_SLOP
        )
        self.ts.registerCallback(self.cb)

        # =========================
        # 5) Load YOLO models
        # =========================
        self.device = 0 if self._has_cuda() else 'cpu'
        self.models = []
        self.model_names = []

        for p in self.model_paths:
            m = YOLO(p)
            self.models.append(m)
            self.model_names.append(getattr(m, 'names', {}))

        self.aligned = False  # 정렬 완료 상태(로그/행동 안정화 용)

        self.get_logger().info(f'[ObjectDetectorYolo] device={self.device}, models={self.model_paths}')
        self.get_logger().info(f'RGB={self.rgb_topic}, DEPTH={self.depth_topic}')
        self.get_logger().info(f'cmd_vel={self.cmd_vel_topic}, turn_w={self.turn_w}, align_th={self.alignment_threshold}')

    def cb(self, rgb_msg: Image, depth_msg: Image):
        # =========================
        # A) ROS Image -> OpenCV
        # =========================
        try:
            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().warn(f'CvBridge error: {e}')
            return

        # depth 스케일 적용(필요 시)
        # (예: depth가 mm이면 depth_scale=0.001)
        if self.depth_scale != 1.0:
            depth = depth.astype(np.float32) * self.depth_scale

        vis = rgb.copy()
        H, W = rgb.shape[:2]
        cx_img = W / 2.0

        # =========================
        # B) YOLO inference (2 models)
        # =========================
        all_boxes = []  # (x1,y1,x2,y2, cls_id, name, conf)
        for mi, model in enumerate(self.models):
            try:
                r = model.predict(
                    source=rgb,
                    imgsz=self.imgsz,
                    conf=self.conf,
                    iou=self.iou,
                    verbose=False,
                    device=self.device
                )[0]
            except Exception as e:
                self.get_logger().warn(f'Inference failed on model {self.model_paths[mi]}: {e}')
                continue

            names = self.model_names[mi] if mi < len(self.model_names) else {}
            if r.boxes is not None and len(r.boxes) > 0:
                for b in r.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    cls_id = int(b.cls.item())
                    conf   = float(b.conf.item()) if b.conf is not None else 0.0
                    name = names.get(cls_id, str(cls_id))
                    all_boxes.append((x1, y1, x2, y2, cls_id, name, conf))

        # =========================
        # C) For each bbox -> compute (e, Z), overlay, collect candidates
        # =========================
        candidates = []  # (Z, e, x1,y1,x2,y2, name, conf)

        for (x1, y1, x2, y2, cls_id, name, conf) in all_boxes:
            # clamp bbox
            x1 = max(0, min(W - 1, x1)); x2 = max(0, min(W - 1, x2))
            y1 = max(0, min(H - 1, y1)); y2 = max(0, min(H - 1, y2))

            bw = x2 - x1
            bh = y2 - y1
            if bw <= 1 or bh <= 1:
                continue

            # ROI shrink (depth용)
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
            Z = float(np.quantile(roi[valid], q))  # 거리(m)

            # center error e (bbox 중심 vs 이미지 중심)
            u = 0.5 * (x1 + x2)
            e = float((u - cx_img) / cx_img)  # [-1,1] 근사 범위

            # 후보 저장
            candidates.append((Z, e, x1, y1, x2, y2, name, conf))

            # overlay
            label = f'{name}: {Z:.2f} m'
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), self.box_thickness)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, self.text_thickness)
            tx1, ty1 = x1, max(0, y1 - th - 6)
            tx2, ty2 = x1 + tw + 6, y1
            cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (0, 255, 0), -1)
            cv2.putText(vis, label, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, (0, 0, 0),
                        self.text_thickness, cv2.LINE_AA)

        # =========================
        # D) Pick best candidate (대표 1개) -> publish (e,Z) + cmd_vel
        # =========================
        cmd = Twist()

        if candidates:
            # 대표 선택: closest(최소 Z)
            candidates.sort(key=lambda x: x[0])  # Z 오름차순
            Z_best, e_best, x1, y1, x2, y2, name, conf = candidates[0]

            # (1) 정보 publish (프레임당 1회)
            info = Float32MultiArray()
            info.data = [float(e_best), float(Z_best)]
            self.ctrl_pub.publish(info)

            # (2) 정렬 판단 -> 탱크턴 or stop
            if abs(e_best) <= self.alignment_threshold:
                cmd.linear.x = 0.0
                cmd.angular.z = 0.0
                self.cmd_pub.publish(cmd)

                if not self.aligned:
                    self.get_logger().info(f'[ALIGN OK] e={e_best:.3f} <= {self.alignment_threshold}, Z={Z_best:.2f} -> STOP')
                self.aligned = True
            else:
                # e>0이면 물체가 화면 오른쪽 -> 오른쪽으로 돌기(시계방향) -> angular.z 음수
                cmd.linear.x = 0.0
                cmd.angular.z = -self.turn_w if e_best > 0.0 else self.turn_w
                self.cmd_pub.publish(cmd)

                # 로그(너무 많이 찍히면 throttle 필요)
                self.get_logger().info(f'[TURN] e={e_best:.3f}, Z={Z_best:.2f} -> wz={cmd.angular.z:.3f}')
                self.aligned = False

        else:
            # 탐지 없음
            if self.turn_only_when_detected:
                # 탐지 없으면 안전하게 stop
                cmd.linear.x = 0.0
                cmd.angular.z = 0.0
                self.cmd_pub.publish(cmd)
            else:
                # 탐지될 때까지 한 방향으로 계속 회전하며 탐색
                cmd.linear.x = 0.0
                cmd.angular.z = self.turn_w
                self.cmd_pub.publish(cmd)

            self.aligned = False
            # overlay 텍스트
            label = 'Detecting object...'
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, self.text_thickness)
            cv2.putText(vis, label, (10, 20 + th),
                        cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, (0, 255, 0),
                        self.text_thickness, cv2.LINE_AA)

        # =========================
        # E) Publish overlay as CompressedImage
        # =========================
        success, encoded = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if success:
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
    node = ObjectDetectorYolo()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # 안전 정지
        try:
            node.cmd_pub.publish(Twist())
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

