#!/usr/bin/env python3
import json
import math
import queue
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from ai_detector import ProductDetector
from products import BELT_TOP, PRODUCTS


class CameraInspection(Node):
    def __init__(self):
        super().__init__('camera_inspection')
        self.bridge = CvBridge()
        self.intrinsics = None
        self.latest = None
        self.pending = deque()
        models = Path(get_package_share_directory('arm_demo')) / 'models'
        default_model = models / 'best.onnx' if (models / 'best.onnx').exists() else models / 'best.pt'
        self.declare_parameter('model_path', str(default_model))
        self.declare_parameter('confidence', 0.45)
        self.declare_parameter('threads', 3)
        self.declare_parameter('workers', 2)
        model_path = self.get_parameter('model_path').value
        self.workers = max(1, int(self.get_parameter('workers').value)) if model_path.lower().endswith('.onnx') else 1
        detectors = [ProductDetector(model_path, self.get_parameter('confidence').value,
                                     int(self.get_parameter('threads').value)) for _ in range(self.workers)]
        self.free_detectors = queue.Queue()
        for item in detectors:
            self.free_detectors.put(item)
        self.detector = detectors[0]
        self.worker = ThreadPoolExecutor(max_workers=self.workers)
        backend = 'ONNX Runtime (CPU)' if self.detector.use_onnx else 'PyTorch'
        self.get_logger().info(f'YOLO AI loaded [{backend}, {self.workers} luồng AI]: {self.detector.names}; no HSV classification')
        # Thống kê tốc độ (giờ thực): ảnh camera nhận được / ảnh AI xử lý xong / thời gian suy luận.
        self.stat_start = time.monotonic()
        self.stat_received = 0
        self.stat_done = 0
        self.stat_ms = 0.0
        self.create_subscription(CameraInfo, '/inspection/camera/camera_info', self.calibration, qos_profile_sensor_data)
        self.create_subscription(Image, '/inspection/camera/image_raw', self.process,
                                 QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                                            reliability=ReliabilityPolicy.BEST_EFFORT))
        self.images = self.create_publisher(Image, '/inspection/processed_image', 1)
        self.detections = self.create_publisher(String, '/inspection/detections', 10)
        # ID do bộ theo dõi (auto_sort) gán; dùng để ghi "id:số loại" lên ảnh.
        self.tracks = []
        self.tracks_time = None
        self.create_subscription(String, '/inspection/track_ids', self.receive_tracks, 10)
        self.create_timer(0.005, self.infer)

    def calibration(self, message):
        self.intrinsics = (message.k[0], message.k[4], message.k[2], message.k[5])

    def receive_tracks(self, message):
        self.tracks = json.loads(message.data)['tracks']
        self.tracks_time = time.monotonic()

    def label_for(self, item, world_x, world_y):
        # Không có đợt đang theo dõi (tracker không gửi ID gần đây) thì chỉ ghi tên loại.
        if self.tracks_time is None or time.monotonic() - self.tracks_time > 1.5:
            return item['class']
        best = None
        for track in self.tracks:
            distance = math.hypot(world_x - track['world'][0], world_y - track['world'][1])
            if distance < 0.03 and (best is None or distance < best[0]):
                best = (distance, track['id'])
        return f"id:{best[1] if best else '?'} {item['class']}"

    def process(self, message):
        self.latest = message
        self.stat_received += 1

    def timed_predict(self, frame):
        detector = self.free_detectors.get()
        try:
            start = time.perf_counter()
            predictions = detector.predict(frame)
            return predictions, (time.perf_counter() - start) * 1000
        finally:
            self.free_detectors.put(detector)

    def report_speed(self):
        elapsed = time.monotonic() - self.stat_start
        if elapsed < 5:
            return
        if self.stat_done:
            self.get_logger().info(
                f'Tốc độ: camera {self.stat_received / elapsed:.1f} ảnh/s | '
                f'AI xử lý {self.stat_done / elapsed:.1f} ảnh/s | suy luận {self.stat_ms / self.stat_done:.0f} ms/ảnh')
        self.stat_start = time.monotonic()
        self.stat_received = self.stat_done = 0
        self.stat_ms = 0.0

    def infer(self):
        finished = []
        while self.pending and self.pending[0][0].done():
            finished.append(self.pending.popleft())
        # Giao ảnh mới TRƯỚC khi vẽ/gửi kết quả cũ để luồng AI không phải đứng chờ.
        while len(self.pending) < self.workers and self.latest is not None and self.intrinsics is not None:
            message = self.latest
            self.latest = None
            frame = self.bridge.imgmsg_to_cv2(message, 'bgr8')
            self.pending.append((self.worker.submit(self.timed_predict, frame), message, frame))
        for future, message, frame in finished:     # luôn gửi đúng thứ tự ảnh
            try:
                predictions, elapsed_ms = future.result()
                self.stat_done += 1
                self.stat_ms += elapsed_ms
            except Exception as error:
                self.get_logger().error(f'AI inference failed: {error}')
                continue
            self.publish_result(message, frame, predictions)
        if finished:
            self.report_speed()

    def publish_result(self, message, frame, predictions):
        objects = []
        for item in predictions:
            center_u, center_v = item['pixel']
            focal_x, focal_y, principal_x, principal_y = self.intrinsics
            spec = PRODUCTS[item['class']]
            depth = 0.932 - BELT_TOP - spec['height']
            world_x = 0.46 - (center_v - principal_y) * depth / focal_y
            world_y = -0.22 - (center_u - principal_x) * depth / focal_x
            if abs(world_y + 0.22) > 0.10 or not 0.32 < world_x < 0.60:
                continue
            item['world'] = [world_x, world_y, BELT_TOP + spec['height'] / 2]
            objects.append(item)
            first_x, first_y, second_x, second_y = map(int, item['bbox'])
            cv2.rectangle(frame, (first_x, first_y), (second_x, second_y), (40, 200, 40), 2)
            cv2.putText(frame, self.label_for(item, world_x, world_y),
                        (first_x, max(45, first_y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 180, 30), 2)
        cv2.putText(frame, 'YOLO AI: ' + (', '.join(item['class'] for item in objects) or 'waiting'),
                    (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        annotated = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
        annotated.header = message.header
        self.images.publish(annotated)
        result = String()
        result.data = json.dumps({'stamp': message.header.stamp.sec + message.header.stamp.nanosec / 1e9,
                                  'objects': objects})
        self.detections.publish(result)

    def destroy_node(self):
        self.worker.shutdown(wait=True, cancel_futures=True)
        super().destroy_node()


def main():
    rclpy.init()
    node = CameraInspection()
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