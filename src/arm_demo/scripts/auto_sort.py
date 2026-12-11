#!/usr/bin/env python3
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from gazebo_msgs.msg import ModelStates
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from std_srvs.srv import Trigger

from belt_tracker import BeltTracker, EncoderHistory
from arm_kinematics import CLOSED, JOINT_NAMES, OPEN, PICK, CollisionScene, inverse, tip
from products import BIN_CAPACITY, BIN_FLOOR_TOP, END_BIN_FLOOR, CLASSES, GRASP_HEIGHT, PLACEMENT_CLEARANCE, PRODUCTS, RELEASE_GRIP, RETREAT_HEIGHT, ROBOT_Y, drop_point

# Loại quay robot theo chiều kim đồng hồ (góc khớp 1 giảm) khi đưa vật tới khay;
# các loại còn lại quay ngược chiều kim đồng hồ.
CLOCKWISE_DROP = {'nutbonze'}

# Vận tốc ĐỈNH (rad/s) và thời gian tối thiểu (s) theo loại đoạn chuyển động.
# Đoạn gần vật / gần khay giữ chậm như cũ; đoạn trên không được tăng tốc.
MOTION = {
    'free': (1.2, 0.30),      # tay không, trên không, không gần vật
    'carry': (0.9, 0.30),     # đang mang vật, đường đã kiểm tra va chạm
    'lift': (0.6, 0.40),      # nhấc vật khỏi băng
    'contact': (0.35, 0.80),  # hạ gắp / hạ thả / rút lên khỏi ô: như cũ
}


class AutoSort(Node):
    def __init__(self):
        super().__init__('automatic_sorting')
        self.declare_parameter('world_path', '')
        # True: đợt 5 vật dùng toạ độ camera + quãng đường băng để gắp (không dùng /gazebo/model_states).
        self.declare_parameter('camera_pick', True)
        self.camera_pick = bool(self.get_parameter('camera_pick').value)
        folder = Path(get_package_share_directory('arm_demo'))
        self.scene = CollisionScene(folder, self.get_parameter('world_path').value)
        self.publisher = self.create_publisher(JointTrajectory, '/arm/set_joint_trajectory', 1)
        self.commands = self.create_publisher(String, '/workcell/command', 10)
        self.feedback = {}
        self.models = {}
        self.grasped = ''
        self.inspected = False
        self.label = None
        self.item_name = None
        self.waiting_items = []
        self.passing_items = {}
        self.batch_mode = False
        self.batch_names = []
        self.scan_index = 0
        self.classifications = {}
        self.cycle_running = False
        self.belt_running = False
        self.counts = dict.fromkeys(CLASSES, 0)
        self.votes = Counter()
        self.samples = Counter()
        self.last_detection_stamp = -1
        self.vision_time = None
        self.frame_age = None
        self.inspect_stamp = None
        self.error = None
        self.stage = 'home'
        self.started = None
        self.motion = None
        self.hold_joints = None
        self.stopped = False
        self.grip = OPEN
        self.encoder = EncoderHistory()
        self.tracker = None
        self.matched = {}
        self.travel_target = None
        self.belt_at_target = False
        self.prefetched = None   # vật kế tiếp đã được ra lệnh stop_at trong lúc tay đang đặt vật trước
        self.create_subscription(JointState, '/joint_states', self.receive, qos_profile_sensor_data)
        self.create_subscription(ModelStates, '/gazebo/model_states', self.receive_models, qos_profile_sensor_data)
        self.create_subscription(String, '/inspection/detections', self.receive_detection, 10)
        self.create_subscription(String, '/workcell/grasped', self.receive_grasp, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(String, '/workcell/collision', self.receive_collision, 10)
        self.create_subscription(String, '/workcell/arrival', self.receive_arrival, 10)
        self.create_subscription(Float64, '/workcell/belt_travel', self.receive_travel, 50)
        self.create_subscription(String, '/workcell/belt_event', self.receive_belt_event, 10)
        self.create_subscription(String, '/workcell/cycle', self.receive_cycle,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.track_publisher = self.create_publisher(String, '/inspection/track_ids', 10)
        self.status = self.create_publisher(String, '/workcell/status', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(0.3, self.publish_status)
        self.create_service(Trigger, '/workcell/reset_counts', self.reset_counts)
        self.home = inverse(np.array([0.13, ROBOT_Y - 0.13, 0.84]))
        self.create_timer(0.04, self.safe_tick)

    def drop_pose(self, point):
        """Góc khớp tại điểm thả, theo chiều quay quy định cho loại vật đang gắp."""
        return inverse(point, clockwise=self.label in CLOCKWISE_DROP)

    def safe_tick(self):
        try:
            self.tick()
        except ValueError as error:
            self.fail(str(error))

    def reset_counts(self, request, response):
        response.success = self.stage == 'idle' and not self.stopped
        if response.success:
            self.counts = dict.fromkeys(CLASSES, 0)
        response.message = 'Đã làm trống khay' if response.success else 'Robot chưa nghỉ'
        return response

    def receive(self, message):
        self.feedback.update(zip(message.name, message.position))

    def receive_models(self, message):
        self.models = dict(zip(message.name, message.pose))

    def receive_arrival(self, message):
        if self.stage != 'idle' or self.stopped:
            self.fail('Nhận sản phẩm mới khi robot chưa sẵn sàng')
            return
        if message.data.startswith('['):
            try:
                names = json.loads(message.data)
            except json.JSONDecodeError:
                self.fail('Danh sách vật trong đợt không hợp lệ')
                return
            if (not isinstance(names, list) or not 1 <= len(names) <= 5
                    or any(not isinstance(name, str) or not name.startswith('item_') for name in names)
                    or len(set(names)) != len(names)):
                self.fail('Danh sách vật trong đợt không hợp lệ')
                return
            self.batch_mode = True
        else:
            names = [message.data]
            self.batch_mode = False
        if self.batch_mode and self.camera_pick:
            if not self.encoder.ready:
                self.fail('Chưa nhận /workcell/belt_travel từ plugin; cần build lại arm_workcell')
                return
            self.tracker = BeltTracker(capacity=len(names))
            self.matched = {}
            self.belt_at_target = False
        else:
            self.tracker = None
        self.prefetched = None
        self.command('batch:' + ','.join(names))
        self.item_name = names[0]
        self.waiting_items = []
        self.batch_names = names if self.batch_mode else []
        self.classifications = {}
        self.scan_index = 0
        self.stage = 'batch_scan_wait' if self.batch_mode else 'start_feed'

    def receive_travel(self, message):
        self.encoder.add(self.get_clock().now().nanoseconds / 1e9, message.data)

    def receive_belt_event(self, message):
        if message.data == 'at_target':
            self.belt_at_target = True

    def receive_cycle(self, message):
        self.cycle_running = bool(json.loads(message.data).get('running'))

    def finish_item(self, now):
        if self.prefetched is None:   # 'stop' sẽ huỷ stop_at của vật kế tiếp
            self.command('stop')
        if self.tracker is not None and self.item_name:
            self.tracker.finish(self.cam_id(self.item_name))
        self.item_name = None
        if self.waiting_items:
            self.stage = 'batch_wait'
        elif self.passing_items:
            self.stage = 'drain'
        else:
            self.stage = 'idle'
            self.batch_mode = False
            self.tracker = None
        self.started = now

    def collect_gears(self, now):
        for name, settled_since in list(self.passing_items.items()):
            pose = self.models.get(name)
            inside = (pose is not None and -0.445 < pose.position.x < -0.295
                      and abs(pose.position.y + 0.22) < 0.05
                      and END_BIN_FLOOR < pose.position.z < 0.69)
            if not inside:
                self.passing_items[name] = None
            elif settled_since is None:
                self.passing_items[name] = now
            elif now - settled_since >= 1:
                self.counts['gearsd2'] += 1
                del self.passing_items[name]

    def publish_status(self):
        message = String()
        camera_ready = self.vision_time is not None and time.monotonic() - self.vision_time < 10
        state = 'busy'
        if self.stopped:
            state = 'fault'
        elif self.stage == 'idle':
            state = 'ready' if camera_ready else 'waiting_camera'
        message.data = json.dumps({'state': state,
                                   'stage': self.stage, 'counts': self.counts, 'item': self.item_name,
                                   'class': self.label, 'capacity': BIN_CAPACITY, 'error': self.error,
                                   'remaining': (len(self.batch_names) - sum(self.counts.values()) if self.batch_mode
                                                 else len(self.passing_items) + int(self.item_name is not None)),
                                   'camera_frame_age': self.frame_age})
        self.status.publish(message)

    def receive_detection(self, message):
        data = json.loads(message.data)
        now = self.get_clock().now().nanoseconds / 1e9
        self.frame_age = now - data['stamp']
        if not -0.5 <= self.frame_age <= 8:
            return
        self.vision_time = time.monotonic()
        if self.tracker is not None:
            self.track_frame(data)
        if self.stage not in ['inspect', 'batch_inspect'] or data['stamp'] < self.inspect_stamp or data['stamp'] <= self.last_detection_stamp:
            return
        self.last_detection_stamp = data['stamp']
        if self.tracker is not None:
            # Khớp theo ID của tracker (camera + quãng đường băng), không dùng toạ độ Gazebo.
            found = self.matched.get(self.cam_id(self.item_name))
            candidates = [found] if found is not None and found.get('class') in CLASSES else []
        else:
            pose = self.models.get(self.item_name)
            candidates = [item for item in data['objects'] if item.get('class') in CLASSES
                          and pose is not None and abs(item['world'][0] - pose.position.x) < 0.035
                          and abs(item['world'][1] - pose.position.y) < 0.035]
        if candidates:
            item = max(candidates, key=lambda candidate: candidate['confidence'])
            label = item['class']
            self.votes[label] += item['confidence']
            self.samples[label] += 1
            winner = self.votes.most_common(1)[0][0]
            self.inspected = self.samples[winner] >= 2 and self.votes[winner] / sum(self.votes.values()) >= 0.65
            if self.inspected:
                self.label = winner

    def cam_id(self, name):
        """ID camera (1, 2, ...) ứng với vật thứ k trong đợt: vật thứ k xuất hiện trên băng.

        Camera tự cấp ID, không dùng tên model. Tên chỉ cần để ra lệnh cho băng tải/plugin.
        """
        if self.tracker is None or name not in self.batch_names:
            return None
        return self.tracker.id_for(self.batch_names.index(name))

    def track_frame(self, data):
        encoder = self.encoder.at(data['stamp'])
        objects = [item for item in data['objects'] if item.get('class') in CLASSES]
        self.matched, created = self.tracker.update(objects, encoder)
        if encoder is not None:
            tracks = []
            for cam in self.tracker.order:
                if not self.tracker.tracks[cam].done:
                    x, y = self.tracker.estimate(cam, encoder)
                    tracks.append({'id': cam, 'world': [x, y]})
            message = String()
            message.data = json.dumps({'stamp': data['stamp'], 'tracks': tracks})
            self.track_publisher.publish(message)
        for cam in created:
            item = self.matched.get(cam)
            index = self.tracker.order.index(cam)
            model = self.batch_names[index] if index < len(self.batch_names) else '?'
            if item is not None:
                self.get_logger().info(
                    f"Camera gán id:{cam} {item['class']} tại x={item['world'][0]:.3f}, y={item['world'][1]:.3f} "
                    f"(vật thứ {index + 1} trong đợt = {model})")

    def receive_grasp(self, message):
        self.grasped = message.data

    def receive_collision(self, message):
        if not self.stopped:
            self.fail('Va chạm thực tế: ' + message.data)

    def command(self, value):
        if value == 'stop' or value.startswith('batch:'):
            self.belt_running = False
        elif value == 'run' or value.startswith(('feed:', 'pass:', 'stop_at:')):
            self.belt_running = True
        message = String()
        message.data = value
        self.commands.publish(message)

    def publish(self, joints, grip):
        command = JointTrajectory()
        command.header.frame_id = 'world'
        command.joint_names = JOINT_NAMES + ['gripper_left_joint', 'gripper_right_joint']
        point = JointTrajectoryPoint()
        point.positions = list(map(float, joints)) + [float(grip), float(grip)]
        command.points = [point]
        self.publisher.publish(command)

    def fail(self, reason):
        self.stopped = True
        self.error = reason
        self.prefetched = None
        self.command('stop')
        self.motion = None
        self.get_logger().error(reason + '; dừng an toàn, không tiếp tục gắp.')

    def prefetch_next(self):
        """Cho băng chạy tới điểm gắp của vật kế tiếp trong lúc tay đang đặt vật hiện tại.

        Chỉ gọi khi vật hiện tại đã được kẹp (plugin đã gỡ nó khỏi băng) và tay đã ở xa băng.
        """
        if self.tracker is None or not self.waiting_items or self.prefetched is not None:
            return
        name = self.waiting_items[0]
        target = self.tracker.pick_encoder(self.cam_id(name), PICK[0])
        if target is None:
            return   # không đo được: quay về quy trình tuần tự cũ
        self.prefetched = name
        self.belt_at_target = False
        self.travel_target = target
        self.command(f'stop_at:{target:.5f}')

    def next_hover_pose(self):
        """Tư thế treo cách điểm gắp 8.3 cm của vật đã prefetch (y lấy từ camera), hoặc None."""
        if self.prefetched is None or self.tracker is None:
            return None
        estimate = self.tracker.estimate(self.cam_id(self.prefetched), self.encoder.latest)
        if estimate is None:
            return None
        try:
            return inverse(np.array([PICK[0], estimate[1], GRASP_HEIGHT + 0.083]))
        except ValueError:
            return None

    def move(self, target, next_stage, carrying=False, mode='free'):
        current = np.array([self.feedback[name] for name in JOINT_NAMES])
        try:
            self.scene.path(current, target, carrying, grip=self.grip)
        except ValueError as error:
            self.fail(str(error))
            return
        now = self.get_clock().now().nanoseconds / 1e9
        delta = float(np.max(np.abs(target - current)))
        if delta < 0.004:
            # Đã ở sẵn tư thế (ví dụ đã treo sẵn trên điểm gắp): không cần chạy.
            self.hold_joints = target.copy()
            self.stage = next_stage
            self.started = now
            return
        vmax, min_time = MOTION[mode]
        # Profile quintic: vận tốc đỉnh = 1.875 x vận tốc trung bình.
        duration = max(min_time, 1.875 * delta / vmax)
        self.motion_queued_at = now
        self.motion = (None, duration, current, target, next_stage)

    def tick(self):
        if not all(name in self.feedback for name in JOINT_NAMES):
            return
        now = self.get_clock().now().nanoseconds / 1e9
        actual = np.array([self.feedback[name] for name in JOINT_NAMES])
        if self.hold_joints is None:
            self.hold_joints = actual.copy()
        if self.stopped:
            self.publish(actual, self.grip)
            return
        self.collect_gears(now)
        if self.motion is not None:
            start, duration, origin, target, next_stage = self.motion
            if start is None:
                self.publish(origin, self.grip)
                if now <= self.motion_queued_at:
                    return
                start = now
                self.motion = (start, duration, origin, target, next_stage)
            fraction = min(1.0, max(0.0, (now - start) / duration))
            eased = fraction ** 3 * (10 - 15 * fraction + 6 * fraction ** 2)
            self.publish(origin + (target - origin) * eased, self.grip)
            if fraction >= 1 and np.max(np.abs(actual - target)) < 0.015:
                self.hold_joints = target.copy()
                self.motion = None
                self.stage = next_stage
                self.started = now
            elif now - start > duration + 5:
                self.fail('Robot không đạt tư thế yêu cầu')
            return
        self.publish(self.hold_joints, self.grip)
        if self.stage == 'home':
            self.move(self.home, 'idle')
            return
        if self.stage == 'idle':
            return
        if self.stage == 'batch_scan_wait':
            if self.cycle_running:
                self.inspected = False
                self.label = None
                self.votes.clear()
                self.samples.clear()
                self.command('feed:' + self.item_name)
                self.stage = 'batch_feed'
                self.started = now
            return
        if self.stage == 'batch_wait':
            if self.cycle_running:
                self.item_name = self.waiting_items.pop(0)
                self.stage = 'start_feed'
            return
        if self.stage == 'drain':
            if not self.passing_items:
                self.finish_item(now)
            elif not self.batch_mode or self.cycle_running:
                if not self.belt_running:
                    self.command('run')
                if now - self.started > 35:
                    self.fail('Gear chưa vào hộp cuối băng tải')
            else:
                if self.belt_running:
                    self.command('stop')
                self.started = now
            return
        item_name = self.item_name
        pose = self.models.get(item_name)
        if pose is None:
            return
        if self.stage == 'batch_feed':
            if self.tracker is not None:
                estimate = self.tracker.estimate(self.cam_id(item_name), self.encoder.latest)
                arrived = estimate is not None and estimate[0] <= 0.46
            else:
                arrived = pose.position.x <= 0.46
            if arrived:
                self.command('stop')
                self.stage = 'batch_inspect'
                self.inspect_stamp = now + 0.1
                self.started = now
            elif now - self.started > 35:
                self.fail('Đợt vật chưa đi qua camera đúng hạn')
        elif self.stage == 'batch_inspect':
            if self.inspected:
                self.classifications[item_name] = self.label
                if self.label == 'gearsd2':
                    self.passing_items[item_name] = None
                    self.command('pass:' + item_name)
                    self.command('stop')
                self.scan_index += 1
                if self.scan_index < len(self.batch_names):
                    self.item_name = self.batch_names[self.scan_index]
                    self.stage = 'batch_scan_wait'
                else:
                    self.waiting_items = [name for name in self.batch_names if self.classifications[name] != 'gearsd2']
                    self.item_name = None
                    self.stage = 'batch_wait' if self.waiting_items else 'drain'
                self.started = now
            elif now - self.started > 30:
                self.fail('AI chưa xác nhận được vật trong đợt; băng tải dừng an toàn')
        elif self.stage == 'start_feed':
            self.label = self.classifications.get(item_name)
            self.inspected = self.label is not None
            self.votes.clear()
            self.samples.clear()
            if self.tracker is not None:
                target = self.tracker.pick_encoder(self.cam_id(item_name), PICK[0])
                if target is None:
                    self.fail(f'Camera chưa đo được toạ độ của {item_name}')
                    return
                if self.prefetched == item_name:
                    self.prefetched = None   # băng đã chạy tới điểm gắp từ lúc tay còn đang đặt vật trước
                else:
                    self.belt_at_target = False
                    self.travel_target = target
                    self.command(f'stop_at:{target:.5f}')
                self.stage = 'travel'
            else:
                self.command('feed:' + item_name)
                self.stage = 'feed'
            self.started = now
        elif self.stage == 'travel':
            if self.belt_at_target:
                self.belt_running = False
                camera_id = self.cam_id(item_name)
                estimate = self.tracker.estimate(camera_id, self.encoder.latest)
                if estimate is None:
                    self.fail(f'Mất toạ độ camera của {item_name}')
                    return
                if not self.inspected:
                    self.fail('AI chưa có đủ ảnh đồng thuận; không dùng màu hoặc tên model để đoán loại')
                    return
                self.pick_position = np.array([PICK[0], estimate[1], GRASP_HEIGHT])
                error = math.hypot(pose.position.x - PICK[0], pose.position.y - estimate[1]) * 1000
                self.get_logger().info(
                    f'id:{camera_id} = {item_name} ({self.label}): camera→robot x={PICK[0]:.3f}, y={estimate[1]:.3f}; '
                    f'Gazebo x={pose.position.x:.3f}, y={pose.position.y:.3f}; sai số {error:.1f} mm')
                self.drop = np.array(drop_point(self.label, self.counts[self.label]))
                self.move(inverse(self.pick_position + [0, 0, 0.083]), 'approach')
            elif now - self.started > 40:
                self.fail('Băng tải chưa tới điểm gắp theo quãng đường băng')
        elif self.stage == 'feed':
            if now - self.started > 35:
                self.fail('Băng tải/camera không hoàn tất kiểm tra')
            elif not self.inspected and pose.position.x <= 0.46:
                self.command('stop')
                self.stage = 'inspect'
                self.started = now
                self.inspect_stamp = now + 0.1
                self.votes.clear()
                self.samples.clear()
            elif pose.position.x <= PICK[0] + 0.002:
                self.command('stop')
                if not self.inspected:
                    self.fail('AI chưa có đủ ảnh đồng thuận; không dùng màu hoặc tên model để đoán loại')
                    return
                self.get_logger().info(f'AI camera: {self.label}, {self.samples[self.label]} ảnh đồng thuận')
                self.pick_position = np.array([pose.position.x, pose.position.y, GRASP_HEIGHT])
                self.drop = np.array(drop_point(self.label, self.counts[self.label]))
                self.move(inverse(self.pick_position + [0, 0, 0.083]), 'approach')
        elif self.stage == 'inspect':
            if self.inspected:
                if self.counts[self.label] >= BIN_CAPACITY:
                    self.fail('Khay đã đầy; cần làm trống trước khi tiếp tục')
                    return
                self.command(('pass:' if self.label == 'gearsd2' else 'feed:') + item_name)
                if self.label == 'gearsd2':
                    self.passing_items[item_name] = None
                    self.finish_item(now)
                else:
                    self.stage = 'feed'
                self.started = now
            elif now - self.started > 30:
                self.fail('AI chưa nhận diện đủ ảnh khi vật dừng dưới camera; kiểm tra hiệu năng và model')
        elif self.stage == 'approach':
            self.move(inverse(self.pick_position), 'close', mode='contact')
        elif self.stage == 'close':
            self.grip = max(CLOSED, self.grip - 0.0006)
            if self.grasped == item_name:
                self.get_logger().info(f'Hai ngón đã tiếp xúc và giữ {item_name}')
                offset = pose.position.z - tip(actual)[2]
                self.drop[2] = BIN_FLOOR_TOP + PRODUCTS[self.label]['height'] / 2 + PLACEMENT_CLEARANCE - offset
                self.stage = 'lift'
            elif now - self.started > 5:
                self.fail('Không có tiếp xúc hai ngón; không nâng vật')
        elif self.stage == 'lift':
            self.move(inverse(self.pick_position + [0, 0, 0.083]), 'transfer', True, mode='lift')
        elif self.stage == 'transfer':
            try:
                target = self.drop_pose(self.drop + [0, 0, RETREAT_HEIGHT])
                self.scene.path(actual, target, True, grip=self.grip)
            except ValueError:
                target = None
            if target is not None:
                self.move(target, 'lower', True, mode='carry')
                return
            transit = inverse(np.array([0.012 + 0.18 * math.cos(actual[0]), ROBOT_Y + 0.18 * math.sin(actual[0]), 0.84]))
            transit[0] = actual[0]   # giữ nguyên góc khớp 1 hiện tại, tránh nhảy 2*pi
            self.move(transit, 'rotate', True, mode='carry')
        elif self.stage == 'rotate':
            goal = actual.copy()
            goal[0] = self.drop_pose(self.drop + [0, 0, RETREAT_HEIGHT])[0]
            self.move(goal, 'above_drop', True, mode='carry')
        elif self.stage == 'above_drop':
            self.move(self.drop_pose(self.drop + [0, 0, RETREAT_HEIGHT]), 'lower', True, mode='carry')
        elif self.stage == 'lower':
            self.prefetch_next()   # tay đã ở trên khay, xa băng: cho băng đi lấy vật kế tiếp
            self.move(self.drop_pose(self.drop), 'open', True, mode='contact')
        elif self.stage == 'open':
            self.grip = min(RELEASE_GRIP, self.grip + 0.001)
            if self.grasped and self.feedback.get('gripper_left_joint', 0) > RELEASE_GRIP - 0.0002:
                self.command('release')
            if not self.grasped and self.grip >= RELEASE_GRIP:
                self.stage = 'settle'
                self.started = now
        elif self.stage == 'settle':
            if now - self.started > 1 and not self.grasped:
                self.move(self.drop_pose(self.drop + [0, 0, RETREAT_HEIGHT]), 'spread', mode='contact')
            elif now - self.started > 5:
                self.fail('Khớp giữ vật chưa tháo sau khi mở kẹp')
        elif self.stage == 'spread':
            self.grip = min(OPEN, self.grip + 0.001)
            if self.grip >= OPEN and self.feedback.get('gripper_left_joint', 0) > 0.015:
                self.stage = 'return'
        elif self.stage == 'return':
            hover = self.next_hover_pose()
            if hover is not None:
                try:
                    self.scene.path(actual, hover, False, grip=self.grip)
                except ValueError:
                    hover = None   # đường thẳng không an toàn -> về home như cũ
            self.move(hover if hover is not None else self.home, 'next', mode='free')
        elif self.stage == 'next':
            expected_height = BIN_FLOOR_TOP + PRODUCTS[self.label]['height'] / 2
            if abs(pose.position.x - self.drop[0]) > 0.03 or abs(pose.position.y - self.drop[1]) > 0.03 or abs(pose.position.z - expected_height) > 0.006:
                self.fail('Vật chưa nằm ổn định trong ô nhận')
                return
            self.counts[self.label] += 1
            self.get_logger().info(f'Đã phân loại {item_name} vào khay {self.label}.')
            self.finish_item(now)


def main():
    rclpy.init()
    node = AutoSort()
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