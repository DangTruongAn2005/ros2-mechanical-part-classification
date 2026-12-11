#!/usr/bin/env python3
import json
import math
import random
from functools import partial
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_directory
from gazebo_msgs.srv import DeleteEntity, SpawnEntity
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger

from products import BELT_TOP, BIN_CAPACITY, CLASSES, PRODUCTS, product_sdf

# Spawn ngẫu nhiên 2D trên băng tải (toạ độ world, đơn vị mét).
# Mặt băng: x -0.26..1.14, y -0.31..-0.13. Mỗi vật được bốc (x, y) tự do trong vùng spawn,
# chỉ được đặt nếu đủ xa mọi vật đã đặt; nếu thử nhiều lần vẫn không an toàn thì không spawn vật đó
# (đợt có thể ít hơn BATCH_SIZE vật).
SPAWN_X_RANGE = (0.74, 1.06)
BELT_Y_RANGE = (-0.31, -0.13)   # mặt băng, không tính thành băng
EDGE_MARGIN = 0.01              # vật cách mép băng ít nhất ngần này (tính từ mép vật)
NUT_ROBOT_SIDE_Y = -0.17        # giới hạn y (tâm nut) phía robot: nut nằm gần thành băng phía robot hơn mức này thì gripper không gắp được
CLEARANCE = 0.03                # khoảng hở mép-mép tối thiểu giữa hai vật
MIN_DX = 0.02                   # hai vật khác nhau tối thiểu 2 cm theo x để camera cấp ID đúng thứ tự
MAX_TRIES = 50                  # số lần bốc lại cho mỗi vật trước khi bỏ không spawn
END_BIN_CENTER_Y = -0.22        # gear đi thẳng vào hộp cuối băng nên phải nằm lọt giữa hai tường hộp
END_BIN_HALF_WIDTH = 0.059
BATCH_SIZE = 5


class ProductSpawner(Node):
    def __init__(self):
        super().__init__('product_spawner')
        self.declare_parameter('seed', -1)
        seed = self.get_parameter('seed').value
        self.random = random.Random(None if seed < 0 else seed)
        self.folder = Path(get_package_share_directory('arm_demo'))
        self.spawn = self.create_client(SpawnEntity, '/spawn_entity')
        self.arrival = self.create_publisher(String, '/workcell/arrival', 10)
        self.create_subscription(String, '/workcell/status', self.receive_status,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.service = self.create_service(Trigger, '/workcell/spawn_random', self.request)
        self.class_services = [self.create_service(Trigger, f'/workcell/spawn_{label}',
                                                   partial(self.request, label=label)) for label in CLASSES]
        self.status = {}
        self.pending = None
        self.sequence = 0
        self.awaiting_accept = False
        self.running = False
        self.error = None
        self.batch = 0
        self.batch_labels = []
        self.batch_positions = []
        self.queue = []
        self.entities = []
        self.active = False
        self.cleanup = None
        self.resetting = None
        self.delete = self.create_client(DeleteEntity, '/delete_entity')
        self.reset = self.create_client(Trigger, '/workcell/reset_counts')
        self.run_status = self.create_publisher(String, '/workcell/cycle',
                                               QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_service(Trigger, '/workcell/start', self.start_cycle)
        self.create_service(Trigger, '/workcell/stop', self.stop_cycle)
        self.create_timer(0.3, self.publish_cycle)
        self.create_timer(0.05, self.poll)

    def publish_cycle(self):
        message = String()
        message.data = json.dumps({'running': self.running, 'batch': self.batch,
                                   'remaining': len(self.queue) + len(self.batch_labels)
                                   + (self.status.get('remaining', 1) if self.active else 0)
                                   + int(self.pending is not None and self.pending[2]),
                                   'cleaning': self.cleanup is not None or self.resetting is not None,
                                   'error': self.error})
        self.run_status.publish(message)

    def start_cycle(self, request, response):
        if self.error or self.status.get('state') not in ['ready', 'busy']:
            response.message = self.error or 'Chờ robot và camera AI sẵn sàng.'
            return response
        self.running = True
        response.success = True
        response.message = 'Bắt đầu đợt 5 vật cùng chạy; hai loại nut được gắp, gear đi cuối băng tải.'
        return response

    def stop_cycle(self, request, response):
        self.running = False
        response.success = True
        response.message = 'Dừng cả băng tải sau khi xử lý xong vật hiện tại; Bắt đầu để tiếp tục.'
        return response

    def receive_status(self, message):
        self.status = json.loads(message.data)
        if self.status.get('state') in ['busy', 'fault']:
            self.awaiting_accept = False

    def request(self, request, response, label=None):
        if self.error:
            response.message = self.error
            return response
        if self.running or self.queue or self.batch_labels or self.cleanup is not None or self.resetting is not None:
            response.message = 'Đang có chu trình tự động; dùng Bắt đầu/Dừng để điều khiển.'
            return response
        if self.pending is not None or self.awaiting_accept or self.status.get('state') != 'ready':
            response.message = 'Robot chưa sẵn sàng hoặc đang phân loại sản phẩm.'
            return response
        if not self.spawn.service_is_ready() or self.arrival.get_subscription_count() == 0:
            response.message = 'Đang chờ Gazebo và bộ điều khiển.'
            return response
        available = [label for label in CLASSES if self.status.get('counts', {}).get(label, 0) < BIN_CAPACITY]
        if not available:
            response.message = 'Cả ba khay đã đầy; chạy lại mô phỏng để làm trống khay.'
            return response
        if label is None:
            label = self.random.choice(available)
        elif label not in available:
            response.message = f'Khay {label} đã đầy; không sinh thêm loại này.'
            return response
        self.spawn_item(label)
        self.awaiting_accept = True
        response.success = True
        response.message = f'Đã nhận yêu cầu sinh sản phẩm {label}.'
        self.status['state'] = 'spawning'
        return response

    @staticmethod
    def y_limits(label):
        """Dải y (y_low phía đối diện robot, y_high phía robot) cho tâm vật `label`."""
        radius = PRODUCTS[label]['diameter'] / 2
        y_low = BELT_Y_RANGE[0] + radius + EDGE_MARGIN
        y_high = BELT_Y_RANGE[1] - radius - EDGE_MARGIN
        if label == CLASSES[0]:
            # gear: không để rơi ra ngoài tường hộp cuối băng
            limit = END_BIN_HALF_WIDTH - radius - 0.003
            y_low = max(y_low, END_BIN_CENTER_Y - limit)
            y_high = min(y_high, END_BIN_CENTER_Y + limit)
        else:
            # nut: cắt bớt dải ở phía robot (phía đối diện giữ nguyên)
            y_high = min(y_high, NUT_ROBOT_SIDE_Y)
        return y_low, y_high

    def sample_batch(self, count):
        """Bốc ngẫu nhiên tối đa `count` vật, mỗi vật (loại, x, y) tự do trên mặt băng.

        Một vật chỉ được đặt nếu cách mọi vật đã đặt >= CLEARANCE (mép-mép) và lệch x >= MIN_DX;
        bốc lại tối đa MAX_TRIES lần, vẫn không an toàn thì bỏ, không spawn vật đó.
        Kết quả sắp theo x tăng dần (bằng nhau thì y nhỏ trước): vật đầu là vật gần robot nhất,
        auto_sort xử lý theo thứ tự tên item_0001, item_0002, ...
        """
        placed = []
        for _ in range(count):
            label = self.random.choice(CLASSES)
            radius = PRODUCTS[label]['diameter'] / 2
            y_low, y_high = self.y_limits(label)
            for _ in range(MAX_TRIES):
                x = self.random.uniform(*SPAWN_X_RANGE)
                y = self.random.uniform(y_low, y_high)
                if all(math.hypot(x - other_x, y - other_y) >= radius + other_radius + CLEARANCE
                       and abs(x - other_x) >= MIN_DX
                       for other_x, other_y, _, other_radius in placed):
                    placed.append((x, y, label, radius))
                    break
        placed.sort(key=lambda item: (item[0], item[1]))
        return [(label, x, y) for x, y, label, _ in placed]

    def spawn_item(self, label, batch_item=False):
        self.sequence += 1
        name = f'item_{self.sequence:04d}'
        command = SpawnEntity.Request()
        command.name = name
        command.xml = product_sdf(name, label, self.folder)
        if batch_item and self.batch_positions:
            spawn_x, spawn_y = self.batch_positions.pop(0)
        else:
            # spawn đơn: nutsteel ở giới hạn y phía robot, nutbonze ở giới hạn y phía đối diện robot
            y_low, y_high = self.y_limits(label)
            spawn_x = 0.74
            spawn_y = {'nutsteel': y_high, 'nutbonze': y_low}.get(label, -0.22)
        command.initial_pose.position.x = spawn_x
        command.initial_pose.position.y = spawn_y
        command.initial_pose.position.z = BELT_TOP + PRODUCTS[label]['height'] / 2 + 0.001
        command.initial_pose.orientation.w = 1.0
        self.pending = (self.spawn.call_async(command), name, batch_item)

    def poll(self):
        if self.error:
            return
        if self.status.get('state') == 'fault':
            self.running = False
            return
        if self.cleanup is not None:
            if not self.cleanup.done():
                return
            try:
                result = self.cleanup.result()
                if not result.success:
                    raise RuntimeError(result.status_message)
                self.entities.pop(0)
            except Exception as error:
                self.running = False
                self.error = f'Không thể làm trống khay: {error}; cần khởi động lại mô phỏng.'
                self.get_logger().error(self.error)
                return
            self.cleanup = None
        if self.resetting is not None:
            if not self.resetting.done():
                return
            try:
                if not self.resetting.result().success:
                    raise RuntimeError('Robot từ chối reset khay')
            except Exception as error:
                self.running = False
                self.error = f'{error}; cần khởi động lại mô phỏng.'
                self.get_logger().error(self.error)
                return
            self.resetting = None
            self.status['counts'] = dict.fromkeys(CLASSES, 0)
        if self.pending is None:
            if self.active and not self.awaiting_accept and self.status.get('state') == 'ready':
                self.active = False
            if not self.running or self.active or self.awaiting_accept or self.status.get('state') != 'ready':
                return
            if self.batch_labels:
                self.spawn_item(self.batch_labels.pop(0), True)
            elif self.queue:
                message = String()
                message.data = json.dumps(self.queue)
                self.queue = []
                self.arrival.publish(message)
                self.active = True
                self.awaiting_accept = True
                self.status['state'] = 'busy'
            elif self.entities:
                if self.delete.service_is_ready():
                    command = DeleteEntity.Request()
                    command.name = self.entities[0]
                    self.cleanup = self.delete.call_async(command)
            elif any(self.status.get('counts', {}).values()):
                if self.reset.service_is_ready():
                    self.resetting = self.reset.call_async(Trigger.Request())
            elif self.spawn.service_is_ready() and self.arrival.get_subscription_count():
                self.batch += 1
                plan = self.sample_batch(BATCH_SIZE)
                self.batch_labels = [label for label, _, _ in plan]
                self.batch_positions = [(x, y) for _, x, y in plan]
                self.get_logger().info(f'Đợt {self.batch}: spawn {len(plan)}/{BATCH_SIZE} vật (bỏ vật không đủ an toàn)')
            return
        future, name, batch_item = self.pending
        if not future.done():
            return
        self.pending = None
        try:
            result = future.result()
            if not result.success:
                self.running = False
                self.error = result.status_message
                self.awaiting_accept = False
                self.get_logger().error(result.status_message)
                return
        except Exception as error:
            self.running = False
            self.error = str(error)
            self.awaiting_accept = False
            self.get_logger().error(str(error))
            return
        self.entities.append(name)
        if batch_item:
            self.queue.append(name)
            return
        self.status['state'] = 'busy'
        message = String()
        message.data = name
        self.arrival.publish(message)
        self.get_logger().info(f'Spawned {name}; chờ camera AI quyết định loại.')


def main():
    rclpy.init()
    node = ProductSpawner()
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