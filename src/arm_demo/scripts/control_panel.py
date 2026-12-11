#!/usr/bin/env python3
"""Manual position control for the Gazebo OpenManipulator-X model."""
import math
import time
import signal
import tkinter as tk
from tkinter import ttk
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
import xml.etree.ElementTree as ET

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


class ArmControl(Node):
    def __init__(self):
        super().__init__('arm_manual_control')
        self.publisher = self.create_publisher(
            JointTrajectory, '/arm/set_joint_trajectory', 1)
        self.positions = {}
        self.feedback_time = 0.0
        self.create_subscription(JointState, '/joint_states', self.feedback,
                                 qos_profile_sensor_data)

    def feedback(self, message):
        self.positions.update(zip(message.name, message.position))
        self.feedback_time = time.monotonic()

    def command(self, positions):
        message = JointTrajectory()
        message.header.frame_id = 'world'
        message.joint_names = ['joint1', 'joint2', 'joint3', 'joint4',
                               'gripper_left_joint', 'gripper_right_joint']
        point = JointTrajectoryPoint()
        point.positions = list(positions[:4]) + [positions[4], positions[4]]
        message.points = [point]
        self.publisher.publish(message)


class ControlPanel:
    def __init__(self, root, node):
        self.root, self.node = root, node
        self.running = True
        self.initialized = False
        self.hold = False
        self.current = [0.0] * 5
        self.last_tick = time.monotonic()
        self.variables, self.actual, self.scales = [], [], []
        root.title('Điều khiển cánh tay — OpenManipulator-X')
        root.geometry('660x520')
        root.minsize(620, 490)
        frame = ttk.Frame(root, padding=18)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='ĐIỀU KHIỂN TỪNG KHỚP',
                  font=('Sans', 17, 'bold')).pack(anchor='w')
        ttk.Label(frame, text='4 khớp quay + bộ kẹp • Kéo thanh trượt để di chuyển',
                  font=('Sans', 10)).pack(anchor='w', pady=(5, 14))
        self.status = tk.StringVar(value='Đang chờ robot trong Gazebo…')
        ttk.Label(frame, textvariable=self.status).pack(anchor='w', pady=(0, 8))
        robot = ET.parse(Path(get_package_share_directory('arm_demo')) / 'urdf/robot.urdf').getroot()
        labels = ['DOF 1 — Đế xoay', 'DOF 2 — Vai', 'DOF 3 — Khuỷu',
                  'DOF 4 — Cổ tay', 'Bộ kẹp — Độ dịch mỗi ngón']
        names = ['joint1', 'joint2', 'joint3', 'joint4', 'gripper_left_joint']
        self.names = names
        for i, (label, name) in enumerate(zip(labels, names)):
            row = ttk.Frame(frame)
            row.pack(fill='x', pady=5)
            value = tk.DoubleVar(value=0)
            actual = tk.StringVar(value='Thực tế: —')
            self.variables.append(value)
            self.actual.append(actual)
            ttk.Label(row, text=label, width=28).grid(row=0, column=0, sticky='w')
            target = tk.StringVar()
            def update_target(*_, v=value, t=target, index=i):
                t.set(f'{v.get():.1f} ' + ('°' if index < 4 else 'mm'))
            value.trace_add('write', update_target)
            update_target()
            ttk.Label(row, textvariable=target, width=12).grid(row=0, column=1)
            ttk.Label(row, textvariable=actual, width=19).grid(row=0, column=2)
            limit = robot.find(f"joint[@name='{name}']/limit")
            factor = 180 / math.pi if i < 4 else 1000
            scale = ttk.Scale(row, from_=float(limit.get('lower')) * factor,
                              to=float(limit.get('upper')) * factor, variable=value)
            scale.grid(row=1, column=0, columnspan=3, sticky='ew', pady=(4, 0))
            scale.state(['disabled'])
            self.scales.append(scale)
            row.columnconfigure(0, weight=1)
        buttons = ttk.Frame(frame)
        buttons.pack(fill='x', pady=(16, 8))
        ttk.Button(buttons, text='Về vị trí 0', command=self.zero).pack(side='left', padx=4)
        ttk.Button(buttons, text='Mở kẹp', command=lambda: self.variables[4].set(19)).pack(side='left', padx=4)
        ttk.Button(buttons, text='Đóng kẹp', command=lambda: self.variables[4].set(-10)).pack(side='left', padx=4)
        self.pause_button = ttk.Button(buttons, text='Giữ vị trí', command=self.toggle_hold)
        self.pause_button.pack(side='left', padx=4)
        ttk.Label(frame, text='Chế độ thủ công: băng tải không chạy. Không mô phỏng lực kẹp.\n'
                  'Dùng automatic:=true để chạy chu trình gắp tự động.').pack(anchor='w', pady=6)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(50, self.tick)

    def zero(self):
        for value in self.variables:
            value.set(0)

    def toggle_hold(self):
        self.hold = not self.hold
        self.pause_button.configure(text='Tiếp tục' if self.hold else 'Giữ vị trí')

    def tick(self):
        if not self.running or not rclpy.ok():
            return
        rclpy.spin_once(self.node, timeout_sec=0)
        now = time.monotonic()
        dt = min(now - self.last_tick, 0.1)
        self.last_tick = now
        ready = (self.node.publisher.get_subscription_count() > 0
                 and now - self.node.feedback_time < 2
                 and all(name in self.node.positions for name in self.names))
        if ready:
            if not self.initialized:
                self.current = [self.node.positions[name] for name in self.names]
                for i, value in enumerate(self.current):
                    self.variables[i].set(math.degrees(value) if i < 4 else value * 1000)
                self.initialized = True
            self.status.set('Đã kết nối Gazebo • ' + ('Đang giữ vị trí' if self.hold else 'Sẵn sàng điều khiển'))
            for scale in self.scales:
                scale.state(['!disabled'])
            for i, name in enumerate(self.names):
                pos = self.node.positions[name]
                self.actual[i].set(f'Thực tế: {math.degrees(pos):.1f}°' if i < 4
                                   else f'Thực tế: {pos * 1000:.1f} mm')
            if not self.hold:
                for i, value in enumerate(self.variables):
                    target = math.radians(value.get()) if i < 4 else value.get() / 1000
                    step = (math.radians(45) if i < 4 else 0.025) * dt
                    self.current[i] += max(-step, min(step, target - self.current[i]))
            # Reapply positions so the manual pose remains held in simulation.
            self.node.command(self.current)
        else:
            self.status.set('Đang chờ robot / kết nối Gazebo…')
            for scale in self.scales:
                scale.state(['disabled'])
        self.root.after(50, self.tick)

    def close(self):
        self.running = False
        self.root.destroy()


def main():
    rclpy.init()
    node = ArmControl()
    try:
        root = tk.Tk()
        panel = ControlPanel(root, node)
        signal.signal(signal.SIGINT, lambda *_: panel.close())
        signal.signal(signal.SIGTERM, lambda *_: panel.close())
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
