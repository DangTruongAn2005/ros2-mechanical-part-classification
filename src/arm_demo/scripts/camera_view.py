#!/usr/bin/env python3
import signal
import json
import tkinter as tk
from tkinter import ttk

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger
from products import CLASSES


def main():
    rclpy.init()
    node = rclpy.create_node('inspection_camera_view')
    root = tk.Tk()
    root.title('AI phân loại — gearsd2 / nutbonze / nutsteel')
    status = tk.StringVar(value='Đang chờ robot và model AI…')
    counts = tk.StringVar(value='Cuối băng tải: gearsd2 | Hai khay robot: nutbonze / nutsteel')
    ttk.Label(root, textvariable=status, padding=8).pack()
    ttk.Label(root, textvariable=counts, padding=6).pack()
    clients = {kind: node.create_client(Trigger, '/workcell/spawn_' + kind) for kind in ['random', *CLASSES]}
    clients.update({kind: node.create_client(Trigger, '/workcell/' + kind) for kind in ['start', 'stop']})
    pending = None
    state = {}
    cycle = {}
    cycle_text = tk.StringVar(value='Chu trình chưa bắt đầu')
    ttk.Label(root, textvariable=cycle_text).pack()

    def spawn(kind):
        nonlocal pending
        client = clients[kind]
        if not client.service_is_ready():
            status.set('Chưa kết nối dịch vụ spawn.')
            return
        pending = client.call_async(Trigger.Request())
        for button in buttons.values():
            button.state(['disabled'])
        if kind in ['start', 'stop']:
            status.set('Đang bắt đầu chu trình…' if kind == 'start' else 'Đang yêu cầu dừng cấp vật…')
        else:
            status.set('Đang sinh sản phẩm ' + ('ngẫu nhiên' if kind == 'random' else kind) + '…')

    buttons = {}
    controls = ttk.Frame(root)
    controls.pack(pady=6)
    for kind, title in [('start', 'Bắt đầu — 5 vật / đợt'), ('stop', 'Dừng')]:
        buttons[kind] = ttk.Button(controls, text=title, command=lambda selected=kind: spawn(selected))
        buttons[kind].pack(side='left', padx=6)
    buttons['random'] = ttk.Button(root, text='Spawn ngẫu nhiên sản phẩm', command=lambda: spawn('random'))
    buttons['random'].pack(pady=6)
    specific = ttk.Frame(root)
    specific.pack(pady=(0, 6))
    for kind in CLASSES:
        buttons[kind] = ttk.Button(specific, text='Spawn ' + kind.upper(), command=lambda label=kind: spawn(label))
        buttons[kind].pack(side='left', padx=6)
    for button in buttons.values():
        button.state(['disabled'])
    label = tk.Label(root, text='Đang chờ /inspection/processed_image…')
    label.pack()
    bridge = CvBridge()

    def receive(message):
        frame = cv2.cvtColor(bridge.imgmsg_to_cv2(message, 'bgr8'), cv2.COLOR_BGR2RGB)
        height, width = frame.shape[:2]
        data = f'P6\n{width} {height}\n255\n'.encode() + frame.tobytes()
        label.image = tk.PhotoImage(data=data, format='PPM')
        label.configure(image=label.image, text='')

    subscription = node.create_subscription(Image, '/inspection/processed_image', receive, qos_profile_sensor_data)

    def receive_status(message):
        nonlocal state
        state = json.loads(message.data)
        status.set(f"Robot: {state['state']} / {state['stage']} | AI: {state.get('class') or 'chờ nhận diện'}")
        if state['state'] == 'waiting_camera':
            status.set('Đang chờ ảnh AI mới; không cần có sản phẩm để mở nút spawn.')
            if state.get('camera_frame_age') is not None:
                status.set(f"Ảnh AI đang trễ {state['camera_frame_age']:.1f}s; chờ xử lý hoặc kiểm tra camera.")
        elif state['stage'] in ['inspect', 'batch_inspect']:
            status.set('Sản phẩm đang dừng dưới camera; AI đang xác nhận loại…')
        if state.get('error'):
            status.set(state['error'])
        values = state['counts']
        capacity = state['capacity']
        counts.set(f"Cuối băng tải GEARSD2: {values['gearsd2']}/{capacity} | NUTBONZE: {values['nutbonze']}/{capacity} | NUTSTEEL: {values['nutsteel']}/{capacity}")

    def receive_cycle(message):
        nonlocal cycle
        cycle = json.loads(message.data)
        mode = 'Đang chạy' if cycle['running'] else 'Đã dừng cấp vật'
        cycle_text.set(f"{mode} | Đợt {cycle['batch']} | Còn {cycle['remaining']} vật" +
                       (' | Đang làm trống khay' if cycle['cleaning'] else ''))
        if cycle.get('error'):
            cycle_text.set(cycle['error'])

    cycle_subscription = node.create_subscription(String, '/workcell/cycle', receive_cycle,
                                                   QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    status_subscription = node.create_subscription(String, '/workcell/status', receive_status,
                                                    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def tick():
        nonlocal pending
        if rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0)
            if pending is not None and pending.done():
                try:
                    result = pending.result()
                    status.set(result.message)
                except Exception as error:
                    status.set(str(error))
                pending = None
            ready = pending is None and state.get('state') == 'ready'
            capacity = state.get('capacity', 0)
            values = state.get('counts', {})
            for kind, button in buttons.items():
                space = any(value < capacity for value in values.values()) if kind == 'random' else values.get(kind, capacity) < capacity
                enabled = ready and space and clients[kind].service_is_ready()
                enabled = enabled and not cycle.get('running') and not cycle.get('remaining') and not cycle.get('cleaning') and not cycle.get('error')
                if kind == 'start':
                    resumable = ready or state.get('stage') in ['batch_wait', 'batch_scan_wait', 'drain']
                    enabled = pending is None and resumable and not cycle.get('running') and not cycle.get('error') and clients[kind].service_is_ready()
                elif kind == 'stop':
                    enabled = pending is None and cycle.get('running', False) and clients[kind].service_is_ready()
                button.state(['!disabled'] if enabled else ['disabled'])
            root.after(40, tick)

    signal.signal(signal.SIGINT, lambda *args: root.destroy())
    signal.signal(signal.SIGTERM, lambda *args: root.destroy())
    root.after(40, tick)
    try:
        root.mainloop()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
