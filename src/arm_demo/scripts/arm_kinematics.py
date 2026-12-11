import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from products import GRASP_HEIGHT, ROBOT_Y


BASE_HEIGHT = 0.75
YAW_MIN = -3.75   # giới hạn dưới khớp 1 (rad); mở rộng hơn -pi để quay theo chiều kim đồng hồ tới khay nutbonze (phải khớp với urdf/robot.urdf)
GRASP_OFFSET = 0.132
PICK = np.array([0.0, -0.22, GRASP_HEIGHT])
OPEN = 0.019
CLOSED = -0.0098
JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4']


def rotation_y(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]])


def rotation_z(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])


def frames(joints, grip=OPEN):
    yaw, shoulder, elbow, wrist = joints
    base = np.array([0, ROBOT_Y, BASE_HEIGHT])
    origin = base + [0.012, 0, 0.017]
    yaw_rotation = rotation_z(yaw)
    shoulder_origin = origin + [0, 0, 0.0595]
    shoulder_rotation = yaw_rotation @ rotation_y(shoulder)
    elbow_origin = shoulder_origin + shoulder_rotation @ [0.024, 0, 0.128]
    elbow_rotation = yaw_rotation @ rotation_y(shoulder + elbow)
    wrist_origin = elbow_origin + elbow_rotation @ [0.124, 0, 0]
    wrist_rotation = yaw_rotation @ rotation_y(shoulder + elbow + wrist)
    return {
        'link1': (base, np.eye(3)), 'link2': (origin, yaw_rotation),
        'link3': (shoulder_origin, shoulder_rotation),
        'link4': (elbow_origin, elbow_rotation), 'link5': (wrist_origin, wrist_rotation),
        'gripper_left_link': (wrist_origin + wrist_rotation @ [0.0817, 0.021 + grip, 0], wrist_rotation),
        'gripper_right_link': (wrist_origin + wrist_rotation @ [0.0817, -0.021 - grip, 0], wrist_rotation),
    }


def tip(joints):
    position, rotation = frames(joints)['link5']
    return position + rotation @ [GRASP_OFFSET, 0, 0]


def inverse(position, pitch=math.pi / 2, clockwise=False):
    """clockwise=True: chọn góc khớp 1 theo hướng quay kim đồng hồ (nhìn từ trên xuống), có thể < -pi."""
    position = np.asarray(position, dtype=float).copy()
    position[1] -= ROBOT_Y   # đổi từ toạ độ world sang toạ độ gắn với chân đế robot
    yaw = math.atan2(position[1], position[0] - 0.012)
    if clockwise and yaw > 0:
        yaw -= 2 * math.pi
    radial = math.hypot(position[0] - 0.012, position[1]) - GRASP_OFFSET * math.cos(pitch)
    height = position[2] - BASE_HEIGHT - 0.0765 + GRASP_OFFSET * math.sin(pitch)
    upper_length = math.hypot(0.024, 0.128)
    lower_length = 0.124
    cosine = (radial ** 2 + height ** 2 - upper_length ** 2 - lower_length ** 2) / (2 * upper_length * lower_length)
    if abs(cosine) > 1:
        raise ValueError(f'Target outside workspace: {position}')
    upper_offset = math.atan2(0.128, 0.024)
    for relative in [-math.acos(cosine), math.acos(cosine)]:
        upper_angle = math.atan2(height, radial) - math.atan2(lower_length * math.sin(relative), upper_length + lower_length * math.cos(relative))
        shoulder = upper_offset - upper_angle
        elbow = -relative - upper_offset
        wrist = pitch - shoulder - elbow
        joints = np.array([yaw, shoulder, elbow, wrist])
        if np.all(joints >= [YAW_MIN, -1.5, -1.5, -1.7]) and np.all(joints <= [math.pi, 1.5, 1.4, 1.97]):
            return joints
    raise ValueError(f'Target violates joint limits: {position}')


def overlap(first, second, margin=0.002):
    first_center, first_rotation, first_half = first
    second_center, second_rotation, second_half = second
    displacement = second_center - first_center
    if np.any(np.abs(displacement) > np.abs(first_rotation) @ first_half + np.abs(second_rotation) @ second_half + margin):
        return False
    axes = [*first_rotation.T, *second_rotation.T]
    axes += [np.cross(first_axis, second_axis) for first_axis in first_rotation.T for second_axis in second_rotation.T]
    for axis in axes:
        if np.linalg.norm(axis) < 1e-8:
            continue
        axis = axis / np.linalg.norm(axis)
        first_radius = np.sum(first_half * np.abs(first_rotation.T @ axis))
        second_radius = np.sum(second_half * np.abs(second_rotation.T @ axis))
        if abs(displacement @ axis) > first_radius + second_radius + margin:
            return False
    return True


class CollisionScene:
    def __init__(self, folder, world_path):
        self.bounds = {}
        self.gripper_bounds = {}
        robot = ET.parse(Path(folder) / 'urdf/robot.urdf').getroot()
        for link in robot.findall('link'):
            collision = link.find('collision')
            if collision is None:
                continue
            mesh = collision.find('geometry/mesh')
            if mesh is None:
                continue
            mesh_path = Path(folder) / mesh.get('filename').split('package://arm_demo/')[1]
            vertices = []
            with mesh_path.open('rb') as source:
                source.read(80)
                count = struct.unpack('<I', source.read(4))[0]
                for index in range(count):
                    record = struct.unpack('<12fH', source.read(50))
                    vertices.extend([record[3:6], record[6:9], record[9:12]])
            points = np.array(vertices) * np.array([float(value) for value in mesh.get('scale').split()])
            origin = collision.find('origin')
            if origin is not None:
                points += np.array([float(value) for value in origin.get('xyz', '0 0 0').split()])
            self.bounds[link.get('name')] = ((points.min(axis=0) + points.max(axis=0)) / 2,
                                             (points.max(axis=0) - points.min(axis=0)) / 2)
            if link.get('name').startswith('gripper_'):
                self.gripper_bounds[link.get('name')] = []
                triangles = points.reshape(-1, 3, 3)
                boundaries = [points[:, 0].min(), 0.02, 0.045, 0.05, 0.055, 0.06, 0.063, points[:, 0].max()]
                for lower, upper in zip(boundaries, boundaries[1:]):
                    selected = [points[(points[:, 0] >= lower) & (points[:, 0] <= upper)]]
                    for boundary in (lower, upper):
                        for first, second in ((0, 1), (1, 2), (2, 0)):
                            start, end = triangles[:, first], triangles[:, second]
                            difference = end - start
                            valid = np.abs(difference[:, 0]) > 1e-12
                            fraction = np.zeros(len(start))
                            fraction[valid] = (boundary - start[valid, 0]) / difference[valid, 0]
                            valid &= (fraction >= 0) & (fraction <= 1)
                            selected.append(start[valid] + fraction[valid, None] * difference[valid])
                    section = np.concatenate(selected)
                    self.gripper_bounds[link.get('name')].append(((section.min(axis=0) + section.max(axis=0)) / 2,
                                                                 (section.max(axis=0) - section.min(axis=0)) / 2))
        self.obstacles = []
        world = ET.parse(world_path).getroot().find('world')
        for model in world.findall('model'):
            if model.findtext('static') != 'true':
                continue
            for link in model.findall('link'):
                position = np.array([float(value) for value in link.findtext('pose', '0 0 0 0 0 0').split()[:3]])
                for collision in link.findall('collision'):
                    box = collision.find('geometry/box/size')
                    if box is None:
                        continue
                    size = np.array([float(value) for value in box.text.split()])
                    self.obstacles.append((model.get('name') + '/' + link.get('name'), (position, np.eye(3), size / 2)))

    def validate(self, joints, grip=OPEN, carrying=False):
        poses = frames(joints, grip)
        boxes = []
        for name, (local_center, half) in self.bounds.items():
            position, rotation = poses[name]
            for section_center, section_half in self.gripper_bounds.get(name, [(local_center, half)]):
                boxes.append((name, (position + rotation @ section_center, rotation, section_half)))
        if carrying:
            boxes.append(('carried_item', (tip(joints), poses['link5'][1], np.array([0.02, 0.021, 0.021]))))
        for name, robot_box in boxes:
            if name == 'link1':
                continue
            for obstacle_name, obstacle in self.obstacles:
                margin = -0.004 if name == 'carried_item' else 0.001 if name.startswith('gripper_') else 0.002
                if overlap(robot_box, obstacle, margin):
                    raise ValueError(f'Collision: {name} with {obstacle_name}')

    def path(self, start, goal, carrying=False, grip=None):
        if grip is None:
            grip = CLOSED if carrying else OPEN
        count = max(2, int(np.max(np.abs(goal - start)) / 0.015) + 1)
        for fraction in np.linspace(0, 1, count):
            self.validate(start + fraction * (goal - start), grip, carrying)
