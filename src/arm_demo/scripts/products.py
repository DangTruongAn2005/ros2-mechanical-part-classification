import xml.etree.ElementTree as ET
from pathlib import Path


CLASSES = ('gearsd2', 'nutbonze', 'nutsteel')
MODEL_LABELS = {'gear': 'gearsd2', 'nutcropper': 'nutbonze', 'nutsteel': 'nutsteel'}
BIN_CENTERS = ((-0.37, -0.22), (-0.19, -0.025), (0.19, -0.025))
BIN_CAPACITY = 5
END_BIN_FLOOR = 0.58
BELT_TOP = 0.695
CAMERA_X = 0.46      # vạch camera: tâm ảnh chiếu xuống mặt băng (world x)
CAMERA_GATE = 0.03  # vật kế bên cách >= 0.05 m nên cổng ±0.03 m là đủ phân biệt
GRASP_HEIGHT = 0.714
ROBOT_Y = -0.06      # toạ độ y (world) của chân đế robot; âm = lại gần băng tải (tâm băng ở y = -0.22). Bàn robot giữ nguyên ở y = 0
BIN_FLOOR_TOP = 0.715
BIN_WALL_HEIGHT = 0.015
PLACEMENT_CLEARANCE = 0.003
RETREAT_HEIGHT = 0.030
RELEASE_GRIP = -0.004
PRODUCTS = {
    'gearsd2': {'center': (20.999999, 20.991491, 10.0), 'diameter': 0.042,
                'height': 0.020, 'mass': 0.04, 'material': '0.48 0.50 0.53 1'},
    'nutbonze': {'center': (11.493641, 13.087936, 4.653149), 'diameter': 0.0238,
                 'height': 0.009, 'mass': 0.02, 'material': '0.70 0.46 0.16 1'},
    'nutsteel': {'center': (11.493641, 13.087936, 4.653149), 'diameter': 0.0238,
                 'height': 0.009, 'mass': 0.02, 'material': '0.73 0.75 0.78 1'},
}


def drop_point(label, count):
    if label not in CLASSES[1:] or not 0 <= count < BIN_CAPACITY:
        raise ValueError('Unknown class or full destination bin')
    positions = {
        'nutbonze': [(-0.155, -0.045), (-0.19, -0.045), (-0.225, -0.045), (-0.155, -0.005), (-0.19, -0.005)],
        'nutsteel': [(0.155, -0.045), (0.19, -0.045), (0.225, -0.045), (0.155, -0.005), (0.19, -0.005)],
    }
    horizontal, vertical = positions[label][count]
    height = BIN_FLOOR_TOP + GRASP_HEIGHT - BELT_TOP + PLACEMENT_CLEARANCE
    return [horizontal, vertical, height]


def product_sdf(name, label, folder):
    spec = PRODUCTS[label]
    root = ET.Element('sdf', version='1.6')
    model = ET.SubElement(root, 'model', name=name)
    ET.SubElement(model, 'static').text = 'false'
    ET.SubElement(model, 'allow_auto_disable').text = 'false'
    ET.SubElement(model, 'pose').text = '0 0 0 0 0 0'
    link = ET.SubElement(model, 'link', name='product')
    inertial = ET.SubElement(link, 'inertial')
    ET.SubElement(inertial, 'mass').text = str(spec['mass'])
    inertia = ET.SubElement(inertial, 'inertia')
    radius = spec['diameter'] / 2
    radial_inertia = spec['mass'] * (3 * radius ** 2 + spec['height'] ** 2) / 12
    axial_inertia = spec['mass'] * radius ** 2 / 2
    for key, value in {'ixx': radial_inertia, 'iyy': radial_inertia, 'izz': axial_inertia,
                       'ixy': 0, 'ixz': 0, 'iyz': 0}.items():
        ET.SubElement(inertia, key).text = str(value)
    visual = ET.SubElement(link, 'visual', name='cad_visual')
    ET.SubElement(visual, 'pose').text = ' '.join(str(-value * 0.001) for value in spec['center']) + ' 0 0 0'
    mesh = ET.SubElement(ET.SubElement(visual, 'geometry'), 'mesh')
    ET.SubElement(mesh, 'uri').text = (Path(folder) / 'meshes/products' / (label + '.STL')).as_uri()
    ET.SubElement(mesh, 'scale').text = '0.001 0.001 0.001'
    material = ET.SubElement(visual, 'material')
    ET.SubElement(material, 'ambient').text = spec['material']
    ET.SubElement(material, 'diffuse').text = spec['material']
    ET.SubElement(material, 'specular').text = '0.35 0.35 0.35 1'
    collision = ET.SubElement(link, 'collision', name='outer_grasp_proxy')
    cylinder = ET.SubElement(ET.SubElement(collision, 'geometry'), 'cylinder')
    ET.SubElement(cylinder, 'radius').text = str(radius)
    ET.SubElement(cylinder, 'length').text = str(spec['height'])
    surface = ET.SubElement(collision, 'surface')
    friction = ET.SubElement(ET.SubElement(surface, 'friction'), 'ode')
    ET.SubElement(friction, 'mu').text = '1.0'
    ET.SubElement(friction, 'mu2').text = '1.0'
    return ET.tostring(root, encoding='unicode')


def add_bins(world):
    for label, (horizontal, vertical) in zip(CLASSES, BIN_CENTERS):
        model = ET.SubElement(world, 'model', name='bin_' + label)
        ET.SubElement(model, 'static').text = 'true'
        floor = END_BIN_FLOOR if label == 'gearsd2' else BIN_FLOOR_TOP
        wall_height = 0.07 if label == 'gearsd2' else BIN_WALL_HEIGHT
        support_height = floor - 0.02
        wall_center = floor + wall_height / 2
        boxes = [('floor', (horizontal, vertical, floor - 0.01), (0.20 if label == 'gearsd2' else 0.13, 0.13, 0.02)),
                 ('support', (horizontal, vertical, support_height / 2), (0.025, 0.025, support_height))]
        for direction in [-1, 1]:
            half_width = 0.097 if label == 'gearsd2' else 0.062
            boxes += [(f'wall_x_{direction}', (horizontal + direction * half_width, vertical, wall_center), (0.006, 0.13, wall_height)),
                      (f'wall_y_{direction}', (horizontal, vertical + direction * 0.062, wall_center), (half_width * 2 + 0.006, 0.006, wall_height))]
        for name, position, dimensions in boxes:
            link = ET.SubElement(model, 'link', name=name)
            ET.SubElement(link, 'pose').text = ' '.join(map(str, position)) + ' 0 0 0'
            for kind in ['collision', 'visual']:
                element = ET.SubElement(link, kind, name=name + '_' + kind)
                box = ET.SubElement(ET.SubElement(element, 'geometry'), 'box')
                ET.SubElement(box, 'size').text = ' '.join(map(str, dimensions))
                if kind == 'visual':
                    material = ET.SubElement(element, 'material')
                    ET.SubElement(material, 'ambient').text = '0.35 0.40 0.44 1'
                    ET.SubElement(material, 'diffuse').text = '0.35 0.40 0.44 1'
