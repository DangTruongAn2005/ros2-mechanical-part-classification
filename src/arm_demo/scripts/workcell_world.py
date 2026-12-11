import os
import xml.etree.ElementTree as ET
from products import add_bins


def prepare_world(source, destination):
    tree = ET.parse(source)
    world = tree.getroot().find('world')
    scene = ET.SubElement(world, 'scene')
    ET.SubElement(scene, 'ambient').text = '0.8 0.8 0.8 1'
    world.find("light[@name='sun']/diffuse").text = '0.4 0.4 0.4 1'
    if os.environ.get('ARM_SHADOWS', '1') == '0':   # thử nghiệm: tắt bóng đổ
        world.find("light[@name='sun']/cast_shadows").text = 'false'
    table = world.find("model[@name='robot_table']")
    for link in table.findall('link'):
        pose = [float(value) for value in link.findtext('pose').split()]
        pose[2] += 0.15 if link.get('name') == 'top' else 0.075
        link.find('pose').text = ' '.join(map(str, pose))
        if link.get('name') != 'top':
            for size in link.findall('.//box/size'):
                dimensions = [float(value) for value in size.text.split()]
                dimensions[2] += 0.15
                size.text = ' '.join(map(str, dimensions))
    conveyor = world.find("model[@name='conveyor_belt']")
    for material in conveyor.findall("link[@name='belt']/visual/material"):
        material.find('ambient').text = '0.92 0.87 0.79 1'
        material.find('diffuse').text = '0.92 0.87 0.79 1'
    for link in conveyor.findall('link'):
        pose = [float(value) for value in link.findtext('pose').split()]
        pose[1] += 0.035
        if link.get('name') == 'belt' or link.get('name').startswith('rail'):
            pose[0] += 0.2
            for size in link.findall('.//box/size'):
                dimensions = [float(value) for value in size.text.split()]
                dimensions[0] += 0.4
                size.text = ' '.join(map(str, dimensions))
        if link.get('name').startswith('leg_0.68'):
            pose[0] += 0.4
        link.find('pose').text = ' '.join(map(str, pose))
        if link.get('name').startswith('belt_mark'):
            conveyor.remove(link)
    world.remove(world.find("model[@name='sorting_tray']"))
    add_bins(world)
    parts = world.find("model[@name='parts_on_belt']")
    world.remove(parts)
    plugin = ET.SubElement(world, 'plugin', name='entity_state', filename='libgazebo_ros_state.so')
    ET.SubElement(ET.SubElement(plugin, 'ros'), 'namespace').text = '/gazebo'
    ET.SubElement(plugin, 'update_rate').text = '30'
    plugin = ET.SubElement(world, 'plugin', name='workcell_physics', filename='libarm_workcell.so')
    ET.SubElement(ET.SubElement(plugin, 'ros'), 'namespace').text = '/workcell'
    chamber = ET.SubElement(world, 'model', name='inspection_chamber')
    ET.SubElement(chamber, 'static').text = 'true'
    for name, pose, size in [
        ('roof', '0.46 -0.255 0.99 0 0 0', '0.28 0.27 0.02'),
        ('back', '0.46 -0.39 0.84 0 0 0', '0.28 0.015 0.28'),
        ('front', '0.46 -0.12 0.84 0 0 0', '0.28 0.015 0.28'),
        ('camera', '0.46 -0.255 0.955 0 0 0', '0.04 0.04 0.035'),
        ('lamp', '0.46 -0.32 0.96 0 0 0', '0.18 0.025 0.012'),
    ]:
        link = ET.SubElement(chamber, 'link', name=name)
        values = [float(value) for value in pose.split()]
        values[1] += 0.035
        ET.SubElement(link, 'pose').text = ' '.join(map(str, values))
        for kind in ('collision', 'visual'):
            node = ET.SubElement(link, kind, name=name + '_' + kind)
            ET.SubElement(ET.SubElement(ET.SubElement(node, 'geometry'), 'box'), 'size').text = size
            if kind == 'visual':
                material = ET.SubElement(node, 'material')
                color = '1 1 1 1' if name == 'lamp' else '0.3 0.4 0.5 0.35' if name == 'front' else '0.25 0.3 0.35 1'
                ET.SubElement(material, 'ambient').text = color
                ET.SubElement(material, 'diffuse').text = color
        if name == 'camera':
            sensor = ET.SubElement(link, 'sensor', name='inspection_camera', type='camera')
            ET.SubElement(sensor, 'pose').text = '0 0 -0.023 0 1.57079632679 0'
            ET.SubElement(sensor, 'always_on').text = 'true'
            ET.SubElement(sensor, 'update_rate').text = '30'   # trước đây 15 Hz = trần 15 FPS
            camera = ET.SubElement(sensor, 'camera')
            ET.SubElement(camera, 'horizontal_fov').text = '1.2'
            image = ET.SubElement(camera, 'image')
            ET.SubElement(image, 'width').text = os.environ.get('ARM_CAM_W', '640')
            ET.SubElement(image, 'height').text = os.environ.get('ARM_CAM_H', '480')
            ET.SubElement(image, 'format').text = 'R8G8B8'
            clip = ET.SubElement(camera, 'clip')
            ET.SubElement(clip, 'near').text = '0.01'
            ET.SubElement(clip, 'far').text = '5'
            plugin = ET.SubElement(sensor, 'plugin', name='camera_ros', filename='libgazebo_ros_camera.so')
            ET.SubElement(ET.SubElement(plugin, 'ros'), 'namespace').text = '/inspection'
            ET.SubElement(plugin, 'camera_name').text = 'camera'
            ET.SubElement(plugin, 'frame_name').text = 'inspection_camera_optical'
    light = ET.SubElement(world, 'light', name='inspection_light', type='point')
    ET.SubElement(light, 'pose').text = '0.46 -0.265 0.935 0 0 0'
    ET.SubElement(light, 'diffuse').text = '0.2 0.2 0.2 1'
    ET.SubElement(light, 'specular').text = '0 0 0 1'
    attenuation = ET.SubElement(light, 'attenuation')
    ET.SubElement(attenuation, 'range').text = '1'
    ET.SubElement(attenuation, 'constant').text = '1.0'
    ET.SubElement(attenuation, 'linear').text = '0.1'
    ET.SubElement(attenuation, 'quadratic').text = '0.1'
    tree.write(destination, encoding='unicode', xml_declaration=True)
