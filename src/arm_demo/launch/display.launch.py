from pathlib import Path
import runpy
import tempfile
import os
import sys
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory, get_package_prefix


def generate_launch_description():
    folder = Path(get_package_share_directory('arm_demo'))
    description = (folder / 'urdf/robot.urdf').read_text()
    world_file = tempfile.NamedTemporaryFile(prefix='arm_workcell_', suffix='.world', delete=False)
    world_file.close()
    sys.path.insert(0, str(folder / 'scripts'))
    from products import ROBOT_Y
    runpy.run_path(str(folder / 'scripts/workcell_world.py'))['prepare_world'](
        folder / 'worlds/environment.world', world_file.name)
    # Resolve package URIs from this machine's installed share directory.
    description = description.replace('package://arm_demo/', folder.as_uri() + '/')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('automatic', default_value='true'),
        DeclareLaunchArgument('control_panel', default_value='false'),
        DeclareLaunchArgument('software_rendering', default_value='true'),
        DeclareLaunchArgument('camera_view', default_value='true'),
        DeclareLaunchArgument('ai_python', default_value=str(Path(get_package_prefix('arm_demo')).parent.parent / '.venv-ai/bin/python')),
        DeclareLaunchArgument('ai_model', default_value=str(folder / 'models/best.onnx') if (folder / 'models/best.onnx').exists()
                              else str(folder / 'models/best.pt')),
        DeclareLaunchArgument('ai_threads', default_value='3'),
        DeclareLaunchArgument('ai_workers', default_value='2'),
        DeclareLaunchArgument('ai_confidence', default_value='0.45'),
        DeclareLaunchArgument('spawn_seed', default_value='-1'),
        SetEnvironmentVariable('GAZEBO_PLUGIN_PATH',
                               str(Path(get_package_prefix('arm_demo')) / 'lib') + ':' + os.environ.get('GAZEBO_PLUGIN_PATH', '')),
        SetEnvironmentVariable('LIBGL_ALWAYS_SOFTWARE', '1',
                               condition=IfCondition(LaunchConfiguration('software_rendering'))),
        SetEnvironmentVariable('QT_X11_NO_MITSHM', '1'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                str(Path(get_package_share_directory('gazebo_ros')) / 'launch/gazebo.launch.py')),
            launch_arguments={'world': world_file.name,
                              'gui': LaunchConfiguration('gui'),
                              'server_required': 'true',
                              'extra_gazebo_args': '--ros-args --log-level warn --'}.items()),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': description, 'use_sim_time': True}], output='screen'),
        Node(package='arm_demo', executable='control_panel.py',
             condition=IfCondition(PythonExpression([
                 "'", LaunchConfiguration('control_panel'), "' == 'true' and '",
                 LaunchConfiguration('automatic'), "' == 'false'"])), output='screen'),
        Node(package='arm_demo', executable='auto_sort.py',
             parameters=[{'use_sim_time': True, 'world_path': world_file.name}],
             condition=IfCondition(LaunchConfiguration('automatic')), output='screen'),
        Node(package='arm_demo', executable='camera_inspection.py',
             prefix=[LaunchConfiguration('ai_python')],
             additional_env={'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1'},
             parameters=[{'use_sim_time': True, 'model_path': LaunchConfiguration('ai_model'),
                          'confidence': LaunchConfiguration('ai_confidence'),
                          'threads': ParameterValue(LaunchConfiguration('ai_threads'), value_type=int),
                          'workers': ParameterValue(LaunchConfiguration('ai_workers'), value_type=int)}], output='screen'),
        Node(package='arm_demo', executable='product_spawner.py',
             parameters=[{'use_sim_time': True, 'seed': LaunchConfiguration('spawn_seed')}],
             condition=IfCondition(LaunchConfiguration('automatic')), output='screen'),
        Node(package='arm_demo', executable='camera_view.py',
             condition=IfCondition(PythonExpression([
                 "'", LaunchConfiguration('gui'), "' == 'true' and '",
                 LaunchConfiguration('camera_view'), "' == 'true'"])), output='screen'),
        Node(package='gazebo_ros', executable='spawn_entity.py',
             arguments=['-entity', 'open_manipulator_x', '-topic', 'robot_description',
                        '-y', str(ROBOT_Y), '-z', '0.75'], output='screen'),
    ])
