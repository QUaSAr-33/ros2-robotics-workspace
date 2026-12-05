from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'autonomous_robot'

setup(
    name=package_name,
    version='1.0.0',
    package_dir={'autonomous_robot': 'src'},
    packages=[
        'autonomous_robot',
        'autonomous_robot.camera_node',
        'autonomous_robot.vision_preprocessing_node',
        'autonomous_robot.object_detection_node',
        'autonomous_robot.tracking_node',
        'autonomous_robot.semantic_mapping_node',
        'autonomous_robot.navigation_node',
        'autonomous_robot.motor_control_node',
        'autonomous_robot.active_vision_node',
        'autonomous_robot.sensor_fusion_node',
    ],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Robot Developer',
    maintainer_email='robotics@example.com',
    description='Autonomous Indoor Exploration and Mapping Robot.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'camera_node = autonomous_robot.camera_node.camera_node:main',
            'vision_preprocessing_node = autonomous_robot.vision_preprocessing_node.vision_preprocessing_node:main',
            'object_detection_node = autonomous_robot.object_detection_node.object_detection_node:main',
            'tracking_node = autonomous_robot.tracking_node.tracking_node:main',
            'semantic_mapping_node = autonomous_robot.semantic_mapping_node.semantic_mapping_node:main',
            'navigation_node = autonomous_robot.navigation_node.navigation_node:main',
            'motor_control_node = autonomous_robot.motor_control_node.motor_control_node:main',
            'active_vision_node = autonomous_robot.active_vision_node.active_vision_node:main',
            'sensor_fusion_node = autonomous_robot.sensor_fusion_node.sensor_fusion_node:main',
        ],
    },
)
