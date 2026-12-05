from setuptools import find_packages, setup
import os
import sys
from glob import glob
package_name = 'autonomous_indoor_exploration_and_mapping_robot'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share',package_name,'launch'),glob('launch/*.py'))
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='admirer',
    maintainer_email='admirer@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'camera = autonomous_indoor_exploration_and_mapping_robot.camera_node:main',
            'process = autonomous_indoor_exploration_and_mapping_robot.vision_preprocessing_node:main',
            'detect = autonomous_indoor_exploration_and_mapping_robot.object_detection_node:main',
            'track = autonomous_indoor_exploration_and_mapping_robot.tracking_node:main',
            'map = autonomous_indoor_exploration_and_mapping_robot.semantic_mapping_node:main',
            'navigate = autonomous_indoor_exploration_and_mapping_robot.navigation_node:main',
            'control = autonomous_indoor_exploration_and_mapping_robot.motor_control_node:main',
        ],
    },
)
