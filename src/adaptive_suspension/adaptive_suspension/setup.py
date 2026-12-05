from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'adaptive_suspension'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@example.com',
    description='Adaptive Suspension System with Computer Vision and PID Control',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'camera_node = adaptive_suspension.camera_node:main',
            'road_profile_node = adaptive_suspension.road_profile_node:main',
            'vehicle_speed_node = adaptive_suspension.vehicle_speed_node:main',
            'predetection_node = adaptive_suspension.predetection_node:main',
            'pid_controller_node = adaptive_suspension.pid_controller_node:main',
            'serial_output_node = adaptive_suspension.serial_output_node:main',
            'visualization_node = adaptive_suspension.visualization_node:main',
        ],
    },
)
