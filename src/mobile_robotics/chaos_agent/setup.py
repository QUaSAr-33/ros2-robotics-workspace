from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'chaos_agent'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob(os.path.join('launch', '*launch.[pxy][yma]*'))),
        (os.path.join('share', package_name, 'config'), glob(os.path.join('config', '*.yaml'))),
        (os.path.join('share', package_name, 'urdf'), glob(os.path.join('urdf', '*'))),
        (os.path.join('share', package_name, 'worlds'), glob(os.path.join('worlds', '*'))),
        (os.path.join('share', package_name, 'rviz'), glob(os.path.join('rviz', '*.rviz'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='admirer',
    maintainer_email='admirer@todo.todo',
    description='Reactive 2-axis pan-tilt servo turret with flywheel projectile shooter (hardware ESP32/Arduino and Gazebo/RViz2 simulation).',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'camera_node = chaos_agent.camera_node:main',
            'perception_node = chaos_agent.perception_node:main',
            'tracking_node = chaos_agent.tracking_node:main',
            'brain_node = chaos_agent.brain_node:main',
            'control_node = chaos_agent.control_node:main',
            'action_node = chaos_agent.action_node:main',
        ],
    },
)
