from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'visual_tracking_turret'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='admirer',
    maintainer_email='admirer@todo.todo',
    description='Visual target tracking and 2-axis pan-tilt stepper turret control via Arduino serial',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'camera = visual_tracking_turret.camera_node:main',
            'detect = visual_tracking_turret.hand_detection_node:main',
            'x_control = visual_tracking_turret.x_stepper_node:main',
            'y_control = visual_tracking_turret.y_stepper_node:main',
            'arduino = visual_tracking_turret.arduino_node:main',

        ],
    },
)
