from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'vision_turret'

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
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'camera = vision_turret.camera_node:main',
            'detect = vision_turret.hand_detection_node:main',
            'x_control = vision_turret.x_stepper_node:main',
            'y_control = vision_turret.y_stepper_node:main',
            'arduino = vision_turret.arduino_node:main',

        ],
    },
)
