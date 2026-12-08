from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'visual_object_tracker'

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
            'camera_node = visual_object_tracker.camera_node:main',
            'preprocess_node = visual_object_tracker.preprocess_node:main',
            'feature_detection_node = visual_object_tracker.feature_detection_node:main',
            'tracking_node = visual_object_tracker.tracking_node:main',
            'visualization_node = visual_object_tracker.visualization_node:main',
        ],
    },
)
