import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'visual_trajectory_predictor'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='admirer',
    maintainer_email='admirer@todo.todo',
    description='Visual motion tracking, state estimation, and trajectory prediction.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'camera = visual_trajectory_predictor.camera_node:main',
            'detection = visual_trajectory_predictor.detection_node:main',
            'tracking = visual_trajectory_predictor.tracking_node:main',
            'state_estimation = visual_trajectory_predictor.state_estimation_node:main',
            'prediction = visual_trajectory_predictor.prediction_node:main',
            'visualization = visual_trajectory_predictor.visualization_node:main',
        ],
    },
)
