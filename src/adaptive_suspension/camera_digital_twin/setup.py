from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'camera_digital_twin'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='admirer',
    maintainer_email='admirer@todo.todo',
    description='Full-frame camera-feed 3D digital twin with predictive suspension outputs.',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'camera_node = camera_digital_twin.sensor_layer.camera_node:main',
            'preprocessing_node = camera_digital_twin.sensor_layer.preprocessing_node:main',
            'stabilization_node = camera_digital_twin.motion_layer.stabilization_node:main',
            'optical_flow = camera_digital_twin.motion_layer.sparse_optical_flow_node:main',
            'dense_digital_twin_node = camera_digital_twin.perception_layer.dense_digital_twin_node:main',
            'gazebo_twin_bridge_node = camera_digital_twin.simulation_layer.gazebo_twin_bridge_node:main',
            'ground_model = camera_digital_twin.geometry_layer.ground_flow_modeling_node:main',
            'analysis = camera_digital_twin.geometry_layer.residual_analysis_node:main',
            'clustering_node = camera_digital_twin.temporal_reasoning.clustering_and_region_formation_node:main',
            'temporal_tracker_node = camera_digital_twin.temporal_reasoning.temporal_tracker_node:main',
            'surface_estimation_node = camera_digital_twin.surface_understanding.surface_estimation_node:main',
            'decision_node = camera_digital_twin.surface_understanding.decision_node:main',
            'visualization_node = camera_digital_twin.visualization_layer.visualization_node:main',
        ],
    },
)
