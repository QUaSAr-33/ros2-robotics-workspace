from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'a_s_system'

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
            'camera_node = a_s_system.sensor_layer.camera_node:main',
            'preprocessing_node = a_s_system.sensor_layer.preprocessing_node:main',
            'stabilization_node = a_s_system.motion_layer.stabilization_node:main',
            'optical_flow = a_s_system.motion_layer.sparse_optical_flow_node:main',
            'ground_model = a_s_system.geometry_layer.ground_flow_modeling_node:main',
            'analysis = a_s_system.geometry_layer.residual_analysis_node:main',
        ],
    },
)
