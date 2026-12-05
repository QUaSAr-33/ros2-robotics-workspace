from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'adaptive_system'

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
            'sensor=adaptive_system.sensor_node:main',
            'controller=adaptive_system.controller_node:main',
            'filter=adaptive_system.filter_node:main',
        ],
    },
)
