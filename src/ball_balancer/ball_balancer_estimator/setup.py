from setuptools import find_packages, setup

package_name = 'ball_balancer_estimator'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='admirer',
    maintainer_email='axlan.shah33@gmail.com',
    description='Ball position and velocity estimator for ball-and-plate control.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'estimator = ball_balancer_estimator.estimator_node:main',
        ],
    },
)
