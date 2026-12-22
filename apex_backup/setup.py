from setuptools import find_packages, setup

package_name = 'apex_backup'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/apex_tt02_measured_v1.json']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='fayrouz',
    maintainer_email='fayrouz@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'follow_gap_node = apex_backup.follow_gap_node:main'
        ],
    },
)
