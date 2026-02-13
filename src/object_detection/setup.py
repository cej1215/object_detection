from setuptools import find_packages, setup

package_name = 'object_detection'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],  # ultralytics를 여기 넣을지 여부는 아래 참고
    zip_safe=True,
    maintainer='cyj',
    maintainer_email='chldudwl1215@gmail.com',
    description='YOLO + Depth 기반 탐지/정렬 노드',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # 실행 파일 이름 = object_detection.odom_test의 main() 실행
            'arucotag = object_detection.arucotag:main',
            'object = object_detection.object:main'
        ],
    },
)

