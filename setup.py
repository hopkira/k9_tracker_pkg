from setuptools import find_packages, setup
setup(name='k9_tracker_pkg', version='0.1.0', packages=find_packages(exclude=['test']),
      data_files=[('share/ament_index/resource_index/packages', ['resource/k9_tracker_pkg']),
                  ('share/k9_tracker_pkg', ['package.xml'])],
      install_requires=['setuptools', 'numpy', 'scipy', 'pyserial'], zip_safe=True,
      maintainer='hopkira', maintainer_email='hopkira@googlemail.com',
      description='Five-responder fixed-height UWB tracker', license='Apache-2.0',
      entry_points={'console_scripts': [
          'uwb_tracker = k9_tracker_pkg.uwb_tracker:main',
          'uwb_position_node = k9_tracker_pkg.uwb_position_node:main']})
