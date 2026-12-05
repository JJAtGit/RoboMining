from glob import glob
from setuptools import setup

package = "robomining_world"
setup(
    name=package,
    version="0.1.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package]),
        ("share/" + package, ["package.xml"]),
        ("share/" + package + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Procedural open-pit gold mine world generator for Gazebo (and later Isaac Sim).",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["generate_world = robomining_world.generate:main"]},
)
