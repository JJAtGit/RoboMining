from glob import glob
from setuptools import setup

package = "robomining_bringup"
setup(
    name=package,
    version="0.1.0",
    packages=[],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package]),
        ("share/" + package, ["package.xml"]),
        ("share/" + package + "/config", glob("config/*.yaml")),
        ("share/" + package + "/launch", glob("launch/*.py")),
        ("share/" + package + "/worlds", glob("worlds/*.sdf")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Launch files and configuration for the RoboMining simulation.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={"console_scripts": []},
)
