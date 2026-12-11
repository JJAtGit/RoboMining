from setuptools import setup

package = "unitree_locomotion"
setup(
    name=package,
    version="0.1.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package]),
        ("share/" + package, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Model-based walking for the Unitree Go2, A2 and G1.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["walker = unitree_locomotion.walker_node:main"]},
)
