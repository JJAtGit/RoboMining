from setuptools import setup

package = "mining_machines"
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
    description="Drivers for the mining excavator and articulated hauler: cmd_vel to tracks / "
                "articulated steering, dig and load cycles, dump bed.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["excavator = mining_machines.excavator_node:main",
                                    "hauler = mining_machines.hauler_node:main"]},
)
