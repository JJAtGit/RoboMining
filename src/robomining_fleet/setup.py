from glob import glob
from setuptools import setup

package = "robomining_fleet"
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
    description="Multi-robot task allocation and robot agents for RoboMining.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["robot_agent = robomining_fleet.robot_agent_node:main", "task_allocator = robomining_fleet.task_allocator_node:main",
                                      "llm_commander = robomining_fleet.llm_commander_node:main",
                                      "clock_throttle = robomining_fleet.clock_throttle_node:main"]},
)
