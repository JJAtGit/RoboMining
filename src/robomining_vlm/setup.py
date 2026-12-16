from setuptools import setup

package = "robomining_vlm"
setup(
    name=package,
    version="0.1.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package]),
        ("share/" + package, ["package.xml"]),
    ],
    install_requires=["setuptools"],   # plus google-genai, installed with pip (see package.xml)
    zip_safe=True,
    description="Gemini vision-language node for RoboMining.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["vlm = robomining_vlm.vlm_node:main"]},
)
