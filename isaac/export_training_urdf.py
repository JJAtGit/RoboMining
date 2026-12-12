"""Export the Gazebo robot models as plain URDFs for Isaac Lab training.

Expands each <robot>.urdf.xacro (so the G1 keeps its flat soles), drops the Gazebo and
ros2_control tags, and rewrites package:// mesh URIs to absolute paths. Run with ROS 2
sourced (needs xacro and the built description packages):

    python3 isaac/export_training_urdf.py            # -> isaac/assets/<robot>/<robot>.urdf
"""
import os
import re
import sys
import xml.etree.ElementTree as ET

import xacro
from ament_index_python.packages import get_package_share_directory

ROBOTS = ("go2", "a2", "g1")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def export(robot: str) -> str:
    share = get_package_share_directory(f"{robot}_description")
    doc = xacro.process_file(os.path.join(share, "urdf", f"{robot}.urdf.xacro"),
                             mappings={"fixed": "false"})
    root = ET.fromstring(doc.toxml())
    for tag in ("gazebo", "ros2_control"):
        for el in root.findall(tag):
            root.remove(el)
    for mesh in root.iter("mesh"):
        uri = mesh.get("filename")
        m = re.match(r"package://([^/]+)/(.*)", uri)
        if m:
            path = os.path.realpath(os.path.join(get_package_share_directory(m.group(1)), m.group(2)))
            mesh.set("filename", path)
    os.makedirs(os.path.join(OUT, robot), exist_ok=True)
    out = os.path.join(OUT, robot, f"{robot}.urdf")
    ET.ElementTree(root).write(out, encoding="unicode", xml_declaration=True)
    return out


if __name__ == "__main__":
    for r in sys.argv[1:] or ROBOTS:
        print(export(r))
