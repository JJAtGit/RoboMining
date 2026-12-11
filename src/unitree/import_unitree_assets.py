#!/usr/bin/env python3
"""Import the official Unitree G1, A2 and Go2 models into the ROS 2 description packages.

Source: https://github.com/unitreerobotics/unitree_ros (robots/<name>_description),
BSD-3-Clause, pinned to UPSTREAM_COMMIT so every checkout builds the same robots.

For each robot this copies the upstream URDF to ``<pkg>/urdf/<robot>_upstream.urdf`` and
only the meshes it references to ``<pkg>/meshes/``. It then rewrites every mesh path to
``package://<pkg>/meshes/...``: upstream uses ROS 1 or relative paths (G1 ``meshes/x``,
A2 ``../meshes/x``) that do not resolve once installed. It also drops any Gazebo Classic
``<gazebo>`` / ``<transmission>`` elements, because ros2_control and gz_ros2_control are
added by the hand-written ``<robot>.urdf.xacro`` wrapper in each package instead.

The imported files are generated, so they are gitignored. Run once after cloning:

    python3 src/unitree/import_unitree_assets.py            # fetch from GitHub
    python3 src/unitree/import_unitree_assets.py --src DIR  # use an existing checkout
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

UPSTREAM_REPO = "https://github.com/unitreerobotics/unitree_ros"
UPSTREAM_COMMIT = "9f64f72886f224f1b9fb040aac9fa80c68864c99"
HERE = os.path.dirname(os.path.abspath(__file__))

# package -> (upstream directory, upstream URDF inside it, output stem)
ROBOTS = {
    "go2_description": ("robots/go2_description", "urdf/go2_description.urdf", "go2"),
    "g1_description": ("robots/g1_description", "g1_29dof_rev_1_0.urdf", "g1_29dof"),
    "a2_description": ("robots/a2_description", "urdf/a2.urdf", "a2"),
}


def fetch(dest: str) -> str:
    """Sparse, shallow checkout of just the three robot directories at the pinned commit."""
    run = lambda *a: subprocess.run(a, cwd=dest, check=True, capture_output=True, text=True)
    run("git", "init", "-q")
    run("git", "remote", "add", "origin", UPSTREAM_REPO)
    run("git", "config", "core.sparseCheckout", "true")
    with open(os.path.join(dest, ".git", "info", "sparse-checkout"), "w") as f:
        f.write("".join(f"/{d}/\n" for d, _, _ in ROBOTS.values()) + "/LICENSE\n")
    run("git", "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", UPSTREAM_COMMIT)
    run("git", "checkout", "-q", "FETCH_HEAD")
    return dest


def import_robot(src_root: str, pkg: str) -> dict:
    updir, urdf_rel, stem = ROBOTS[pkg]
    urdf_src = os.path.join(src_root, updir, urdf_rel)
    tree = ET.parse(urdf_src)
    root = tree.getroot()
    for tag in ("gazebo", "transmission"):
        for el in root.findall(tag):
            root.remove(el)

    out_dir = os.path.join(HERE, pkg)
    mesh_out = os.path.join(out_dir, "meshes")
    shutil.rmtree(mesh_out, ignore_errors=True)
    os.makedirs(mesh_out)
    copied = set()
    for mesh in root.iter("mesh"):
        ref = mesh.get("filename")
        if ref.startswith("package://"):
            # package://<pkg>/<subdir>/<file> -> <updir>/<subdir>/<file>
            path = os.path.join(src_root, updir, ref.split("/", 3)[3])
        else:  # relative to the URDF file
            path = os.path.normpath(os.path.join(os.path.dirname(urdf_src), ref))
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{pkg}: mesh {ref} not found at {path}")
        name = os.path.basename(path)
        if name not in copied:
            shutil.copy2(path, os.path.join(mesh_out, name))
            copied.add(name)
        mesh.set("filename", f"package://{pkg}/meshes/{name}")

    os.makedirs(os.path.join(out_dir, "urdf"), exist_ok=True)
    out = os.path.join(out_dir, "urdf", f"{stem}_upstream.urdf")
    ET.indent(tree)
    tree.write(out, encoding="unicode", xml_declaration=True)
    shutil.copy2(os.path.join(src_root, "LICENSE"), os.path.join(out_dir, "LICENSE.unitree"))
    joints = [j.get("name") for j in root.findall("joint") if j.get("type") in ("revolute", "continuous")]
    return {"urdf": out, "meshes": len(copied), "joints": len(joints)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", help="existing unitree_ros checkout (default: fetch from GitHub)")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="unitree_ros_") as tmp:
        src = args.src or fetch(tmp)
        for pkg in ROBOTS:
            r = import_robot(src, pkg)
            print(f"{pkg}: {r['joints']} joints, {r['meshes']} meshes -> {os.path.relpath(r['urdf'])}")
    print(f"imported unitree_ros@{UPSTREAM_COMMIT[:7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
