"""CLI: generate the open-pit mine world and its companion files.

Outputs (in ``--out-dir``):
  open_pit_mine.sdf          Gazebo world (terrain, plant, ore samples, fleet)
  meshes/open_pit_terrain.obj
  site_map.yaml              named waypoints + route graph (consumed by robomining_fleet)
  fleet_resolved.yaml        robots with spawn poses, capabilities, speed limits
  bridge.yaml                ros_gz_bridge config for every robot topic + /clock
  legged_sensors.yaml        (legged mode) sensor blocks to add to each walking robot's URDF
"""
from __future__ import annotations

import argparse
import os
import sys

import yaml

from .geometry import PitParams
from .site import SiteLayout, SiteParams
from .world_builder import build_world, resolve_fleet


def generate(mine_params: str, fleet: str, out_dir: str, world_name: str = "open_pit_mine",
             legged: bool = False, step: float | None = None, payload: str = "light") -> dict:
    with open(mine_params) as f:
        cfg = yaml.safe_load(f)
    with open(fleet) as f:
        fleet_cfg = yaml.safe_load(f)
    pit = PitParams.from_dict(cfg.get("pit", {}))
    pit.validate()
    layout = SiteLayout(pit, SiteParams.from_dict(cfg.get("site", {}))).build()
    robots = resolve_fleet(fleet_cfg, layout, legged)
    res = build_world(pit, layout, robots, out_dir, world_name, step, payload)

    site_map = layout.to_site_map()
    site_map["world_name"] = world_name
    paths = {
        "site_map": os.path.join(out_dir, "site_map.yaml"),
        "fleet": os.path.join(out_dir, "fleet_resolved.yaml"),
        "bridge": os.path.join(out_dir, "bridge.yaml"),
        "legged_sensors": os.path.join(out_dir, "legged_sensors.yaml"),
    }
    with open(paths["site_map"], "w") as f:
        yaml.safe_dump(site_map, f, sort_keys=False)
    with open(paths["fleet"], "w") as f:
        yaml.safe_dump({"robots": robots}, f, sort_keys=False)
    with open(paths["bridge"], "w") as f:
        yaml.safe_dump(res["bridges"], f, sort_keys=False)
    with open(paths["legged_sensors"], "w") as f:
        yaml.safe_dump(res["legged_sensors"], f, sort_keys=False)
    res = {k: v for k, v in res.items() if k != "legged_sensors"}
    return {**res, **paths, "pit": pit, "layout": layout}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mine-params", required=True, help="mine_params.yaml")
    ap.add_argument("--fleet", required=True, help="fleet.yaml")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/.cache/robomining/open_pit"))
    ap.add_argument("--world-name", default="open_pit_mine")
    ap.add_argument("--legged", action="store_true", help="leave the Go2/A2/G1 out for walking models")
    ap.add_argument("--payload", default="light", choices=["light", "full"],
                    help="M350 gimbal sensors: light render budget or the full 1080p / 250 m spec")
    a = ap.parse_args(argv)
    r = generate(a.mine_params, a.fleet, a.out_dir, a.world_name, a.legged, payload=a.payload)
    p = r["pit"]
    print(f"world      : {r['world']}")
    print(f"terrain    : {r['mesh']} ({r['triangles']} triangles)")
    print(f"pit        : depth {p.depth:.0f} m, rim radius {p.rim_radius:.1f} m, "
          f"berm {p.berm_width:.2f} m, overall slope {p.overall_slope:.0f} deg")
    print(f"site map   : {r['site_map']} ({len(r['layout'].nodes)} nodes, {len(r['layout'].edges)} edges)")
    print(f"fleet      : {r['fleet']}")
    print(f"bridge     : {r['bridge']} ({len(r['bridges'])} topics)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
