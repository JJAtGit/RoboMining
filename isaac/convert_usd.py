"""Convert isaac/assets/<robot>/<robot>.urdf to USD with Isaac Sim's URDF importer.

Run with Isaac Sim's Python (the Isaac Lab venv has no importer):

    ~/isaacsim/python.sh isaac/convert_usd.py [go2 a2 g1]
"""
import os
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("isaacsim.asset.importer.urdf")
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
for robot in sys.argv[1:] or ("go2", "a2", "g1"):
    cfg = URDFImporterConfig(
        urdf_path=os.path.join(HERE, "assets", robot, f"{robot}.urdf"),
        usd_path=os.path.join(HERE, "assets", robot, "usd"),
        merge_fixed_joints=True,
        fix_base=False,
        joint_drive_type="force",
        joint_target_type="position",
        override_joint_stiffness=0.0,  # gains come from the Isaac Lab actuator config
        override_joint_damping=0.0,
    )
    out = URDFImporter().import_urdf(cfg)
    # physics lives behind a "Physics" variant set; select the backend-neutral one
    # (what Isaac Lab's own UrdfConverter does)
    from pxr import Usd  # noqa: E402

    stage = Usd.Stage.Open(out)
    stage.GetDefaultPrim().GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physics")
    stage.GetRootLayer().Save()
    print("USD:", out, flush=True)
app.close()
