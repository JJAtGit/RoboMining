"""Environment for launching Gazebo Harmonic from ROS 2 Jazzy, shared by the launch files."""
import os

# Variables that snap-packaged apps (e.g. the VS Code snap's integrated terminal)
# export and that make GUI programs load snap's libraries, crashing gz sim with
# "symbol lookup error: /snap/core20/.../libpthread.so.0".
SNAP_LEAK_VARS = {
    "GTK_PATH", "GTK_EXE_PREFIX", "GTK_IM_MODULE_FILE", "GIO_MODULE_DIR", "GDK_PIXBUF_MODULE_FILE",
    "GDK_PIXBUF_MODULEDIR", "GSETTINGS_SCHEMA_DIR", "LOCPATH", "GTK_DATA_PREFIX",
}
PATH_LISTS = {"LD_LIBRARY_PATH", "LD_PRELOAD", "QT_PLUGIN_PATH"}


def clean_gz_env() -> dict:
    """The current environment minus snap leaks, with ROS Jazzy's vendored `gz`
    pointed at the system Gazebo Harmonic install."""
    env = {}
    for k, v in os.environ.items():
        if k in SNAP_LEAK_VARS and "/snap/" in v:
            continue
        if k in PATH_LISTS:
            v = os.pathsep.join(p for p in v.split(os.pathsep) if "/snap/" not in p)
            if not v:
                continue
        env[k] = v
    env["GZ_CONFIG_PATH"] = "/usr/share/gz"
    return env
