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


def _proc_text(path: str) -> list[str]:
    try:
        with open(path, "rb") as f:
            return [p.decode(errors="replace") for p in f.read().split(b"\0") if p]
    except OSError:  # gone, or another user's process
        return []


def other_gz_servers(env: dict | None = None, proc: str = "/proc") -> list[tuple[int, str]]:
    """Gazebo servers (``gz sim -s``) already running that would clash with one started with
    ``env``: same Gazebo partition (their worlds, models and topics mix) or same ROS domain
    (their ROS topics mix). Returns [(pid, why), ...].

    A launch closed without Ctrl-C (e.g. its terminal tab closed) can leave its server behind;
    the next launch's robots then spawn into both worlds and the walkers fall over."""
    env = os.environ if env is None else env
    partition = env.get("GZ_PARTITION", "")
    domain = env.get("ROS_DOMAIN_ID", "") or "0"
    found = []
    for name in os.listdir(proc):
        if not name.isdigit() or int(name) == os.getpid():
            continue
        args = _proc_text(os.path.join(proc, name, "cmdline"))
        if len(args) == 1:  # gz (a Ruby script) rewrites its title: "gz sim -s -r world.sdf"
            args = args[0].split()
        if not any(os.path.basename(a) == "gz" for a in args[:2]) or "sim" not in args or "-s" not in args:
            continue
        other = dict(v.split("=", 1) for v in _proc_text(os.path.join(proc, name, "environ")) if "=" in v)
        why = []
        if other.get("GZ_PARTITION", "") == partition:
            why.append(f"Gazebo partition {partition or '(default)'}")
        if (other.get("ROS_DOMAIN_ID", "") or "0") == domain:
            why.append(f"ROS domain {domain}")
        if why:
            found.append((int(name), " and ".join(why)))
    return sorted(found)
