import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "launch"))
from gz_env import other_gz_servers  # noqa: E402


def _proc(tmp_path, pid, args, env):
    d = tmp_path / str(pid)
    d.mkdir()
    (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in args) + b"\0")
    (d / "environ").write_bytes(b"\0".join(f"{k}={v}".encode() for k, v in env.items()) + b"\0")


def test_finds_servers_sharing_partition_or_domain(tmp_path):
    _proc(tmp_path, 101, ["gz", "sim", "-s", "-r", "world.sdf"], {})                  # default, domain 0
    _proc(tmp_path, 102, ["gz", "sim", "-g"], {})                                     # a GUI, not a server
    _proc(tmp_path, 103, ["gz", "sim", "-s", "w.sdf"], {"GZ_PARTITION": "test", "ROS_DOMAIN_ID": "77"})
    _proc(tmp_path, 104, ["/usr/bin/ruby", "/usr/bin/gz", "sim", "-s", "w.sdf"], {"ROS_DOMAIN_ID": "5"})
    d = tmp_path / "105"  # gz rewrites its process title into one string
    d.mkdir()
    (d / "cmdline").write_bytes(b"gz sim -s -r /home/x/world.sdf\0")
    (d / "environ").write_bytes(b"ROS_DOMAIN_ID=0\0")
    (tmp_path / "self").mkdir()
    found = dict(other_gz_servers({}, str(tmp_path)))
    assert set(found) == {101, 104, 105}
    assert "partition" in found[101] and "domain" in found[101]
    assert "domain" not in found[104]
    # an isolated test sim (own partition and domain) clashes with neither
    assert other_gz_servers({"GZ_PARTITION": "mine", "ROS_DOMAIN_ID": "78"}, str(tmp_path)) == []
    assert [p for p, _ in other_gz_servers({"GZ_PARTITION": "test"}, str(tmp_path))] == [101, 103, 105]
