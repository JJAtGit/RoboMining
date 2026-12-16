"""Gemini VLM: prompts, parsing, task checking, camera geometry and images (no network)."""
import json
import math

import cv2
import numpy as np
import pytest

from robomining_vlm import gemini, geometry
from robomining_vlm.images import annotate, to_jpeg

NODES = {
    "pit_floor_center": {"xyz": [0.0, 0.0, -10.0], "zone": "floor"},
    "dig_face": {"xyz": [6.0, -10.0, -10.0], "zone": "floor"},
    "ramp_top": {"xyz": [-40.0, 30.0, 0.0], "zone": "surface"},
    "rom_ne": {"xyz": [120.0, 10.0, 0.0], "zone": "surface"},
    "park_3": {"xyz": [55.0, -28.0, 0.0], "zone": "parking"},
    "crusher_feed": {"xyz": [150.0, -20.0, 0.0], "zone": "plant"},
}
ROBOTS = {
    "go2_scout": {"type": "go2", "kind": "ground", "capabilities": ["patrol", "inspect"], "home": "park_3"},
    "m350_survey": {"type": "m350", "kind": "air", "capabilities": ["survey", "map", "follow"]},
    "hauler_01": {"type": "hauler", "kind": "ground", "capabilities": ["haul"]},
    "excavator_01": {"type": "excavator", "kind": "ground", "capabilities": ["excavate"]},
}


# ------------------------------------------------------------------ queries and prompts
def test_parse_query_forms():
    q = gemini.parse_query("detect: haul trucks")
    assert (q["task"], q["prompt"], q["camera"]) == ("detect", "haul trucks", "")
    q = gemini.parse_query("@go2_scout point: the ramp entrance")
    assert (q["task"], q["prompt"], q["camera"]) == ("point", "the ramp entrance", "go2_scout")
    q = gemini.parse_query("how far is the excavator from the wall?")
    assert q["task"] == "spatial" and q["prompt"].startswith("how far")   # plain text moves nothing
    q = gemini.parse_query('{"task": "plan", "prompt": "inspect it", "model": "fast", "dispatch": false,'
                           ' "cameras": "m350_survey"}')
    assert (q["task"], q["model"], q["dispatch"], q["cameras"]) == ("orchestrate", "fast", False, ["m350_survey"])
    assert gemini.parse_query("Note: this is not a task")["task"] == "spatial"


def test_models_and_prompts():
    assert gemini.model_name("er") == "gemini-robotics-er-2-preview"
    assert gemini.model_name("fast") == "gemini-3.8-flash"
    assert gemini.model_name("gemini-x") == "gemini-x"
    for p in (gemini.detect_prompt("trucks"), gemini.point_prompt("the ramp"), gemini.spatial_prompt("where?")):
        assert "JSON" in p and "0-1000" in p
    robots = [{"name": n, **r, "state": "IDLE", "pose": (1, 2, 3)} for n, r in ROBOTS.items()]
    p = gemini.orchestrate_prompt("inspect the crusher", robots, NODES, ["m350_survey/camera"])
    for word in ("go2_scout", "crusher_feed", "excavate", "m350_survey/camera", "home park_3", "inspect the crusher"):
        assert word in p


def test_api_key_from_env_file(tmp_path, monkeypatch):
    for n in gemini.API_KEY_NAMES:
        monkeypatch.delenv(n, raising=False)
    env = tmp_path / ".env"
    env.write_text("DEEPSEEK_API_KEY=ds\nGEMENI_API_KEY=gm-typo\n")
    assert gemini.api_key(str(env)) == ("gm-typo", str(env))
    env.write_text("GEMENI_API_KEY=gm-typo\nGEMINI_API_KEY=gm\n")
    assert gemini.api_key(str(env))[0] == "gm"   # the proper name wins
    monkeypatch.setenv("GOOGLE_API_KEY", "g-env")
    assert gemini.api_key(str(env)) == ("g-env", "environment")


# ------------------------------------------------------------------ answers
def test_parse_json_tolerates_fences_and_chatter():
    assert gemini.parse_json('```json\n[{"point": [1, 2]}]\n```') == [{"point": [1, 2]}]
    assert gemini.parse_json('Here you go: {"answer": "yes"} hope it helps') == {"answer": "yes"}
    with pytest.raises(ValueError):
        gemini.parse_json("no json at all")


def test_points_and_boxes_to_pixels():
    pts = gemini.parse_points([{"point": [750, 219], "label": "truck"}, {"point": [1]}, {"nope": 1},
                               {"point": [1200, -5], "label": "off"}], 640, 480)
    assert pts[0] == {"label": "truck", "px": [140.2, 360.0]}
    assert pts[1]["px"] == [0.0, 480.0]   # clamped into the image
    boxes = gemini.parse_boxes({"objects": [{"box_2d": [625, 94, 875, 344], "label": "box"},
                                            {"box_2d": [500, 500, 500, 500], "label": "empty"}]}, 640, 480)
    assert len(boxes) == 1 and boxes[0]["box_px"] == [60.2, 300.0, 220.2, 420.0]
    assert boxes[0]["px"] == [140.2, 360.0]


def test_parse_tasks_checks_and_resolves():
    data = {"reply": "Sending the Go2 to inspect, then home.", "tasks": [
        {"id": "look", "type": "inspect", "params": {"robot": "go2_scout", "nodes": ["crusher_feed",
                                                                                       {"point": [500, 500]}]}},
        {"id": "home", "type": "goto", "params": {"robot": "go2_scout", "node": "park_3"}, "depends_on": ["look"]},
        {"id": "fly", "type": "survey", "params": {"robot": "go2_scout"}},              # can't survey
        {"id": "bad", "type": "goto", "params": {"robot": "go2_scout", "node": "moon"}},  # unknown node
        {"id": "after_bad", "type": "goto", "params": {"robot": "hauler_01", "node": "rom_ne"},
         "depends_on": ["bad"]},
        {"id": "dance", "type": "dance", "params": {}},
        {"id": "dig", "type": "excavate", "params": {"robot": "excavator_01", "truck": "hauler_01"},
         "depends_on": ["mission_task"]},
    ]}
    plan = gemini.parse_tasks(data, ROBOTS, NODES, "vlm1", lambda cam, yx: "dig_face", existing={"mission_task"})
    assert plan.reply.startswith("Sending")
    ids = [t["id"] for t in plan.tasks]
    assert ids == ["vlm1_look", "vlm1_home", "vlm1_dig"]
    assert plan.tasks[0]["params"]["nodes"] == ["crusher_feed", "dig_face"]   # image point -> node
    assert plan.tasks[1]["depends_on"] == ["vlm1_look"] and plan.tasks[2]["depends_on"] == ["mission_task"]
    text = " ".join(plan.warnings)
    for why in ("can't survey", "unknown site node 'moon'", "dropped: depends on dropped", "unknown task type"):
        assert why in text
    # no way to place the image point: that task, and the one waiting for it, are dropped
    plan = gemini.parse_tasks(data, ROBOTS, NODES, resolve_point=lambda c, p: None, existing={"mission_task"})
    assert [t["id"] for t in plan.tasks] == ["vlm_dig"]
    assert any("could not place the image point" in w for w in plan.warnings)


def test_generate_sends_labelled_jpegs_and_json_mode():
    pytest.importorskip("google.genai")
    seen = {}

    class Models:
        def generate_content(self, model, contents, config):
            seen.update(model=model, contents=contents, config=config)
            return type("R", (), {"text": "[]"})()

    g = gemini.Gemini("k", client=type("C", (), {"models": Models()})())
    assert g.generate("gemini-3.8-flash", "find", [("m350_survey/camera", b"\xff\xd8jpeg")], 0.3, 0) == "[]"
    assert seen["contents"][0] == "Image from camera m350_survey/camera:"
    assert seen["contents"][1].inline_data.mime_type == "image/jpeg"
    assert seen["contents"][-1] == "find"
    assert seen["config"].response_mime_type == "application/json"
    assert seen["config"].thinking_config.thinking_budget == 0


# ------------------------------------------------------------------ geometry
def test_nadir_gimbal_camera_sees_straight_down():
    body = (10.0, 20.0, 25.0)                       # hovering 35 m above the pit floor
    o, R = geometry.gimbal_camera_pose(body, np.eye(3), 0.0, 0.0, math.pi / 2)
    assert np.allclose(R @ [1, 0, 0], [0, 0, -1], atol=1e-9)         # looks down
    f = geometry.focal(640, 1.2217)
    p = geometry.image_point_to_world(320, 240, o, R, f, f, 320, 240, NODES)
    assert p[2] == pytest.approx(-10.0) and p[0] == pytest.approx(o[0]) and p[1] == pytest.approx(o[1])
    # top of the image is ahead of the drone (+x when level, yaw 0)
    top = geometry.image_point_to_world(320, 0, o, R, f, f, 320, 240, NODES)
    assert top[0] > o[0] + 10 and abs(top[1] - o[1]) < 1e-6
    # gimbal yawed 90 deg left: the top of the image is to the north (+y)
    o, R = geometry.gimbal_camera_pose(body, np.eye(3), math.pi / 2, 0.0, math.pi / 2)
    top = geometry.image_point_to_world(320, 0, o, R, f, f, 320, 240, NODES)
    assert top[1] > o[1] + 10
    # the left of the image is to the left of the camera
    o, R = geometry.gimbal_camera_pose(body, np.eye(3), 0.0, 0.0, math.pi / 2)
    left = geometry.image_point_to_world(0, 240, o, R, f, f, 320, 240, NODES)
    assert left[1] > o[1] + 10


def test_level_camera_and_horizon():
    o, R = geometry.fixed_camera_pose((0, 0, 1.0), geometry.quat_matrix(0, 0, 0, 1), (1.6, 0, 0.75, 0, 0.1, 0))
    f = geometry.focal(640, 1.2)
    assert geometry.image_point_to_world(320, 0, o, R, f, f, 320, 240, {"g": {"xyz": [0, 0, 0]}}) is None
    p = geometry.image_point_to_world(320, 479, o, R, f, f, 320, 240, {"g": {"xyz": [0, 0, 0]}})
    assert p is not None and p[0] > o[0] and p[2] == pytest.approx(0.0)


def test_camera_mounts_and_nearest_node():
    assert geometry.camera_mount("m350", "camera")[0] == "gimbal"
    assert geometry.camera_mount("ugv", "camera")[0] == "fixed"
    assert geometry.camera_mount("g1", "head_camera") is None          # walking: torso moves
    assert geometry.camera_mount("g1", "head_camera", legged=False)[0] == "fixed"
    assert geometry.camera_mount("hauler", "camera") is None
    assert geometry.nearest_node((5, -9), NODES) == ("dig_face", pytest.approx(math.hypot(1, 1)))
    assert geometry.quat_matrix(0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)) @ [1, 0, 0] == \
        pytest.approx([0, 1, 0])


# ------------------------------------------------------------------ images
def test_jpeg_and_annotation():
    img = np.zeros((1080, 1920, 3), np.uint8)
    jpg = to_jpeg(img, max_size=1024, quality=80)
    back = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert back.shape[:2] == (576, 1024) and jpg[:2] == b"\xff\xd8"
    out = annotate(img, [{"box_px": [10, 10, 200, 100], "label": "truck"}],
                   [{"px": [500, 500], "label": "rock", "node": "dig_face"}], "detect: trucks")
    assert out.shape == img.shape and out.any() and not img.any()   # drawn on a copy
    json.dumps({"ok": True})
