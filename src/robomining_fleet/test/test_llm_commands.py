"""LLM commander: the DeepSeek request and checking its JSON plan (no network: the API is mocked)."""
import io
import json
import urllib.error

import pytest

from robomining_fleet.llm_commands import (MAX_DURATION, RobotInfo, api_key, ask_deepseek, describe, is_stop, parse_plan,
                                           request_body, system_prompt)


@pytest.fixture
def fleet():
    return {
        "go2_scout": RobotInfo("go2_scout", "go2", "ground", 1.0, 1.0, "IDLE"),
        "hauler_01": RobotInfo("hauler_01", "hauler", "ground", 2.0, 0.5, "IDLE"),
        "m350_survey": RobotInfo("m350_survey", "m350", "air", 8.0, 1.0, "IDLE"),
        "g1_01": RobotInfo("g1_01", "g1", "ground", 0.6, 0.6, "BUSY"),
    }


def plan_json(*cmds, reply="ok"):
    return json.dumps({"reply": reply, "commands": list(cmds)})


def test_request_uses_json_output_and_lists_the_fleet(fleet):
    body = request_body("drive the go2 forward", list(fleet.values()))
    assert body["response_format"] == {"type": "json_object"}
    assert body["model"] == "deepseek-chat"
    sys_msg = body["messages"][0]["content"]
    assert "json" in sys_msg   # DeepSeek's JSON mode needs the word in the prompt
    for name in fleet:
        assert name in sys_msg
    assert "BUSY" in system_prompt(list(fleet.values()))
    assert body["messages"][1] == {"role": "user", "content": "drive the go2 forward"}


def test_ask_deepseek_posts_and_returns_the_content(fleet):
    sent = {}
    answer = plan_json({"robot": "go2_scout", "linear_x": 0.5, "duration": 2})

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout):
        sent["url"], sent["auth"], sent["body"] = req.full_url, req.get_header("Authorization"), json.loads(req.data)
        return Resp(json.dumps({"choices": [{"message": {"content": answer}}]}).encode())

    out = ask_deepseek("go", list(fleet.values()), api_key="test-key", opener=opener)
    assert out == answer
    assert sent["url"] == "https://api.deepseek.com/chat/completions"
    assert sent["auth"] == "Bearer test-key"
    assert sent["body"]["response_format"]["type"] == "json_object"


def test_api_key_from_environment_or_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("OTHER_KEY=abc\n# comment\nexport DEEPSEEK_API_KEY='sk-file'\n")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert api_key(env_file=str(env)) == ("sk-file", str(env))
    assert api_key(env_file=str(tmp_path / "missing")) == ("", "")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env")
    assert api_key(env_file=str(env)) == ("sk-env", "environment")


def test_ask_deepseek_errors(fleet):
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        ask_deepseek("go", [])

    def denied(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"error":"bad key"}'))
    with pytest.raises(RuntimeError, match="401"):
        ask_deepseek("go", [], api_key="x", opener=denied)


def test_plan_runs_in_order_per_robot_and_clamps(fleet):
    plan = parse_plan(plan_json(
        {"robot": "hauler_01", "linear_x": 5.0, "duration": 4},      # over the 2 m/s limit
        {"robot": "hauler_01", "angular_z": -3.0, "duration": 2},    # over 0.5 rad/s
        {"robot": "go2_scout", "linear_x": 0.5, "linear_y": 0.3, "duration": 99}), fleet)
    h = plan.segments["hauler_01"]
    assert [s.linear_x for s in h] == [2.0, 0.0] and h[1].angular_z == -0.5
    g = plan.segments["go2_scout"][0]
    assert g.linear_y == 0.0 and g.duration == MAX_DURATION   # ground robots don't strafe
    assert any("ground robot" in w for w in plan.warnings) and any("capped" in w for w in plan.warnings)


def test_groups_busy_robots_and_unknown_names(fleet):
    plan = parse_plan(plan_json({"robot": "all", "linear_x": 0.3, "duration": 1}), fleet)
    assert set(plan.segments) == {"go2_scout", "hauler_01", "m350_survey"}   # g1 is busy
    assert any("g1_01 is busy" in w for w in plan.warnings)
    plan = parse_plan(plan_json({"robot": "G1_01", "linear_x": 0.3}), fleet)  # named: obeyed
    assert set(plan.segments) == {"g1_01"} and plan.segments["g1_01"][0].duration == 3.0
    plan = parse_plan(plan_json({"robot": "air", "linear_z": 2.0, "duration": 3}), fleet)
    assert set(plan.segments) == {"m350_survey"} and plan.segments["m350_survey"][0].linear_z == 2.0
    plan = parse_plan(plan_json({"robot": "bulldozer_9", "linear_x": 1}), fleet)
    assert not plan.segments and "unknown robot" in plan.warnings[0]
    assert parse_plan(plan_json({"robot": "all"}), fleet, allow_busy=True).segments.keys() == fleet.keys()


def test_bad_llm_output_moves_nothing(fleet):
    for text in ("not json", "[1, 2]", json.dumps({"commands": "drive"}),
                 json.dumps({"commands": [{"robot": "go2_scout", "linear_x": "fast", "duration": None}]})):
        plan = parse_plan(text, fleet)
        for segs in plan.segments.values():
            assert all(s.linear_x == 0.0 for s in segs)
    assert parse_plan("not json", fleet).warnings


def test_stop_words_and_description(fleet):
    assert is_stop("STOP!") and is_stop("all stop") and is_stop(" halt ")
    assert not is_stop("stop the hauler after 5 m")
    plan = parse_plan(plan_json({"robot": "go2_scout", "linear_x": 0.5, "duration": 2},
                                {"robot": "go2_scout", "duration": 0}), fleet)
    assert describe(plan) == "go2_scout: vx=+0.50 wz=+0.00 for 2 s, then stop"
