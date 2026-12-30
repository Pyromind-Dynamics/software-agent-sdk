import base64
import hashlib
import io
import json
import os
import runpy
from pathlib import Path

import pytest
from PIL import Image

from pyromind_common.platform.preparation import StagingDirectory
from pyromind_common.platform.reward_worker import prepare_training_reward
from pyromind_common.tools.workflow.dsl_to_xyflow import convert_dsl_to_xyflow


TEMPLATE = (
    Path(__file__).resolve().parents[2]
    / ".agents/skills/inference-evaluation/references/visual_reward.py"
)


@pytest.fixture
def visual_script(tmp_path, monkeypatch):
    for name in (
        "DF_MODEL_NAME",
        "DF_API_URL",
        "DF_API_KEY",
        "PYROMIND_DATAFLOW_PROFILES",
    ):
        monkeypatch.delenv(name, raising=False)
    script = tmp_path / "reward.py"
    script.write_bytes(TEMPLATE.read_bytes())
    (tmp_path / "task_prompt.md").write_text("Locate the marked dimension")
    (tmp_path / "rubric.json").write_text(
        json.dumps({"items": [{"criterion": "diameter"}]})
    )
    (tmp_path / "calibration.json").write_text(
        json.dumps(
            [
                {"judge_model": "test-vision", "judge_profile": "vision"},
                {"case_id": "other", "feedback": "Preserve Ø"},
            ]
        )
    )
    return script


def test_prepare_uses_only_platform_vision_and_original_questions(
    visual_script, monkeypatch
):
    reward = runpy.run_path(str(visual_script))
    profile = {"DF_API_URL": "https://vision.test/v1", "DF_MODEL_NAME": "test-vision"}
    monkeypatch.setenv("PYROMIND_DATAFLOW_PROFILES", json.dumps({"vision": profile}))
    requests = []
    verdict = {
        "judgments": [{"criterion": "diameter", "level": "pass", "reason": "visible"}]
    }

    def judge(request, *, timeout):
        assert request.full_url == "https://vision.test/v1/chat/completions"
        assert request.get_header("Authorization") is None
        body = json.loads(request.data)
        assert body["model"] == "test-vision"
        instructions = json.loads(body["messages"][1]["content"][-1]["text"])
        requests.append((instructions["prompt"], instructions["prediction"]))
        content = f"```json\n{json.dumps(verdict)}\n```"
        return io.BytesIO(
            json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", judge)
    images = ["data:image/png;base64,abc="]
    row = {"media": images, "sample": {"prompt": "Q1", "answer": "hidden"}}
    case = reward["parse_record"](row)
    assert case == {"images": images, "prompt": "Q1"}
    assert reward["score_case"](case, "A1")["overall_score"] == 1
    assert "DF_MODEL_NAME" not in os.environ
    monkeypatch.setenv("DF_API_KEY", "unrelated-key")
    monkeypatch.setenv("DF_API_URL", "https://unrelated.test")
    monkeypatch.setenv("DF_MODEL_NAME", "unrelated-model")
    reward["score_case"]({"sample": {"user_prompt": "Q2"}, "media": images}, "A2")
    prompts = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": "Q3"}],
        },
        {"role": "assistant", "content": "hidden"},
    ]
    assert reward["studio_reward"](
        [[{"role": "assistant", "content": "A3"}], "A4"],
        images=[images, images],
        prompts=[prompts, "Q4"],
    ) == [1, 1]
    reward["studio_reward"](["A5"], cases=[{"images": images, "question": "Q5"}])
    assert requests == [(f"Q{i}", f"A{i}") for i in range(1, 6)]

    with pytest.raises(ValueError, match="prompt"):
        reward["score_case"]({"images": images}, "A6")
    with pytest.raises(ValueError, match="prompt"):
        reward["studio_reward"](["A6"], images=[images], prompts=[" "])
    with pytest.raises(ValueError, match="one case"):
        reward["studio_reward"](["A6"], cases=[case, case])
    monkeypatch.setenv("DF_MODEL_NAME", "test-vision")
    monkeypatch.setenv("PYROMIND_DATAFLOW_PROFILES", json.dumps({"text": profile}))
    with pytest.raises(ValueError, match="vision"):
        reward["score_case"](case, "A6")
    assert len(requests) == 5


def test_vision_key_is_private_to_the_authorized_request(visual_script, monkeypatch):
    profile = {
        "DF_API_URL": "https://vision.test/v1",
        "DF_MODEL_NAME": "test-vision",
        "DF_API_KEY": "judge-key",
    }
    monkeypatch.setenv("PYROMIND_DATAFLOW_PROFILES", json.dumps({"vision": profile}))

    def reject(request, *, timeout):
        assert request.get_header("Authorization") == "Bearer judge-key"
        assert "Authorization" not in request.headers
        assert b"judge-key" not in request.data
        raise OSError("judge-key")

    monkeypatch.setattr("urllib.request.urlopen", reject)
    reward = runpy.run_path(str(visual_script))
    case = {"images": ["data:image/png;base64,abc="], "prompt": "Q1"}
    with pytest.raises(ValueError, match="Visual Judge") as error:
        reward["score_case"](case, "A1")
    assert "judge-key" not in str(error.value)
    assert "DF_API_KEY" not in os.environ


@pytest.mark.parametrize("image_kind", ["path", "pathlike", "data_url", "pil"])
def test_visual_judge_request_and_train_eval_consume_same_evidence(
    tmp_path, monkeypatch, image_kind, visual_script
):
    script = visual_script
    calibration = tmp_path / "calibration.json"
    config = json.loads(calibration.read_text())
    config[0]["image_only"] = True
    calibration.write_text(json.dumps(config))
    image = tmp_path / "input.png"
    Image.new("RGB", (2, 2), (255, 0, 0)).save(image)
    reference = {
        "path": str(image),
        "pathlike": image,
        "data_url": "data:image/png;base64,"
        + base64.b64encode(image.read_bytes()).decode(),
        "pil": Image.open(image),
    }[image_kind]
    monkeypatch.setenv("DF_MODEL_NAME", "test-vision")
    monkeypatch.setenv("DF_API_URL", "http://localhost/v1")
    verdict = "partial"
    requests = []
    authorizations = []

    def judge(request, *, timeout):
        body = json.loads(request.data)
        requests.append(body)
        authorizations.append(request.get_header("Authorization"))
        parts = body["messages"][1]["content"]
        assert (
            base64.b64decode(parts[0]["image_url"]["url"].split(",")[1])
            == image.read_bytes()
        )
        instructions = json.loads(parts[1]["text"])
        assert instructions["confirmed_examples"][0]["case_id"] == "other"
        assert instructions["criteria_in_order"][0]["options"] == [
            "fail",
            "partial",
            "pass",
        ]
        assert instructions["prediction"] == "7 mm"
        assert "reference_answer" not in instructions
        content = json.dumps(
            {
                "judgments": [
                    {
                        "criterion": "diameter",
                        "level": verdict,
                        "reason": "diameter symbol missing",
                    }
                ]
            }
        )
        return io.BytesIO(
            json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", judge)
    reward = runpy.run_path(str(script))
    case = reward["parse_record"](
        {"images": [str(image)], "reference_answer": "never send"}
    )
    assert reward["score_case"](case, "7 mm")["overall_score"] == 0.5
    assert reward["studio_reward"](["7 mm"], images=[[reference]]) == [0.5]
    assert requests[0] == requests[1]
    assert reward["studio_reward"](
        ["7 mm", "7 mm"], images=[[reference], [reference]]
    ) == [0.5, 0.5]
    assert reward["studio_reward"](["7 mm"], cases=[{"images": reference}]) == [0.5]
    verdict = "insufficient"
    with pytest.raises(ValueError, match="judgment"):
        reward["score_case"](case, "7 mm")
    monkeypatch.setenv("DF_MODEL_NAME", "different")
    with pytest.raises(ValueError, match="reviewed model"):
        reward["score_case"](case, "7 mm")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"judge_kind": "llm"}))
    monkeypatch.setenv(
        "PYROMIND_DATAFLOW_PROFILES",
        json.dumps(
            {
                "vision": {
                    "DF_MODEL_NAME": "test-vision",
                    "DF_API_URL": "http://localhost/v1",
                    "DF_API_KEY": "test-judge-key",
                }
            }
        ),
    )
    worker_dir = tmp_path / "worker"
    config = prepare_training_reward(
        entry=f"{script}:studio_reward",
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        staging=StagingDirectory(local=worker_dir, storage=str(worker_dir)),
    )
    workflow = convert_dsl_to_xyflow(
        'reward = RewardItemBuilderCustomNode(name="rubric", weight=1.0, '
        f"entry={config['entry']!r}, kwargs={config['kwargs']!r})"
    )
    config = workflow["nodes"][0]["data"]["config"]
    parameters = json.loads(config["kwargs"])
    monkeypatch.delenv("DF_MODEL_NAME")
    monkeypatch.delenv("DF_API_URL")
    monkeypatch.delenv("PYROMIND_DATAFLOW_PROFILES")
    monkeypatch.setenv("DF_API_KEY", "unrelated-worker-key")
    verdict = "partial"
    factory_file, factory_name = config["entry"].rsplit(":", 1)
    worker_reward = runpy.run_path(factory_file)[factory_name](**parameters)
    assert worker_reward(["7 mm"], images=[[reference]]) == [0.5]
    assert requests[-1] == requests[0]
    assert authorizations[-1] == "Bearer test-judge-key"
    assert worker_reward(["7 mm"], images=[[reference]], prompts=["Q1"]) == [0.5]
    assert (
        json.loads(requests[-1]["messages"][1]["content"][-1]["text"])["prompt"] == "Q1"
    )
    assert "test-judge-key" not in Path(factory_file).read_text()
    assert "DF_MODEL_NAME" not in os.environ
    assert "DF_API_URL" not in os.environ
    assert os.environ["DF_API_KEY"] == "unrelated-worker-key"
    verdict = "insufficient"
    with pytest.raises(ValueError, match="judgment"):
        worker_reward(["7 mm"], images=[[reference]])
    assert "DF_MODEL_NAME" not in os.environ
    assert os.environ["DF_API_KEY"] == "unrelated-worker-key"
    manifest.write_text(json.dumps({"judge_kind": "code"}))
    assert prepare_training_reward(
        entry=f"{script}:studio_reward",
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        staging=StagingDirectory(local=worker_dir, storage=str(worker_dir)),
    ) == {"entry": f"{script}:studio_reward", "kwargs": ""}
