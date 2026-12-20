"""Experiment configuration: validation, precedence, sweeps, runner mapping."""

import copy
from pathlib import Path

import pytest
import yaml

from gigacity_edge.experiment import load_config
from gigacity_evaluation.spec import (
    ExperimentConfigError,
    ExperimentSpec,
    expand_sweep,
    resolve_spec,
    to_runner_configs,
)

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "configs/models"
INFRA = ROOT / "configs/infrastructure"

MOCK = {
    "name": "t",
    "infrastructure": {"mode": "local_mock"},
    "central": {"backend": "mock"},
    "edge": {"selector": "uniform", "frame_budget": 8},
    "workload": {"dataset": "synthetic"},
}


def runpod(**changes) -> dict:
    raw = {
        "name": "r",
        "infrastructure": {"mode": "runpod"},
        "central": {"backend": "vllm", "model_profile": "qwen3-vl-30b-a3b-fp8"},
        "edge": {"selector": "uniform", "frame_budget": 16},
        "workload": {"dataset": "tad", "questions_path": "data/tad/q.json"},
    }
    for dotted, value in changes.items():
        node = raw
        *path, last = dotted.split(".")
        for key in path:
            node = node.setdefault(key, {})
        node[last] = value
    return raw


def resolve(raw: dict):
    return resolve_spec(raw, models_root=MODELS, infra_root=INFRA)


def problems(raw: dict) -> list[str]:
    with pytest.raises(ExperimentConfigError) as error:
        resolve(raw)
    return error.value.problems


def test_mock_config_resolves_without_profiles():
    resolved = resolve(MOCK)
    assert resolved.mode == "local_mock"
    assert [a.name for a in resolved.arms] == ["uniform-8"]
    assert resolved.engine_argv is None and resolved.model_profile is None


def test_runpod_config_resolves_profiles_and_precedence():
    resolved = resolve(
        runpod(
            **{
                "central.overrides": {
                    "max_num_seqs": 8,
                    "gpu_types": ["NVIDIA L40S"],
                    "prefix_caching": True,
                }
            }
        )
    )
    argv = resolved.engine_argv
    assert argv[argv.index("--max-num-seqs") + 1] == "8"
    # Profile value kept when not overridden.
    assert argv[argv.index("--max-num-batched-tokens") + 1] == "4096"
    assert "--enable-prefix-caching" in argv
    assert "--no-enable-prefix-caching" not in argv
    assert resolved.gpu_types == ["NVIDIA L40S"]
    assert resolved.image == "vllm/vllm-openai:v0.11.0"  # from the model profile
    assert resolved.central_infra.name == "central"
    assert resolved.edge_infra.compute.kind == "cpu"
    assert argv[argv.index("--host") + 1] == "127.0.0.1"  # engine stays internal


def test_all_problems_are_reported_together():
    raw = copy.deepcopy(MOCK)
    raw["workload"].update(mode="open_loop", num_cameras=32)
    raw["network"] = {"bandwidth_mbps": 5}
    raw["edge"]["window_seconds"] = 10
    raw["edge"]["arms"] = [{"name": "a", "selector": "uniform", "budget": 4}]
    found = problems(raw)
    assert any("open_loop" in p for p in found)
    assert any("num_cameras" in p for p in found)
    assert any("bandwidth" in p for p in found)
    assert any("window_seconds" in p for p in found)
    assert any("either edge.selector" in p for p in found)


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        (
            runpod(**{"central.backend": "mock", "central.model_profile": None}),
            "runpod mode needs",
        ),
        (runpod(**{"central.model_profile": "nvidia-vlm"}), "disabled"),
        (runpod(**{"central.model_profile": "nope"}), "model profile not found"),
        (runpod(**{"edge.frame_budget": 64}), "engine limit"),
        (
            runpod(**{"central.overrides": {"gpu_types": ["NVIDIA A100"]}}),
            "does not allow",
        ),
        (runpod(**{"edge.prompt_variant": "v2-context"}), "prompt variants"),
        (
            runpod(**{"infrastructure.edge": {"profile": "edge", "replicas": 2}}),
            "replicas",
        ),
        (runpod(**{"infrastructure.central": {"profile": "edge"}}), "role edge"),
        (runpod(**{"edge.selector": "no-such"}), "unknown selector"),
        (
            runpod(
                **{"workload.dataset": "synthetic", "workload.questions_path": None}
            ),
            "synthetic",
        ),
        (runpod(**{"central.overrides": {"max_num_seqs": 0}}), "greater than or equal"),
        ({**MOCK, "central": {"backend": "vllm"}}, "local_mock mode needs"),
        ({**MOCK, "infrastructure": {"mode": "existing"}}, "central.url"),
        ({**MOCK, "unknown_section": {}}, "Extra inputs"),
    ],
)
def test_unsupported_combinations_are_errors(raw, fragment):
    assert any(fragment in p for p in problems(raw)), problems(raw)


def test_roi_zoom_doubles_the_image_count_for_the_limit():
    raw = runpod(**{"edge.frame_budget": 32, "edge.roi_zoom": True})
    raw["edge"]["selector"] = "yolo-interact"
    assert any("engine limit" in p for p in problems(raw))


def test_direct_vllm_exposes_the_engine():
    resolved = resolve(runpod(**{"central.endpoint_mode": "direct_vllm"}))
    argv = resolved.engine_argv
    assert argv[argv.index("--host") + 1] == "0.0.0.0"


def test_central_signature_changes_only_with_central_settings():
    base = resolve(runpod())
    edge_change = resolve(runpod(**{"edge.frame_budget": 8, "workload.concurrency": 1}))
    serving_change = resolve(
        runpod(**{"central.overrides": {"max_num_batched_tokens": 2048}})
    )
    assert base.central_signature() == edge_change.central_signature()
    assert base.edge_signature() == edge_change.edge_signature()
    assert base.central_signature() != serving_change.central_signature()


def test_runner_configs_carry_no_labels_and_unique_run_ids(tmp_path):
    raw = copy.deepcopy(MOCK)
    raw["edge"] = {
        "arms": [
            {"name": "u-4", "selector": "uniform", "budget": 4},
            {"name": "m-8", "selector": "motion-v2", "budget": 8},
        ],
        "jpeg_quality": 70,
        "max_image_side": 336,
    }
    configs = to_runner_configs(
        resolve(raw),
        run_id="run1",
        endpoint_url="http://c",
        output_dir=tmp_path,
        questions_path=tmp_path / "q.json",
        frame_cache_dir=None,
    )
    assert [c["run_name"] for c in configs] == ["run1--u-4", "run1--m-8"]
    assert all(c["dataset"]["labels_path"] is None for c in configs)
    assert all(len(c["arms"]) == 1 for c in configs)
    assert configs[0]["preprocessing"] == {
        "max_image_side": 336,
        "jpeg_quality": 70,
        "resize": True,
    }
    assert configs[0]["endpoint"]["base_url"] == "http://c"


def test_sweep_expansion(tmp_path):
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(MOCK))
    (tmp_path / "sweep.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "s",
                "base_config": "base.yaml",
                "sweep": {"edge.frame_budget": [4, 32], "workload.concurrency": [1, 4]},
            }
        )
    )
    _sweep, variants = expand_sweep(tmp_path / "sweep.yaml")
    assert len(variants) == 4
    names = [config["name"] for config, _ in variants]
    assert names[0] == "t--frame_budget4-concurrency1"
    assert len(set(names)) == 4
    config, params = variants[-1]
    assert params == {"edge.frame_budget": 32, "workload.concurrency": 4}
    assert config["edge"]["frame_budget"] == 32
    assert MOCK["edge"]["frame_budget"] == 8  # base not mutated
    for config, _ in variants:
        resolve(config)


def test_sweep_rejects_paths_through_values(tmp_path):
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(MOCK))
    (tmp_path / "sweep.yaml").write_text(
        yaml.safe_dump(
            {"name": "s", "base_config": "base.yaml", "sweep": {"name.x": [1]}}
        )
    )
    with pytest.raises(ExperimentConfigError):
        expand_sweep(tmp_path / "sweep.yaml")


@pytest.mark.parametrize(
    "path", sorted((ROOT / "configs/experiments").glob("*.yaml")), ids=lambda p: p.name
)
def test_example_experiment_files_match_the_schema(path):
    raw = yaml.safe_load(path.read_text())
    if "sweep" in raw:
        expand_sweep(path)
    else:
        ExperimentSpec.model_validate(raw)


@pytest.mark.parametrize(
    "path",
    sorted(ROOT.glob("configs/tad_*.yaml")) + [ROOT / "configs/e2e_central.yaml"],
    ids=lambda p: p.name,
)
def test_existing_ab_configs_still_load(path):
    # The runner configs A/B already use are untouched by the new layers.
    assert load_config(path).arms
