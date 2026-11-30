import json
import sys
from argparse import Namespace
from types import ModuleType, SimpleNamespace

import pytest

from scripts.eval_pass_metrics import log_eval_metrics

NUM_GPUS = 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "groups, global_size, dataset_size, group_ids, expected, expected_prompts",
    [
        pytest.param([[1], [0]], 1, None, False, {"pass@1": 0.5}, 2, id="one-attempt"),
        pytest.param([[1, 0, 0, 0], [0] * 4], 4, None, False, {"pass@1": 0.125}, 2, id="four"),
        pytest.param([[1, 0, 0, 0, 0]], 5, None, False, {"pass@1": 0.2, "pass@5": 1.0}, 1, id="five"),
        pytest.param([[1] + [0] * 5], 6, None, False, {"pass@1": 1 / 6, "pass@5": 5 / 6}, 1, id="six"),
        pytest.param([[1] * 5, [0] * 4], 5, None, True, {"pass@1": 0.5}, 2, id="unequal-with-ids"),
        pytest.param([[1] * 5, [0]], 5, None, False, {"pass@1": 1.0}, 1, id="partial-tail-without-ids"),
        pytest.param([[1], [0], [0], [0], [0]], 5, 1, False, {"pass@1": 0.2}, 5, id="dataset-override"),
        pytest.param(
            [[1] + [0] * 5, [0] * 5], 6, None, True,
            {"pass@1": 1 / 12, "pass@5": 5 / 12}, 2, id="unequal-with-five-each",
        ),
        pytest.param([], 5, None, False, {"pass@1": 0.0}, 0, id="empty"),
    ],
)
def test_logged_pass_rates(
    groups, global_size, dataset_size, group_ids, expected, expected_prompts, tmp_path, monkeypatch,
):
    # The pass metrics do not need the Ray rollout worker or its timing statistics.
    rollout = ModuleType("slime.ray.rollout")
    rollout.compute_metrics_from_samples = lambda args, samples: {}
    monkeypatch.setitem(sys.modules, "slime.ray.rollout", rollout)
    monkeypatch.setenv("EVAL_OUTPUT_DIR", str(tmp_path))
    args = Namespace(
        n_samples_per_eval_prompt=global_size,
        eval_datasets=[SimpleNamespace(name="toy", n_samples_per_eval_prompt=dataset_size)],
        use_wandb=False,
        use_tensorboard=False,
        wandb_always_use_train_step=False,
    )
    samples = [
        SimpleNamespace(group_index=idx if group_ids else None, reward={"acc": bool(ok)})
        for idx, group in enumerate(groups)
        for ok in group
    ]
    rewards = [float(ok) for group in groups for ok in group]
    log_eval_metrics(0, args, {"toy": {"samples": samples, "rewards": rewards}}, {})

    metrics = json.loads((tmp_path / "eval_metrics_rollout0.json").read_text())
    pass_rates = {
        key.removeprefix("eval/toy/"): value for key, value in metrics.items() if key.startswith("eval/toy/pass@")
    }
    assert pass_rates == pytest.approx(expected)
    assert metrics["eval/toy/num_prompts"] == expected_prompts
    assert metrics["eval/toy/num_samples"] == len(samples)
