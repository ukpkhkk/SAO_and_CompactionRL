from argparse import Namespace
from types import SimpleNamespace

import _cp_dist_helpers  # noqa: F401 - install the CPU Megatron stub before importing slime
import pytest
import torch

from slime.backends.megatron_utils import cp_utils, loss


@pytest.mark.parametrize(
    "size,rank,mask,expected",
    [
        (1, 0, [1, 1], [-0.25, -1.0]),
        (1, 0, [1, 1, 0], [-1 / 3, -1.0, 0.0]),
        (1, 0, [0, 0], [0.0, 0.0]),
        # T=8: rank 0 owns indices [0, 5], rank 1 owns [1, 2, 3, 4].
        (2, 0, [1, 0, 1, 1, 0, 0], [-25 / 144, 0.0]),
        (2, 1, [1, 0, 1, 1, 0, 0], [0.0, -5 / 12, -1.0, 0.0]),
        # T=5: even with no observations the last token belongs to rank 1.
        (2, 0, [1, 1, 1], [-1 / 9]),
        (2, 1, [1, 1, 1], [-1 / 3, -1.0]),
    ],
)
def test_ppo_terminal_reward(monkeypatch, size, rank, mask, expected):
    monkeypatch.setattr(loss.mpu, "is_pipeline_last_stage", lambda: True, raising=False)
    monkeypatch.setattr(loss.mpu, "get_context_parallel_world_size", lambda: size, raising=False)
    monkeypatch.setattr(loss.mpu, "get_context_parallel_rank", lambda: rank, raising=False)
    monkeypatch.setattr(loss.mpu, "get_context_parallel_group", lambda: None, raising=False)
    # The peer contributes zero values and zero token rewards. Keep the real CP offsets and slicing.
    monkeypatch.setattr(cp_utils, "dist", SimpleNamespace(nn=SimpleNamespace(all_reduce=lambda x, group: x)))
    args = Namespace(
        advantage_estimator="ppo",
        enable_length_adaptive=True,
        skip_observation_gae=True,
        gamma=0.5,
        lambd=0.9,
        adaptive_alpha=1.0,
        normalize_advantages=False,
        use_rollout_logprobs=False,
        use_opd=False,
        custom_advantage_function_path=None,
        kl_coef=0.0,
        overlong_reward_coef=0.0,
        answer_format_reward_coef=0.0,
        tool_call_format_reward_coef=0.0,
    )
    batch = {
        "response_lengths": [len(mask)],
        "total_lengths": [len(mask) + 2],
        "loss_masks": [torch.tensor(mask, dtype=torch.int)],
        "values": [torch.zeros(len(expected))],
        "rewards": [-1.0],
    }
    loss.compute_advantages_and_returns(args, batch)
    for key in ("advantages", "returns"):
        torch.testing.assert_close(batch[key][0], torch.tensor(expected))
