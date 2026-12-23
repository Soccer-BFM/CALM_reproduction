"""Check that deferred replay draws feed the same rows to the CALM optimizer."""

import pytest
import torch

from calm_isaaclab.algorithms.legacy import learning_module
from calm_isaaclab.algorithms.trainer import DeviceDataset, EncoderHistoryRollout


ReplayBuffer = learning_module("replay_buffer").ReplayBuffer


def test_deferred_replay_preserves_draws_across_ring_wrap():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        eager = ReplayBuffer(7, "cpu")
        torch.manual_seed(19)
        deferred = ReplayBuffer(7, "cpu")
        for offset in (0, 5, 10):
            data = torch.arange(5) + offset
            for buffer in (eager, deferred):
                buffer.store({"amp_obs": data[:, None], "enc_amp_obs": data[:, None] + 100})

            state = torch.random.get_rng_state()
            expected = eager.sample(6)
            expected_rng = torch.random.get_rng_state()
            torch.random.set_rng_state(state)
            actual = deferred.sample(6, deferred=True)
            assert torch.equal(torch.random.get_rng_state(), expected_rng)
            rows = torch.tensor([4, 0, 4, 5])
            for key in expected:
                torch.testing.assert_close(actual[key][rows], expected[key][rows])
            assert deferred._sample_head == eager._sample_head


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pinned_minibatches_keep_rows_and_ignore_unused_amp_samples(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for pinned host staging.")
    data = torch.arange(24).reshape(8, 3)
    ring = ReplayBuffer(8, "cpu")
    ring.store({"amp_obs": data + 100})
    draw = ring.sample(8, deferred=True)["amp_obs"]
    dataset = DeviceDataset(8, 4, False, False, device, 1, amp_minibatch_size=2, pin_host_samples=True)
    order = torch.tensor([7, 3, 4, 6, 5, 1, 0, 2])
    dataset._idx_buf.copy_(order)
    dataset.update_values_dict({"enc_amp_obs": data, "amp_obs_demo": draw})

    first = dataset[0]
    second = dataset[1]
    for start, minibatch in ((0, first), (4, second)):
        torch.testing.assert_close(minibatch["enc_amp_obs"].cpu(), data[order[start:start + 4]])
        torch.testing.assert_close(minibatch["amp_obs_demo"].cpu(), draw[order[start:start + 2]])


@pytest.mark.parametrize(("device", "reuse_outputs"), [("cpu", False), ("cuda", False), ("cuda", True)])
def test_encoder_history_preserves_rollout_and_minibatch_order(device, reuse_outputs):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for pinned host staging.")
    live = torch.arange(12, device=device, dtype=torch.float32).reshape(4, 3)
    history = EncoderHistoryRollout(3, live)
    frames = []
    for step, refreshed in enumerate(([], [1, 3], [1])):
        live[refreshed] += 100
        history.changed[refreshed] = True
        history.record(step, live)
        frames.append(live.clone())
    expected = torch.stack(frames, dim=1).flatten(0, 1)
    packed = history.batch()
    assert len(packed.data) == 7
    torch.testing.assert_close(packed[:], expected.cpu())

    dataset = DeviceDataset(12, 6, False, False, device, 1, amp_minibatch_size=2,
                            pin_host_samples=True, reuse_encoder_outputs=reuse_outputs)
    order = torch.tensor([11, 0, 5, 7, 1, 8, 9, 2, 10, 3, 4, 6])
    dataset._idx_buf.copy_(order)
    dataset.update_values_dict({"enc_amp_obs": packed, "enc_amp_obs_replay": packed})
    for index, rows in enumerate(order.split(6)):
        minibatch = dataset[index]
        torch.testing.assert_close(minibatch["enc_amp_obs"], expected[rows])
        torch.testing.assert_close(minibatch["enc_amp_obs_replay"], expected[rows[:2]])
        if reuse_outputs:
            count, indices = minibatch["enc_amp_obs_index"]
            unique_rows, expected_indices = packed.indices[rows].unique(return_inverse=True)
            assert count == len(unique_rows)
            torch.testing.assert_close(indices.cpu(), expected_indices)
        else:
            assert "enc_amp_obs_index" not in minibatch
