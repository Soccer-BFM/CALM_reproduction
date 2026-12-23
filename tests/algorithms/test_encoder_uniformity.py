"""Keep the logged encoder metric equivalent when latents repeat in a rollout."""

import pytest
import torch

from calm_isaaclab.algorithms.trainer import CalmTrainer


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_uniformity_counts_duplicate_and_distinct_rows(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required to check the training device.")
    # The first two latents share a leading component but denote different skills.
    latents = torch.tensor([[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, -1, 0]], device=device, dtype=torch.float32)
    for indices in ([0, 1, 2, 3], [2, 1, 1, 2, 0, 1, 0, 3], [2, 2, 2, 2]):
        rows = latents[indices]
        distance = (rows[:, None] - rows[None, :]).square().sum(dim=-1)
        off_diagonal = ~torch.eye(len(rows), device=device, dtype=torch.bool)
        expected = torch.exp(-2.0 * distance[off_diagonal]).mean().log()
        actual = CalmTrainer._diagnostic_encoder_uniformity(None, rows)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
