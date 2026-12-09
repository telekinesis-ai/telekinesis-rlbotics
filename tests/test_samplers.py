"""Tests for reset samplers."""

from types import SimpleNamespace

import pytest
import torch

from telekinesis.rlbotics.samplers import SuccessGuidedSampler, attach_sampler


class TestSuccessGuidedSampler:
    """Test Success-Guided Sampling."""

    def test_starts_uniform(self):
        """Test that with no outcomes every configuration is equally likely."""
        probs = SuccessGuidedSampler(num_configs=4).probs()

        assert torch.allclose(probs, torch.full((4,), 0.25))

    def test_prefers_configurations_near_the_target(self):
        """Test that a configuration at the target outweighs one always or never solved."""
        sampler = SuccessGuidedSampler(num_configs=3, history=4, target=0.5)
        ids = torch.tensor([0, 1, 2])
        for success in ([True, True, False], [True, False, False]) * 2:
            sampler.update(ids, torch.tensor(success))

        probs = sampler.probs()

        assert torch.allclose(sampler.success_rate(), torch.tensor([1.0, 0.5, 0.0]))
        assert probs[1] > probs[0] and probs[1] > probs[2]

    def test_history_keeps_only_the_latest_outcomes(self):
        """Test that the ring buffer forgets outcomes older than its history."""
        sampler = SuccessGuidedSampler(num_configs=1, history=2)
        for success in (False, False, True, True):
            sampler.update(torch.tensor([0]), torch.tensor([success]))

        assert sampler.success_rate().item() == 1.0

    def test_sample_draws_valid_ids(self):
        """Test that samples are configuration ids of the requested count."""
        ids = SuccessGuidedSampler(num_configs=5).sample(100)

        assert ids.shape == (100,)
        assert ids.min() >= 0 and ids.max() < 5

    @pytest.mark.parametrize(
        "kwargs", [{"target": 1.5}, {"temperature": 0.0}, {"eps": 0.0}, {"history": 0}]
    )
    def test_rejects_invalid_values(self, kwargs):
        """Test that out-of-range settings fail at construction."""
        with pytest.raises(ValueError):
            SuccessGuidedSampler(num_configs=4, **kwargs)


class TestAttachSampler:
    """Test building a sampler from a configuration's env.sampler block."""

    def test_none_leaves_the_task_alone(self):
        """Test that no env.sampler attaches nothing."""
        task = SimpleNamespace(num_reset_configs=8)
        attach_sampler(task, None, "cpu")

        assert not hasattr(task, "reset_sampler")

    def test_builds_the_named_sampler_for_the_tasks_pool(self):
        """Test that the class is looked up by name and sized by the task."""
        task = SimpleNamespace(num_reset_configs=8)
        attach_sampler(task, {"class_name": "SuccessGuidedSampler", "target": 0.66}, "cpu")

        assert isinstance(task.reset_sampler, SuccessGuidedSampler)
        assert task.reset_sampler.outcomes.shape == (8, 100)
        assert task.reset_sampler.target == 0.66

    def test_a_task_without_a_pool_is_rejected(self):
        """Test that a sampler set for a stock task fails instead of doing nothing."""
        with pytest.raises(ValueError, match="num_reset_configs"):
            attach_sampler(SimpleNamespace(), {"class_name": "SuccessGuidedSampler"}, "cpu")

    def test_class_name_is_required(self):
        """Test that a block without class_name names the choices."""
        with pytest.raises(ValueError, match="class_name"):
            attach_sampler(SimpleNamespace(num_reset_configs=8), {"target": 0.5}, "cpu")
