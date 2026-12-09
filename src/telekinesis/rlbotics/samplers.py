"""Reset samplers: which task configuration an environment starts its next episode from.

A task with a fixed pool of configurations (start states, goals, terrain patches) can hand the
choice of the next one to a sampler instead of drawing it uniformly. The task opts in with two
things, and the library supplies the rest:

- an attribute ``num_reset_configs``, the size of its pool, and
- a reset event that, for the environments being reset, reports how their episodes ended and asks
  the sampler for their next configuration::

      sampler = getattr(env, "reset_sampler", None)
      if sampler is None:
          cfg_id[env_ids] = torch.randint(num_reset_configs, (len(env_ids),), device=env.device)
      else:
          sampler.update(cfg_id[env_ids], success[env_ids])
          cfg_id[env_ids] = sampler.sample(len(env_ids))

An adapter builds the sampler the configuration's optional ``env.sampler`` block names, with
:func:`attach_sampler`, and sets it as the task's ``reset_sampler`` before the first reset.

Attributes:
    SAMPLERS: Sampler classes that ``env.sampler.class_name`` can name.
"""

from __future__ import annotations

import torch

from telekinesis.rlbotics.utils import resolve_callable


class SuccessGuidedSampler:
    """Success-Guided Sampling (SGS), from "A Balanced Data Diet" (arXiv 2610.12465).

    Keeps the last ``history`` episode outcomes of every configuration and samples configurations
    whose success rate is near ``target``, the frontier of what the policy can do. With success rate
    :math:`p_i`, configuration :math:`i` is drawn with probability

    .. math::

        w_i = (p_i + \\epsilon)^{\\kappa t} (1 - p_i + \\epsilon)^{\\kappa (1 - t)}, \\qquad
        P(i) = \\operatorname{softmax}_i\\left(\\log(w_i + \\epsilon) / T\\right)

    A configuration with no outcomes yet counts as failing, so sampling starts uniform and stays so
    until something succeeds. The paper's settings are ``target=0.5, kappa=1, eps=1e-4,
    temperature=2`` for manipulation and ``target=0.66, kappa=5, eps=1e-8, temperature=2`` for
    locomotion, both with ``history=100``.
    """

    def __init__(
        self,
        num_configs: int,
        history: int = 100,
        target: float = 0.5,
        kappa: float = 1.0,
        eps: float = 1e-4,
        temperature: float = 2.0,
        device: torch.device | str = "cpu",
    ) -> None:
        """Create the sampler with no outcomes recorded.

        Args:
            num_configs: Number of configurations in the task's pool.
            history: Outcomes kept per configuration. Defaults to 100.
            target: Success rate the sampling weight peaks at, in [0, 1]. Defaults to 0.5.
            kappa: Concentration of the weight around ``target``; 0 samples uniformly. Defaults to
                1.0.
            eps: Floor that keeps the weight of a configuration at 0% or 100% above zero. Defaults
                to 1e-4.
            temperature: Softmax temperature. Below 1 the sampler tends to collapse onto a few
                configurations. Defaults to 2.0.
            device: Device the outcomes live on, which should be the task's. Defaults to "cpu".

        Raises:
            ValueError: If a value is out of range.
        """
        if num_configs < 1 or history < 1:
            raise ValueError(
                f"num_configs and history must be positive, got {num_configs} and {history}."
            )
        if not 0.0 <= target <= 1.0:
            raise ValueError(f"target is a success rate and must be in [0, 1], got {target}.")
        if kappa < 0 or eps <= 0 or temperature <= 0:
            raise ValueError(
                f"kappa must be >= 0 and eps and temperature > 0, got {kappa}, {eps} and "
                f"{temperature}."
            )

        self.history = history
        self.target = target
        self.kappa = kappa
        self.eps = eps
        self.temperature = temperature
        self.outcomes = torch.zeros(num_configs, history, dtype=torch.bool, device=device)
        self.count = torch.zeros(num_configs, dtype=torch.long, device=device)

    def update(self, config_ids: torch.Tensor, success: torch.Tensor) -> None:
        """Record how episodes on the given configurations ended.

        Args:
            config_ids: Configuration each finished episode ran, of shape (n,).
            success: Whether each one succeeded, of shape (n,).
        """
        # shortcut: a configuration listed twice in one call keeps one outcome; fine while the pool
        # is much larger than the resets per step, record them one by one if it is not
        self.outcomes[config_ids, self.count[config_ids] % self.history] = success.bool()
        self.count[config_ids] += 1

    def success_rate(self) -> torch.Tensor:
        """Return each configuration's recent success rate, of shape (num_configs,)."""
        return self.outcomes.sum(1) / self.count.clamp(1, self.history)

    def probs(self) -> torch.Tensor:
        """Return the probability of drawing each configuration, of shape (num_configs,)."""
        p, k, t, e = self.success_rate(), self.kappa, self.target, self.eps
        w = (p + e) ** (k * t) * (1 - p + e) ** (k * (1 - t))
        return torch.softmax(torch.log(w + e) / self.temperature, 0)

    def sample(self, n: int) -> torch.Tensor:
        """Draw the configurations of the next ``n`` episodes, with replacement.

        Args:
            n: Number of configurations to draw.

        Returns:
            Configuration ids, of shape (n,).
        """
        return torch.multinomial(self.probs(), n, replacement=True)


def attach_sampler(task, sampler_cfg: dict | None, device: torch.device | str) -> None:
    """Build the sampler a configuration's ``env.sampler`` block names and give it to the task.

    Args:
        task: The simulator's task, which sets ``num_reset_configs`` if it supports a sampler.
        sampler_cfg: The ``env.sampler`` block: ``class_name`` and the sampler's keyword arguments.
            None leaves the task to its own reset sampling.
        device: Device the task lives on.

    Raises:
        ValueError: If a sampler is configured but the task has no pool to sample from, or
            ``class_name`` is missing.
    """
    if sampler_cfg is None:
        return
    num_configs = getattr(task, "num_reset_configs", None)
    if num_configs is None:
        raise ValueError(
            f"env.sampler is set, but {type(task).__name__} has no num_reset_configs, so it has no "
            "pool of configurations to sample from. Remove env.sampler or use a task that "
            "supports it."
        )
    kwargs = dict(sampler_cfg)
    name = kwargs.pop("class_name", None)
    if name is None:
        raise ValueError(f"env.sampler needs a class_name, one of {list(SAMPLERS)}.")
    # A class passed directly is used as-is, a registered name is looked up, and anything else is an
    # import path to a custom class with the same constructor
    sampler_class = name if callable(name) else SAMPLERS.get(name) or resolve_callable(name)
    task.reset_sampler = sampler_class(num_configs=num_configs, device=device, **kwargs)


# Sampler classes that env.sampler.class_name can name
SAMPLERS = {
    "SuccessGuidedSampler": SuccessGuidedSampler,
}
