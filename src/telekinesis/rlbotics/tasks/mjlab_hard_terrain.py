"""Unitree G1 velocity tracking on hard terrain, with resets drawn from a pool of terrain patches.

mjlab's own rough-terrain task is solved by a policy that already walks, so it cannot show what a
reset sampler is worth. This task is built for that: 13 terrain types, stairs and slopes alongside
stepping stones, narrow beams, gaps and tilted plates, each at 10 difficulty levels whose upper end
is meant to be out of reach. The 130 (type, level) patches are the task's ``num_reset_configs``,
and every episode starts on one of them:

- with ``env.sampler`` set, the sampler picks it from how recent episodes on each patch ended, which
  is Success-Guided Sampling when the block names ``SuccessGuidedSampler``;
- without one, it is drawn uniformly, which is the baseline SGS is measured against.

Three ids are registered, one per configuration under ``configs/mjlab/``, differing only in how a
reset picks its patch: ``Rlbotics-Velocity-HardTerrain-Unitree-G1`` with SGS,
``Rlbotics-Velocity-HardTerrain-Uniform-Unitree-G1`` the same task run without a sampler, and
``Rlbotics-Velocity-HardTerrain-Curriculum-Unitree-G1`` under mjlab's own terrain-level curriculum.

An episode succeeds when the robot does not fall and ends at least ``success_distance`` from where it
spawned, half a patch by default, the same distance mjlab's curriculum promotes a robot for. Falling
over, or standing still on a patch it cannot cross, is a failure.

Registered when :mod:`telekinesis.rlbotics.envs.mjlab_env` is imported, so a configuration names the
task by id like any of mjlab's own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.tasks.registry import list_tasks, register_mjlab_task
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_rough_env_cfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.terrains.config import (
    discrete_obstacles,
    flat,
    hf_pyramid_slope,
    hf_pyramid_slope_inv,
    narrow_beams,
    nested_rings,
    open_stairs,
    pyramid_stairs,
    pyramid_stairs_inv,
    random_rough,
    random_stairs,
    stepping_stones,
    tilted_grid,
)
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from telekinesis.rlbotics.samplers import SuccessGuidedSampler

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

TASK_ID = "Rlbotics-Velocity-HardTerrain-Unitree-G1"
UNIFORM_TASK_ID = "Rlbotics-Velocity-HardTerrain-Uniform-Unitree-G1"
CURRICULUM_TASK_ID = "Rlbotics-Velocity-HardTerrain-Curriculum-Unitree-G1"

# Difficulty levels per terrain type, the rows of the terrain grid
NUM_LEVELS = 10


def hard_terrain_cfg() -> TerrainGeneratorCfg:
    """Return the terrain grid: one column per type, difficulty rising along the rows.

    Ranges are sized for a G1, whose leg is about 0.6 m, and run past what it can do at the top, so
    the pool holds trivial, learnable and impossible patches at once. That mix is what makes uniform
    sampling waste most of its episodes and what SGS is designed to avoid. Terrains with pits get a
    2 m spawn platform, so a robot never starts over a gap.

    mjlab's random box grid is left out: at about 1700 geoms it alone would double the terrain, and
    the raycast sensor builds its BVH over every geom in every world, which fails at 8192 worlds.

    Returns:
        The terrain generator configuration.
    """
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=NUM_LEVELS,
        curriculum=True,
        sub_terrains={
            "flat": flat(),
            "stairs_up": pyramid_stairs(step_height_range=(0.05, 0.30), step_width=0.30),
            "stairs_down": pyramid_stairs_inv(step_height_range=(0.05, 0.30), step_width=0.30),
            "slope_up": hf_pyramid_slope(slope_range=(0.1, 1.0)),
            "slope_down": hf_pyramid_slope_inv(slope_range=(0.1, 1.0)),
            "rough": random_rough(noise_range=(0.02, 0.16), scale_with_difficulty=True),
            "obstacles": discrete_obstacles(obstacle_height_range=(0.05, 0.40)),
            "random_stairs": random_stairs(step_height_range=(0.05, 0.35)),
            "open_stairs": open_stairs(
                step_height_range=(0.05, 0.30), step_width_range=(0.30, 0.60), platform_width=2.0
            ),
            "stepping_stones": stepping_stones(
                stone_size_range=(0.30, 1.00), stone_distance_range=(0.10, 0.60),
                platform_width=2.0,
            ),
            "narrow_beams": narrow_beams(beam_width_range=(0.12, 0.60), platform_width=2.0),
            "gaps": nested_rings(
                ring_width_range=(0.30, 0.90), gap_range=(0.05, 0.70), height_range=(0.10, 0.30),
                platform_width=2.0,
            ),
            "tilted_plates": tilted_grid(tilt_range_deg=30.0, height_range=0.30, platform_width=2.0),
        },
        add_lights=True,
    )


class sample_terrain_patch:
    """Curriculum term that records how an episode ended and picks the patch for the next one.

    It runs at the start of every reset, before the robot is placed, which is when mjlab calls its
    curriculum. It sets ``env.num_reset_configs`` when it is built, so
    :func:`~telekinesis.rlbotics.samplers.attach_sampler` can size a sampler for the pool, and reads
    ``env.reset_sampler`` on each reset. A configuration id is ``level * num_types + type``.

    Without a sampler it still keeps outcomes, in a uniform sampler of its own (``kappa=0``), so the
    success rates it logs mean the same thing in every run being compared. With ``resample=False`` it
    only keeps them, and leaves placement to another curriculum term that runs after it, which is how
    the curriculum baseline logs the same numbers.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv) -> None:
        """Size the pool from the terrain grid and publish it on the environment.

        Args:
            cfg: The term's configuration.
            env: The environment.
        """
        terrain = env.scene.terrain
        assert terrain is not None and terrain.terrain_origins is not None
        self.num_levels, self.num_types = terrain.terrain_origins.shape[:2]
        self.type_names = list(terrain.cfg.terrain_generator.sub_terrains)
        env.num_reset_configs = self.num_levels * self.num_types
        self.uniform = SuccessGuidedSampler(env.num_reset_configs, kappa=0.0, device=env.device)
        self.cfg_id = (terrain.terrain_levels * self.num_types + terrain.terrain_types).long()

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Nothing to clear: the outcomes belong to the patches, not to the environments."""

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | slice,
        success_distance: float | None = None,
        resample: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Score the episodes that just ended, then move their robots to newly drawn patches.

        Args:
            env: The environment.
            env_ids: Environments being reset.
            success_distance: Distance from spawn an episode must end beyond to succeed, in meters.
                Defaults to None, which is half a patch.
            resample: Whether to draw the next patch. False only records how the episode ended.
                Defaults to True.

        Returns:
            Scalars to log: the mean success rate over the patches tried so far, the share of
            patches solved at 80% or better, and the mean success rate of each terrain type.
        """
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        terrain = env.scene.terrain
        sampler = getattr(env, "reset_sampler", None) or self.uniform
        if not resample:
            # Another term places the robots, so the patch is wherever it put them last
            self.cfg_id = (terrain.terrain_levels * self.num_types + terrain.terrain_types).long()

        # The first reset happens before any step, so there is no episode to score
        if env.common_step_counter > 0 and len(env_ids) > 0:
            if success_distance is None:
                success_distance = terrain.cfg.terrain_generator.size[0] / 2
            robot = env.scene["robot"]
            walked = torch.norm(
                robot.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
            )
            success = ~env.reset_terminated[env_ids] & (walked > success_distance)
            sampler.update(self.cfg_id[env_ids], success)

        if not resample:
            return self._stats(sampler)
        new_ids = sampler.sample(len(env_ids))
        self.cfg_id[env_ids] = new_ids
        terrain.terrain_levels[env_ids] = new_ids // self.num_types
        terrain.terrain_types[env_ids] = new_ids % self.num_types
        terrain.env_origins[env_ids] = terrain.terrain_origins[
            terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
        ]
        return self._stats(sampler)

    def _stats(self, sampler: SuccessGuidedSampler) -> dict[str, torch.Tensor]:
        """Summarize the sampler's outcomes over the patches that have been tried.

        Args:
            sampler: The sampler holding the outcomes.

        Returns:
            The scalars :meth:`__call__` logs.
        """
        tried = sampler.count > 0
        rate = sampler.success_rate()
        stats = {
            "mean_success": rate[tried].mean() if tried.any() else rate.new_zeros(()),
            "solved_fraction": (rate >= 0.8).float().mean(),
            "tried_fraction": tried.float().mean(),
        }
        by_type = rate.view(self.num_levels, self.num_types)
        for index, name in enumerate(self.type_names):
            stats[f"success/{name}"] = by_type[:, index].mean()
        return stats


def hard_terrain_env_cfg(play: bool = False, sampled: bool = True) -> ManagerBasedRlEnvCfg:
    """Build the G1 hard-terrain configuration on top of mjlab's rough-terrain one.

    Args:
        play: Whether to build the evaluation variant, which places robots on random patches and
            drops the curriculum, as mjlab's own play variant does. Defaults to False.
        sampled: Whether resets draw from the patch pool. False keeps mjlab's terrain-level
            curriculum on the same terrain. Defaults to True.

    Returns:
        The environment configuration.
    """
    cfg = unitree_g1_rough_env_cfg(play=play)
    terrain = hard_terrain_cfg()
    if play:
        # Same pool, placed at random, as mjlab's play variant does for its own terrain
        terrain.curriculum = False
        terrain.num_cols = 5
        terrain.num_rows = 5
        terrain.border_width = 10.0
    cfg.scene.terrain.terrain_generator = terrain
    # MuJoCo Warp allocates EPA scratch for every contact slot of every world, sized by the iteration
    # cap: about 64 KB a slot at the rough task's 500, so 18 GB at 4096 envs and more than a 32 GB
    # GPU holds at 8192. At 100 it is about 13 KB, which is what lets this task run at mega-scale,
    # the regime SGS is for. nconmax stays at the rough task's 70: the pool is shared across worlds
    cfg.sim.mujoco.ccd_iterations = 100

    if not play:
        # Under the same key as mjlab's term so both runs log under one name. The curriculum
        # baseline keeps mjlab's term for placement, and this one runs first to score the episode
        # on the patch it was on before mjlab moves the robot.
        patches = CurriculumTermCfg(
            func=sample_terrain_patch, params={"success_distance": None, "resample": sampled}
        )
        if sampled:
            cfg.curriculum["terrain_levels"] = patches
        else:
            cfg.curriculum = {"patches": patches, **cfg.curriculum}
    return cfg


def register() -> None:
    """Register the hard-terrain tasks with mjlab, once.

    The SGS and uniform ids build the same task: which one a run gets is its ``env.sampler`` block.
    They are registered apart so each configuration file is named after the task it trains.
    """
    if TASK_ID in list_tasks():
        return
    for task_id, sampled in ((TASK_ID, True), (UNIFORM_TASK_ID, True), (CURRICULUM_TASK_ID, False)):
        register_mjlab_task(
            task_id=task_id,
            env_cfg=hard_terrain_env_cfg(sampled=sampled),
            play_env_cfg=hard_terrain_env_cfg(play=True, sampled=sampled),
            rl_cfg=unitree_g1_ppo_runner_cfg(),
            runner_cls=VelocityOnPolicyRunner,
        )


register()
