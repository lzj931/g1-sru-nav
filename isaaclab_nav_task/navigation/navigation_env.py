# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Custom navigation environment with observation delay support."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.envs import ManagerBasedRLEnv

from isaaclab_nav_task.navigation.mdp.delay_manager import ObservationDelayManager

if TYPE_CHECKING:
    from isaaclab_nav_task.navigation.navigation_env_cfg import NavigationEnvCfg


class NavigationEnv(ManagerBasedRLEnv):
    """Navigation environment with observation delay manager.

    This environment extends the base ManagerBasedRLEnv to add support for
    simulating sensor delays. The delay_manager is created before managers
    are loaded, ensuring observations can access it during initialization.
    """

    cfg: NavigationEnvCfg

    def load_managers(self):
        """Load managers with delay manager initialization.

        The delay_manager is created before other managers are loaded,
        ensuring observations can access it during initialization.
        """
        # Create the delay manager before loading other managers
        # At this point, self.num_envs and self.device are available via scene
        self.delay_manager = ObservationDelayManager(
            cfg=self.cfg.delay_cfg,
            num_envs=self.num_envs,
            device=self.device,
        )

        # Now load all other managers
        super().load_managers()

    def _reset_idx(self, env_ids: Sequence[int]):
        """Reset and append termination-ratio metrics to the episode log.

        The termination manager already logs ``Episode_Termination/<term>`` as the fraction of
        episodes ending via each term (a snapshot over all envs). Here we additionally log
        ``Episode_Termination_Ratio/<term>_over_total`` for every term: its proportion divided
        by the sum over all terms, i.e. the share of that termination type among all
        terminations (naturally in [0, 1]). The RSL-RL runner averages these per-step values
        over the rollout into one per-iteration scalar.
        """
        diagnostics = None
        if getattr(self.cfg, "navigation_failure_diagnostics", False):
            from .mdp.navigation.failure_diagnostics import collect_completed
            diagnostics = collect_completed(self, env_ids)
        super()._reset_idx(env_ids)
        if diagnostics is not None:
            if getattr(self.cfg, "navigation_clean_metrics", False):
                from .mdp.navigation.failure_diagnostics import concise_environment_metrics
                self.extras["log"] = concise_environment_metrics(self.extras.get("log", {}))
            self.extras.setdefault("log", {}).update(diagnostics)
        if getattr(self.cfg, "navigation_clean_metrics", False):
            return

        log = self.extras.get("log")
        if not log:
            return

        prefix = "Episode_Termination/"
        term_keys = [k for k in log if k.startswith(prefix)]
        total = sum(log[k] for k in term_keys)
        if not term_keys:
            return

        denom = max(total, 1e-4)
        for key in term_keys:
            term = key[len(prefix):]
            log[f"Episode_Termination_Ratio/{term}_over_total"] = log[key] / denom

    def close(self):
        try:
            statistics = getattr(self, "_navigation_episode_statistics", None)
            if statistics is not None:
                statistics.export(getattr(self.cfg, "log_dir", None), force=True)
        finally:
            super().close()
