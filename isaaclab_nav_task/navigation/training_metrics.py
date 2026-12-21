"""Small logging adapter for navigation; the PPO implementation stays upstream."""
import torch
from rsl_rl.runners import OnPolicyRunner

SCALARS = {"Train/mean_reward", "Train/mean_episode_length", "Loss/value_function", "Loss/kl", "Loss/risk_bce",
           "Loss/learning_rate", "Policy/mean_noise_std", "Perf/total_fps"}
PREFIXES = ("Outcome/", "Failure/", "Navigation/", "Diagnostics/")


def keep_scalar(tag):
    return tag in SCALARS or tag.startswith(PREFIXES)


class _ConciseWriter:
    def __init__(self, writer):
        self.writer = writer

    def __getattr__(self, name):
        return getattr(self.writer, name)

    def add_scalar(self, tag, *args, **kwargs):
        if keep_scalar(tag):
            return self.writer.add_scalar(tag, *args, **kwargs)


class NavigationOnPolicyRunner(OnPolicyRunner):
    def _prepare_logging_writer(self):
        super()._prepare_logging_writer()
        if self.writer is not None and not isinstance(self.writer, _ConciseWriter):
            self.writer = _ConciseWriter(self.writer)

    def log(self, locs, *args, **kwargs):
        # Keep the terminal short; detailed diagnostics still go to TensorBoard.
        concise = dict(locs)
        concise["loss_dict"] = {key: value for key, value in locs["loss_dict"].items()
                                if key in ("value_function", "kl", "risk_bce")}
        for key in ("risk_contact_score", "risk_clear_score", "risk_adjustment_l2"):
            if key in locs["loss_dict"]:
                self.writer.add_scalar("Diagnostics/" + key, locs["loss_dict"][key], locs["it"])
        infos = [{key: value for key, value in info.items() if keep_scalar(key)}
                 for info in locs["ep_infos"]]
        terminal = {"Navigation/path_cross_track_m", *("Outcome/" + name for name in
                    ("success", "collision", "unsafe_arrival", "timeout", "fall", "out_of_bounds", "other"))}
        means = {}
        for key in sorted({key for info in infos for key in info} - terminal):
            values = [torch.as_tensor(info[key], device=self.device).float().reshape(-1)
                      for info in infos if key in info]
            means[key] = torch.cat(values).mean()
            self.writer.add_scalar(key, means[key], locs["it"])
        concise["ep_infos"] = [{key: value for key, value in info.items() if key in terminal} for info in infos]
        result = super().log(concise, *args, **kwargs)
        labels = []
        for prefix, label in (("Failure/reason/", "first violation"), ("Failure/obstacle/", "obstacle"),
                              ("Failure/contact/", "force contact")):
            candidates = [(key.removeprefix(prefix), float(value)) for key, value in means.items()
                          if key.startswith(prefix)]
            if candidates:
                name, value = max(candidates, key=lambda pair: pair[1])
                if value > 0:
                    labels.append(f"{label}={name} {100 * value:.1f}%")
        if labels:
            print("Failure diagnostics (share of failed episodes): " + "; ".join(labels))
        if "Diagnostics/arm_upper_contact_rate_all" in means:
            rate = float(means["Diagnostics/arm_upper_contact_rate_all"])
            detail = [f"upper contact {100 * rate:.1f}% of completed episodes"]
            for key, label, unit in (("arm_pre_vx_mps", "pre-contact vx", "m/s"),
                                     ("arm_pre_abs_wz_radps", "|wz|", "rad/s")):
                if "Diagnostics/" + key in means:
                    detail.append(f"{label} {float(means['Diagnostics/' + key]):.2f} {unit}")
            print("Arm diagnostics: " + "; ".join(detail))
        return result


class GuidedNavigationRunner(NavigationOnPolicyRunner):
    """Choose the guided SRU only for runs with the explicit 5194-D contract."""

    def _construct_algorithm(self, obs):
        from scripts.guided_policy import GuidedActorCriticSRU, GuidedPPO

        policy_cfg, alg_cfg = self.policy_cfg.copy(), self.alg_cfg.copy()
        if (policy_cfg.pop("class_name") != "ActorCriticSRU" or alg_cfg.pop("class_name") != "PPO"
                or self.is_distributed or alg_cfg.get("rnd_cfg") or alg_cfg.get("symmetry_cfg")):
            raise ValueError("Guided G1 navigation requires the single-GPU SRU PPO configuration.")
        base = self.env.unwrapped
        if abs(base.step_dt - 0.2) > 1e-6:
            raise ValueError("The guided contact prediction horizons require a 5 Hz navigation step.")
        self.is_mdpo = False
        policy = GuidedActorCriticSRU(obs, self.cfg["obs_groups"], self.env.num_actions, **policy_cfg).to(self.device)
        policy.actor.auxiliary_only = getattr(getattr(base, 'cfg', None), 'arm_sweep_enabled', False)
        alg = GuidedPPO(policy, device=self.device, base_env=base, **alg_cfg)
        alg.init_storage("rl", self.env.num_envs, self.num_steps_per_env, obs, [self.env.num_actions])
        return alg
