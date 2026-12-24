"""Run a saved HORA policy without constructing a trainer or log writers."""

import torch

from hora.algo.models.models import ActorCritic
from hora.algo.models.running_mean_std import RunningMeanStd


def load_policy(cfg, env):
    device = cfg.rl_device
    ppo = cfg.train.ppo
    model = ActorCritic({
        "actor_units": cfg.train.network.mlp.units,
        "priv_mlp_units": cfg.train.network.priv_mlp.units,
        "actions_num": env.action_space.shape[0],
        "input_shape": env.observation_space.shape,
        "priv_info": ppo.priv_info,
        "proprio_adapt": ppo.proprio_adapt,
        "priv_info_dim": ppo.priv_info_dim,
    }).to(device)
    obs_normalizer = RunningMeanStd(env.observation_space.shape).to(device)
    checkpoint = torch.load(cfg.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    obs_normalizer.load_state_dict(checkpoint["running_mean_std"])
    model.eval()
    obs_normalizer.eval()
    history_normalizer = None
    if ppo.proprio_adapt:
        history_normalizer = RunningMeanStd((env.prop_hist_len, 32)).to(device)
        history_normalizer.load_state_dict(checkpoint["sa_mean_std"])
        history_normalizer.eval()

    def policy(obs):
        inputs = {"obs": obs_normalizer(obs["obs"])}
        if history_normalizer is None:
            inputs["priv_info"] = obs["priv_info"]
        else:
            inputs["proprio_hist"] = history_normalizer(obs["proprio_hist"].detach())
        return model.act_inference(inputs).clamp(-1, 1)

    return policy
