"""Integration test: short training loop on CPU without any simulation environment."""

import torch
import torch.nn.functional as F
import torch.optim as optim
from tensordict import TensorDict, from_module

from fast_td3.fast_td3 import Actor, Critic
from fast_td3.fast_td3_utils import EmpiricalNormalization, SimpleReplayBuffer


def test_training_loop_cpu():
    """Verify the core training loop (without env) runs without errors on CPU."""
    n_obs, n_act, num_envs = 8, 3, 4
    device = "cpu"

    actor = Actor(
        n_obs=n_obs,
        n_act=n_act,
        num_envs=num_envs,
        device=device,
        init_scale=0.01,
        hidden_dim=32,
    )
    actor_detach = Actor(
        n_obs=n_obs,
        n_act=n_act,
        num_envs=num_envs,
        device=device,
        init_scale=0.01,
        hidden_dim=32,
    )
    from_module(actor).data.to_module(actor_detach)

    critic = Critic(
        n_obs=n_obs,
        n_act=n_act,
        num_atoms=21,
        v_min=-5.0,
        v_max=5.0,
        hidden_dim=32,
        device=device,
    )
    critic_target = Critic(
        n_obs=n_obs,
        n_act=n_act,
        num_atoms=21,
        v_min=-5.0,
        v_max=5.0,
        hidden_dim=32,
        device=device,
    )
    critic_target.load_state_dict(critic.state_dict())

    obs_norm = EmpiricalNormalization(shape=n_obs, device=device)

    q_opt = optim.AdamW(critic.parameters(), lr=3e-4)
    actor_opt = optim.AdamW(actor.parameters(), lr=3e-4)

    rb = SimpleReplayBuffer(
        n_env=num_envs,
        buffer_size=50,
        n_obs=n_obs,
        n_act=n_act,
        n_critic_obs=n_obs,
        device=device,
    )

    for step in range(20):
        obs = torch.randn(num_envs, n_obs)
        actions = actor_detach.explore(obs)
        next_obs = torch.randn(num_envs, n_obs)
        rewards = torch.randn(num_envs)
        dones = torch.zeros(num_envs, dtype=torch.long)
        truncations = torch.zeros(num_envs, dtype=torch.long)

        transition = TensorDict(
            {
                "observations": obs,
                "actions": actions.detach(),
                "next": {
                    "observations": next_obs,
                    "rewards": rewards,
                    "dones": dones,
                    "truncations": truncations,
                },
            },
            batch_size=(num_envs,),
        )
        rb.extend(transition)

        if step < 5:
            continue

        data = rb.sample(batch_size=4)
        observations = obs_norm(data["observations"])
        next_observations = obs_norm(data["next"]["observations"])
        act = data["actions"]
        rew = data["next"]["rewards"]
        d = data["next"]["dones"].bool()
        tr = data["next"]["truncations"].bool()
        bootstrap = (tr | ~d).float()

        noise = torch.randn_like(act).mul(0.001).clamp(-0.5, 0.5)
        next_act = (actor(next_observations) + noise).clamp(-1.0, 1.0)

        with torch.no_grad():
            q1_proj, q2_proj = critic_target.projection(
                next_observations, next_act, rew, bootstrap, 0.99
            )

        q1, q2 = critic(observations, act)
        loss = -torch.sum(q1_proj * F.log_softmax(q1, dim=1), dim=1).mean()
        loss += -torch.sum(q2_proj * F.log_softmax(q2, dim=1), dim=1).mean()

        q_opt.zero_grad()
        loss.backward()
        q_opt.step()

        if step % 2 == 0:
            q1_a, _ = critic(observations, actor(observations))
            actor_loss = -critic.get_value(F.softmax(q1_a, dim=1)).mean()
            actor_opt.zero_grad()
            actor_loss.backward()
            actor_opt.step()

        for p, tp in zip(critic.parameters(), critic_target.parameters()):
            tp.data.copy_(0.1 * p.data + 0.9 * tp.data)

    assert True, "Training loop completed without errors"
