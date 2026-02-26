import pytest
import torch
from tensordict import TensorDict

from fast_td3.fast_td3_utils import SimpleReplayBuffer


class TestSimpleReplayBuffer:
    def _make_transition(self, n_env, n_obs, n_act, device="cpu"):
        return TensorDict(
            {
                "observations": torch.randn(n_env, n_obs),
                "actions": torch.randn(n_env, n_act),
                "next": {
                    "observations": torch.randn(n_env, n_obs),
                    "rewards": torch.randn(n_env),
                    "dones": torch.zeros(n_env, dtype=torch.long),
                    "truncations": torch.zeros(n_env, dtype=torch.long),
                },
            },
            batch_size=(n_env,),
            device=device,
        )

    @pytest.fixture
    def buffer(self):
        return SimpleReplayBuffer(
            n_env=4, buffer_size=100, n_obs=10, n_act=3, n_critic_obs=10, device="cpu"
        )

    def test_extend_increments_pointer(self, buffer):
        assert buffer.ptr == 0
        transition = self._make_transition(4, 10, 3)
        buffer.extend(transition)
        assert buffer.ptr == 1

    def test_extend_stores_data(self, buffer):
        transition = self._make_transition(4, 10, 3)
        buffer.extend(transition)
        assert torch.allclose(buffer.observations[:, 0], transition["observations"])
        assert torch.allclose(buffer.actions[:, 0], transition["actions"])
        assert torch.allclose(buffer.rewards[:, 0], transition["next"]["rewards"])

    def test_sample_returns_correct_shapes(self, buffer):
        for _ in range(10):
            buffer.extend(self._make_transition(4, 10, 3))
        data = buffer.sample(batch_size=5)
        assert data["observations"].shape == (4 * 5, 10)
        assert data["actions"].shape == (4 * 5, 3)
        assert data["next"]["rewards"].shape == (4 * 5,)
        assert data["next"]["dones"].shape == (4 * 5,)
        assert data["next"]["observations"].shape == (4 * 5, 10)

    def test_circular_buffer_wraps(self):
        buf = SimpleReplayBuffer(
            n_env=2, buffer_size=5, n_obs=4, n_act=2, n_critic_obs=4, device="cpu"
        )
        for i in range(8):
            t = self._make_transition(2, 4, 2)
            buf.extend(t)
        assert buf.ptr == 8
        data = buf.sample(batch_size=3)
        assert data["observations"].shape == (2 * 3, 4)

    def test_sample_after_single_extend(self):
        buf = SimpleReplayBuffer(
            n_env=2, buffer_size=10, n_obs=4, n_act=2, n_critic_obs=4, device="cpu"
        )
        buf.extend(self._make_transition(2, 4, 2))
        data = buf.sample(batch_size=1)
        assert data["observations"].shape == (2, 4)


class TestSimpleReplayBufferNStep:
    def _make_transition(self, n_env, n_obs, n_act):
        return TensorDict(
            {
                "observations": torch.randn(n_env, n_obs),
                "actions": torch.randn(n_env, n_act),
                "next": {
                    "observations": torch.randn(n_env, n_obs),
                    "rewards": torch.ones(n_env),
                    "dones": torch.zeros(n_env, dtype=torch.long),
                    "truncations": torch.zeros(n_env, dtype=torch.long),
                },
            },
            batch_size=(n_env,),
        )

    def test_nstep_sample_shapes(self):
        buf = SimpleReplayBuffer(
            n_env=2,
            buffer_size=50,
            n_obs=4,
            n_act=2,
            n_critic_obs=4,
            n_steps=3,
            gamma=0.99,
            device="cpu",
        )
        for _ in range(20):
            buf.extend(self._make_transition(2, 4, 2))
        data = buf.sample(batch_size=5)
        assert data["observations"].shape == (2 * 5, 4)
        assert data["next"]["rewards"].shape == (2 * 5,)

    def test_nstep_rewards_discounted(self):
        buf = SimpleReplayBuffer(
            n_env=1,
            buffer_size=50,
            n_obs=2,
            n_act=1,
            n_critic_obs=2,
            n_steps=3,
            gamma=0.5,
            device="cpu",
        )
        for _ in range(20):
            buf.extend(self._make_transition(1, 2, 1))
        data = buf.sample(batch_size=10)
        expected_sum = 1.0 + 0.5 * 1.0 + 0.25 * 1.0
        assert (data["next"]["rewards"] <= expected_sum + 0.01).all()


class TestSimpleReplayBufferAsymmetric:
    def test_asymmetric_obs_storage(self):
        buf = SimpleReplayBuffer(
            n_env=2,
            buffer_size=10,
            n_obs=4,
            n_act=2,
            n_critic_obs=8,
            asymmetric_obs=True,
            device="cpu",
        )
        t = TensorDict(
            {
                "observations": torch.randn(2, 4),
                "actions": torch.randn(2, 2),
                "critic_observations": torch.randn(2, 8),
                "next": {
                    "observations": torch.randn(2, 4),
                    "critic_observations": torch.randn(2, 8),
                    "rewards": torch.randn(2),
                    "dones": torch.zeros(2, dtype=torch.long),
                    "truncations": torch.zeros(2, dtype=torch.long),
                },
            },
            batch_size=(2,),
        )
        buf.extend(t)
        data = buf.sample(batch_size=1)
        assert "critic_observations" in data
        assert data["critic_observations"].shape == (2, 8)
