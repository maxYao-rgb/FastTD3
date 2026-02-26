# AGENTS.md

## Cursor Cloud specific instructions

### Project overview

FastTD3 is a Python RL research package (reinforcement learning with TD3 algorithm) for humanoid robot control. It is a single Python package (`fast_td3/`), not a web app or microservice. There is no database, no web server, and no Docker dependency. See `README.md` for full details.

### Python version

The project requires **Python 3.10**. The VM has Python 3.10 installed via deadsnakes PPA at `/usr/bin/python3.10`. The virtual environment lives at `/workspace/.venv`.

### Activating the environment

```bash
source /workspace/.venv/bin/activate
```

### GPU caveat

The cloud VM has no NVIDIA GPU. All three simulation backends (HumanoidBench, MuJoCo Playground, IsaacLab) are designed for CUDA GPUs. To run training on CPU, pass `--no_cuda --no_compile` flags. Only the HumanoidBench environment is installed in the venv; the other two require separate conda environments and additional dependencies (see `README.md`).

### Running the training script (CPU, no wandb)

```bash
cd /workspace/fast_td3
python train.py --env_name h1hand-stand-v0 --no_cuda --no_use_wandb --no_compile --num_envs 1 --batch_size 32 --buffer_size 100 --total_timesteps 20 --learning_starts 5 --seed 1
```

### Lint

```bash
black --check fast_td3/ tests/
ruff check fast_td3/ tests/
```

### Unit tests

```bash
python -m pytest tests/ -v
```

39 tests covering Actor, Critic, ReplayBuffer, EmpiricalNormalization, and an integration training loop on CPU.

### Key gotchas

- `humanoid-bench` pins `torch==2.3.1` but the project needs `torch==2.6.0`. After installing humanoid-bench, reinstall PyTorch 2.6.0 (CPU: `--index-url https://download.pytorch.org/whl/cpu`, GPU: `--index-url https://download.pytorch.org/whl/cu124`).
- The `train.py` script uses relative imports (`from fast_td3_utils import ...`) so it must be run from within the `fast_td3/` directory (i.e., `cd fast_td3 && python train.py ...`).
- Boolean flags use tyro CLI convention: prefix with `no_` to disable (e.g., `--no_cuda`, `--no_use_wandb`, `--no_compile`).
- `MUJOCO_GL=egl` is set automatically by `train.py` on Linux. For headless rendering, ensure `libosmesa6` and `libglfw3` are installed.
- No automated test suite exists in this repository. Verification is done by running the training script and checking that it completes without errors.
