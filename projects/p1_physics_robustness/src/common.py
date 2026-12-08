"""P1 공통 도구: 설정 파일 읽기, 환경 만들기, 저장 경로."""
import tempfile
from pathlib import Path

import gymnasium as gym
import gymnasium.envs.mujoco as gym_mujoco
import yaml
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from torch import nn

from physics import PhysicsRandomization

P1_DIR = Path(__file__).resolve().parents[1]      # projects/p1_physics_robustness
ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh}
M1_CONFIGS = ["configs/m1_sb3_default.yaml", "configs/m1_zoo.yaml"]


def load_config(path):
    """설정 파일(YAML)을 읽는다. 상대 경로는 지금 폴더에 없으면 P1 폴더 기준으로 찾는다."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = P1_DIR / path
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_dir(cfg, seed, runs_root=None):
    """학습 결과(모델, 정규화 통계, 평가 기록) 폴더: runs/<설정 이름>/seed_<시드>/ (커밋하지 않음)"""
    d = Path(runs_root or P1_DIR / "runs") / cfg["name"] / f"seed_{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ppo_kwargs(cfg):
    """설정 파일의 ppo 항목을 PPO(...)에 넘길 인자로 바꾼다. 활성화 함수 이름은 클래스로 바꾼다."""
    kwargs = dict(cfg.get("ppo") or {})
    policy_kwargs = dict(kwargs.pop("policy_kwargs", None) or {})
    if "activation_fn" in policy_kwargs:
        policy_kwargs["activation_fn"] = ACTIVATIONS[policy_kwargs["activation_fn"]]
    if policy_kwargs:
        kwargs["policy_kwargs"] = policy_kwargs
    return kwargs


def wide_floor_xml():
    """GIF용 HalfCheetah 모델 파일: 바닥이 그려지는 범위만 40m → 1000m로 넓힌다.

    원래 모델은 바닥을 원점에서 40m까지만 그려서, 빨리 달리는 정책은 몇 초 만에 화면에서 바닥이 사라진다.
    평면 바닥은 물리 계산에서는 원래 무한하므로 학습·평가 결과에는 영향이 없다.
    체크무늬 칸 크기를 원래와 같게 하려고 반복 횟수도 같은 비율로 늘린다 (60칸/80m = 1500칸/2000m).
    """
    src = Path(gym_mujoco.__file__).parent / "assets" / "half_cheetah.xml"
    text = src.read_text(encoding="utf-8")
    for old, new in (('size="40 40 40" type="plane"', 'size="1000 1000 40" type="plane"'),
                     ('texrepeat="60 60"', 'texrepeat="1500 1500"')):
        assert text.count(old) == 1, f"모델 파일에서 찾지 못함: {old}"
        text = text.replace(old, new)
    out = Path(tempfile.gettempdir()) / "p1_half_cheetah_wide_floor.xml"
    out.write_text(text, encoding="utf-8")
    return str(out)


def make_env_fn(env_id, seed, render_size=None, randomization=None):
    def _init():
        kwargs = {}
        if render_size:   # GIF용: S0에서 쓴 따라가는 카메라
            kwargs = dict(render_mode="rgb_array", camera_name="track", width=render_size, height=render_size)
            if env_id.startswith("HalfCheetah"):
                kwargs["xml_file"] = wide_floor_xml()
        env = gym.make(env_id, **kwargs)
        if randomization:   # M3 도메인 랜덤화: 에피소드마다 마찰·질량을 무작위로 (physics.py)
            env = PhysicsRandomization(env, randomization["friction"], randomization["mass"],
                                       randomization.get("mass_mode", "density"), seed=seed + 10_000)
        env = Monitor(env)   # Monitor: 에피소드마다 원래 보상의 합을 기록 (평가 점수)
        env.action_space.seed(seed)
        return env
    return _init


def make_vec_env(cfg, seed, training, stats_path=None, render_size=None):
    """SB3용 환경을 만든다.

    - 학습용(training=True): 관측·보상 정규화 통계를 학습하면서 계속 갱신한다.
    - 평가용(training=False): 통계를 갱신하지 않고, 보상도 정규화하지 않는다 (원래 점수로 평가).
    - stats_path를 주면 학습 때 저장한 통계를 불러와 고정해서 쓴다.
    - 설정에 domain_randomization이 있으면 학습용 환경에서만 물리 값을 에피소드마다 무작위로 바꾼다.
      평가용 환경(학습 곡선용 평가 포함)은 기본 물리 그대로다.
    """
    randomization = cfg.get("domain_randomization") if training else None
    venv = DummyVecEnv([make_env_fn(cfg["env_id"], seed, render_size, randomization)])
    venv.seed(seed)
    if not cfg.get("normalize", False):
        return venv
    if stats_path is not None:
        venv = VecNormalize.load(str(stats_path), venv)
        venv.training = False
        venv.norm_reward = False
        return venv
    gamma = (cfg.get("ppo") or {}).get("gamma", 0.99)   # 보상 정규화는 PPO와 같은 할인율을 쓴다 (Zoo와 같은 방식)
    return VecNormalize(venv, training=training, norm_obs=True, norm_reward=training, gamma=gamma)
