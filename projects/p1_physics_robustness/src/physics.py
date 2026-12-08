"""P1-M2: 평가 환경의 물리 값(마찰, 질량)을 배율로 바꾼다.

- 마찰: MuJoCo는 두 geom이 닿을 때 두 마찰 계수 중 큰 값을 쓴다. HalfCheetah는 바닥과 몸 부품의 마찰 계수가
  모두 0.4라서 바닥만 바꾸면 효과가 없다 (바닥만 0.25배로 해도 발과 바닥 사이의 마찰은 0.4 그대로).
  그래서 모든 geom의 마찰 계수에 같은 배율을 곱한다. 세 값(미끄럼·비틀림·구름) 모두에 곱하지만,
  HalfCheetah는 condim 3이라 실제로는 미끄럼 마찰만 쓰인다.
- 질량: 모든 몸체의 질량에 배율을 곱한다. mass_mode="density"면 관성 모멘트도 같은 배율로 바꾼다
  (같은 모양에 밀도만 바뀐 물체). 바꾼 뒤 mj_setConst로, 질량에 따라 미리 계산해 두는 값들을 다시 계산한다.
- 모델의 값은 reset으로 되돌아가지 않으므로, 환경을 만든 직후 한 번만 바꾸면 된다.
  처음 부를 때 원래 값을 저장해 두고 항상 원래 값 × 배율로 정하므로, 여러 번 불러도 배율이 겹치지 않는다.

M3: PhysicsRandomization은 에피소드마다(reset할 때) 배율을 무작위로 뽑아 바꾼다 (도메인 랜덤화).
"""
import gymnasium as gym
import mujoco
import numpy as np

MASS_MODES = ("density", "mass_only")


def unwrap_mujoco_env(env):
    """VecNormalize → DummyVecEnv → Monitor → … 를 벗겨 MuJoCo 환경(model, data를 가진 것)을 꺼낸다."""
    while hasattr(env, "venv"):          # VecNormalize 같은 VecEnv 래퍼
        env = env.venv
    if hasattr(env, "envs"):              # DummyVecEnv: 환경 1개
        env = env.envs[0]
    return env.unwrapped


def apply_physics(env, friction_scale=1.0, mass_scale=1.0, mass_mode="density"):
    """마찰 계수와 질량을 원래 값의 배율로 바꾸고, 바뀐 값을 요약해 돌려준다."""
    if mass_mode not in MASS_MODES:
        raise ValueError(f"mass_mode는 {MASS_MODES} 중 하나: {mass_mode}")
    mj_env = unwrap_mujoco_env(env)
    model, data = mj_env.model, mj_env.data
    if not hasattr(mj_env, "_p1_default_physics"):
        mj_env._p1_default_physics = dict(friction=model.geom_friction.copy(),
                                          mass=model.body_mass.copy(),
                                          inertia=model.body_inertia.copy())
    default = mj_env._p1_default_physics

    model.geom_friction[:] = default["friction"] * friction_scale
    model.body_mass[:] = default["mass"] * mass_scale
    model.body_inertia[:] = default["inertia"] * (mass_scale if mass_mode == "density" else 1.0)
    mujoco.mj_setConst(model, data)       # 질량에 따라 미리 계산해 두는 값(몸체별 누적 질량 등)을 다시 계산
    return dict(friction=float(model.geom_friction[0, 0]), total_mass=float(model.body_mass.sum()))


class PhysicsRandomization(gym.Wrapper):
    """도메인 랜덤화: 에피소드를 시작할 때마다 마찰·질량 배율을 범위 안에서 균등하게 뽑아 바꾼다.

    정책은 뽑힌 값을 모른다 (관측에 넣지 않는다). 뽑힌 값은 reset이 돌려주는 info["physics"]에 남긴다.
    """

    def __init__(self, env, friction, mass, mass_mode="density", seed=None):
        super().__init__(env)
        self.friction_range, self.mass_range, self.mass_mode = tuple(friction), tuple(mass), mass_mode
        self.rng = np.random.default_rng(seed)
        self.current = (1.0, 1.0)

    def reset(self, **kwargs):
        f = float(self.rng.uniform(*self.friction_range))
        m = float(self.rng.uniform(*self.mass_range))
        apply_physics(self.env, f, m, self.mass_mode)   # 새 물리를 먼저 정하고 시작 자세를 잡는다
        self.current = (f, m)
        obs, info = self.env.reset(**kwargs)
        info["physics"] = self.current
        return obs, info
