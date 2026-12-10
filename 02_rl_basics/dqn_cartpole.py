import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy

torch.set_num_threads(4)

finals = []
for seed in [0, 1, 2]:
    env = gym.make("CartPole-v1")
    eval_env = gym.make("CartPole-v1")
    eval_env.reset(seed=seed + 1000)
    callback = EvalCallback(eval_env, eval_freq=5000, n_eval_episodes=10, deterministic=True, log_path=f"runs/dqn_cartpole/seed_{seed}", verbose=0)
    model = DQN(
        "MlpPolicy", env,
        policy_kwargs=dict(net_arch=[256, 256]),   # Q 신경망 (3-1): 은닉층 256개 × 2층
        buffer_size=100000,                    # 리플레이 버퍼 크기 (3-2): 경험 10만 개까지
        batch_size=64,                        # 버퍼에서 한 번에 뽑는 경험 수 (3-2)
        target_update_interval=10,                        # 타깃 네트워크 복사 주기 (3-3): 10스텝마다
        exploration_fraction=0.16,                      # ε를 1.0에서 줄이는 기간: 전체 학습의 처음 16% (2-3)
        exploration_final_eps=0.04,                      # 다 줄인 뒤의 ε (2-3에서는 0.05였다)
        learning_starts=1000,           # 버퍼에 경험이 1000개 쌓일 때까지는 모으기만 한다
        train_freq=256, gradient_steps=128,   # 256스텝 모을 때마다 128번 학습
        learning_rate=2.3e-3, gamma=0.99,
        seed=seed, device="cpu", verbose=0,
    )
    model.learn(total_timesteps=50_000, callback=callback)
    curve = [round(float(np.mean(r))) for r in callback.evaluations_results]
    final_env = gym.make("CartPole-v1")
    final_env.reset(seed=seed + 2000)
    mean, std = evaluate_policy(model, final_env, n_eval_episodes=20, deterministic=True)
    finals.append(mean)
    print(f"seed {seed}: 5천 스텝마다 평가 {curve} | 마지막 20회 평가 {mean:.1f} ± {std:.1f}")

print(f"시드 3개 평균: {np.mean(finals):.1f} ± {np.std(finals):.1f}  (무작위 행동은 약 24)")