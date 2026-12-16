# S3 수업 2-3: 200스텝씩 모아서 학습하는 Actor-Critic + GAE, λ 비교 (CartPole)
import gymnasium as gym
import numpy as np
import torch
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch import nn
from torch.distributions import Categorical
from gae import compute_gae

torch.set_num_threads(1)
gamma = 0.99
N_STEPS = 200
TOTAL_STEPS = 100_000
LAMS = [0.0, 0.95, 1.0]

def evaluate(actor, seed, episodes=20):
    env = gym.make("CartPole-v1")
    env.reset(seed=seed + 2000)
    scores = []
    for _ in range(episodes):
        obs, info = env.reset()
        done, total = False, 0.0
        while not done:
            with torch.no_grad():
                action = actor(torch.as_tensor(obs, dtype=torch.float32)).argmax().item()
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
        scores.append(total)
    return float(np.mean(scores)), float(np.std(scores))

def train(seed, lam, lr=3e-3):
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    obs, info = env.reset(seed=seed)
    actor = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 2))
    critic = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 1))
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=lr)
    finished = []
    ep_return, step = 0.0, 0
    for update in range(TOTAL_STEPS // N_STEPS):
        # ① 200스텝 모으기
        states, actions, rewards, next_states, terminateds, dones = [], [], [], [], [], []
        for _ in range(N_STEPS):
            state = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                action = Categorical(logits=actor(state)).sample()
            obs, reward, terminated, truncated, info = env.step(action.item())
            step += 1
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(torch.as_tensor(obs, dtype=torch.float32))
            terminateds.append(float(terminated))
            dones.append(float(terminated or truncated))
            ep_return += reward
            if terminated or truncated:
                finished.append((step, ep_return))
                ep_return = 0.0
                obs, info = env.reset()
        # ② V(s), V(s′)를 한꺼번에 계산하고 GAE로 어드밴티지·목표 구하기
        S = torch.stack(states)
        A = torch.stack(actions)
        with torch.no_grad():
            values = critic(S).squeeze(-1)
            next_values = critic(torch.stack(next_states)).squeeze(-1)
        # compute_gae(rewards, values, next_values, terminated, dones, gamma, lam) 순서에 맞게 넣기 (리스트는 torch.tensor(...)로 바꿔서)
        advantages, returns = compute_gae(torch.tensor(rewards), values, next_values, torch.tensor(terminateds), torch.tensor(dones), gamma, lam)
        # ③ 한 번 업데이트 (롤아웃 평균)
        log_probs = Categorical(logits=actor(S)).log_prob(A)
        # 무엇을 곱하나 (수업 1과 같은 역할)
        actor_loss = -(log_probs * advantages).mean()
        # critic이 맞출 목표 (2-2 빈칸 3)
        critic_loss = ((critic(S).squeeze(-1) - returns) ** 2).mean()
        loss = actor_loss + critic_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return actor, finished

def block_means(finished, size):
    steps = np.array([s for s, _ in finished])
    rets = np.array([r for _, r in finished])
    out = []
    for b in range(TOTAL_STEPS // size):
        mask = (steps > b * size) & (steps <= (b + 1) * size)
        out.append(rets[mask].mean() if mask.any() else np.nan)
    return np.array(out)

# 그래프 (색은 정해진 순서로, 선 모양으로도 구분)
STYLES = {0.0: ("#257de0", ":"), 0.95: ("#f47230", "-"), 1.0: ("#00b894", "--")}

def plot_curves(results, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(1, TOTAL_STEPS // 5000 + 1) * 5000
    for lam, (runs, evals) in results.items():
        curves = np.array([block_means(f, 5000) for f in runs])
        mean, std = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0)
        color, style = STYLES[lam]
        ax.plot(x, mean, color=color, linestyle=style, linewidth=2, label=f"GAE λ = {lam}")
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
    ax.set_xlabel("environment steps", color="#666666")
    ax.set_ylabel("episode return (mean per 5k steps)", color="#666666")
    ax.set_title("S3: Actor-Critic with 200-step rollouts + GAE on CartPole-v1, mean ± std over 3 seeds",
                 loc="left", color="#191919", fontsize=10)
    ax.set_ylim(0, 520)
    ax.grid(alpha=0.3)
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    print("saved", path)

results = {}
for lam in LAMS:
    runs, evals = [], []
    for seed in [0, 1, 2]:
        actor, finished = train(seed, lam)
        runs.append(finished)
        evals.append(evaluate(actor, seed)[0])
    results[lam] = (runs, evals)
    blocks = np.nanmean([block_means(f, 20_000) for f in runs], axis=0)
    print(f"λ = {lam:<4}  평가 {np.mean(evals):5.1f} ± {np.std(evals):5.1f}  시드별 {[round(e, 1) for e in evals]}  "
          f"2만 스텝마다 평균 반환 {[round(float(b)) for b in blocks]}")
plot_curves(results, Path(__file__).parent / "results" / "a2c_gae_lambda.png")