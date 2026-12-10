# S2 수업 4: REINFORCE로 CartPole 학습 (직접 구현)
import gymnasium as gym
import numpy as np
import torch
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch import nn
from torch.distributions import Categorical

torch.set_num_threads(1)
gamma = 0.99

def compute_returns(rewards, gamma):
    G = 0.0
    returns = []
    for r in reversed(rewards):
        G = r + gamma * G
        returns.append(G)
    returns.reverse()
    return torch.tensor(returns)

def run_episode(env, policy):
    obs, info = env.reset()
    log_probs, rewards = [], []
    done = False
    while not done:
        logits = policy(torch.as_tensor(obs, dtype=torch.float32))
        dist = Categorical(logits=logits)
        action = dist.sample()
        log_probs.append(dist.log_prob(action))
        obs, reward, terminated, truncated, info = env.step(action.item())
        rewards.append(reward)
        done = terminated or truncated
    return log_probs, rewards

def evaluate(policy, seed, episodes=20):
    env = gym.make("CartPole-v1")
    env.reset(seed=seed + 2000)
    scores = []
    for _ in range(episodes):
        obs, info = env.reset()
        done, total = False, 0.0
        while not done:
            with torch.no_grad():
                action = policy(torch.as_tensor(obs, dtype=torch.float32)).argmax().item()
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
        scores.append(total)
    return float(np.mean(scores)), float(np.std(scores))

def train(seed, n_episodes=500, lr=3e-3, use_baseline=False):
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    policy = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 2))
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    episode_returns = []
    for episode in range(n_episodes):
        log_probs, rewards = run_episode(env, policy)
        returns = compute_returns(rewards, gamma)
        if use_baseline:
              returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        loss = -(torch.stack(log_probs) * returns).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        episode_returns.append(sum(rewards))
    return policy, episode_returns

def collect_episodes(n=200):
    torch.manual_seed(0)
    policy = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 2))
    env = gym.make("CartPole-v1")
    env.reset(seed=0)
    episodes = [run_episode(env, policy) for _ in range(n)]
    return policy, episodes

def gradient_spread(policy, episodes, baseline):
    grads = []
    for log_probs, rewards in episodes:
        returns = compute_returns(rewards, gamma)
        loss = -(torch.stack(log_probs) * (returns - baseline)).sum()
        policy.zero_grad()
        loss.backward(retain_graph=True)
        grads.append(torch.cat([p.grad.flatten() for p in policy.parameters()]).clone())    
    grads = torch.stack(grads)
    mean = grads.mean(dim=0)
    spread = ((grads - mean) ** 2).sum(dim=1).mean().sqrt()
    return mean, spread

def plot_curves(results, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    styles = {False: ("REINFORCE (no baseline)", "#eb6834"), True: ("REINFORCE + baseline (normalized returns)", "#2a78d6")}   
    for use_baseline, (curves, evals, steps) in results.items():
        smooth = np.array([np.convolve(c, np.ones(20) / 20, mode="valid") for c in curves])
        x = np.arange(20, len(curves[0]) + 1)
        mean, std = smooth.mean(axis=0), smooth.std(axis=0)
        label, color = styles[use_baseline]
        ax.plot(x, mean, color=color, linewidth=2, label=label)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
    ax.axhline(24, color="#898781", linestyle="--", linewidth=1, label="random policy (about 24)")
    ax.set_xlabel("episode", color="#52514e")
    ax.set_ylabel("episode return (20-episode moving average)", color="#52514e")
    ax.set_title("S2: REINFORCE on CartPole-v1, mean ± std over 3 seeds", loc="left", color="#0b0b0b")
    ax.set_ylim(0, 520)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="#fcfcfb")
    print("saved", path)

# ===== 4-3: 분산과 베이스라인 =====
# ① 측정: 같은 에피소드 200개로, 베이스라인이 없을 때와 있을 때 기울기가 얼마나 흔들리는지
policy0, episodes = collect_episodes()
b = torch.cat([compute_returns(r, gamma) for _, r in episodes]).mean().item()
print(f"에피소드 200개: 평균 길이 {np.mean([len(r) for _, r in episodes]):.1f}, 베이스라인 b = {b:.2f}")
m0, s0 = gradient_spread(policy0, episodes, 0.0)
m1, s1 = gradient_spread(policy0, episodes, b)
cos = torch.nn.functional.cosine_similarity(m0, m1, dim=0)
print(f"베이스라인 없음 (G):     평균 기울기 크기 {m0.norm():.2f}, 흔들림 {s0:.2f}, 흔들림/크기 {s0 / m0.norm():.1f}")
print(f"베이스라인 있음 (G - b): 평균 기울기 크기 {m1.norm():.2f}, 흔들림 {s1:.2f}, 흔들림/크기 {s1 / m1.norm():.1f}")
print(f"두 평균 기울기의 방향 비슷함(코사인 유사도): {cos:.3f}")

# ===== 4-4: 시드 3개로 비교 =====
results = {}
for use_baseline in [False, True]:
    name = "베이스라인 있음" if use_baseline else "베이스라인 없음"
    curves, evals, steps = [], [], []
    for seed in [0, 1, 2]:
        policy, episode_returns = train(seed=seed, use_baseline=use_baseline)
        curves.append(episode_returns)
        evals.append(evaluate(policy, seed=seed)[0])
        steps.append(sum(episode_returns))
        curve = [round(float(np.mean(episode_returns[i:i + 100]))) for i in range(0, len(episode_returns), 100)]
        print(f"{name}, seed {seed}: 100 에피소드마다 {curve}, 마지막 정책 평가 {evals[-1]:.1f}")
    results[use_baseline] = (curves, evals, steps)
    print(f"→ {name}: 평가 {np.mean(evals):.1f} ± {np.std(evals):.1f}, 사용한 환경 스텝 평균 {np.mean(steps):,.0f}")
print("→ DQN (수업 3-4, 환경 스텝 5만): 평가 355.4 ± 164.9")
plot_curves(results, Path(__file__).parent / "results" / "reinforce_cartpole.png")