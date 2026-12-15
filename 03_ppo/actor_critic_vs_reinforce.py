# S3 수업 1-3: 시드 3개로 REINFORCE와 Actor-Critic 비교 (CartPole)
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
METHODS = ["reinforce", "reinforce_norm", "actor_critic", "actor_critic_norm"]

def compute_returns(rewards, gamma):
    G = 0.0
    returns = []
    for r in reversed(rewards):
        G = r + gamma * G
        returns.append(G)
    returns.reverse()
    return torch.tensor(returns)

def run_episode(env, actor):
    obs, info = env.reset()
    states, log_probs, rewards = [], [], []
    done = False
    while not done:
        state = torch.as_tensor(obs, dtype=torch.float32)
        states.append(state)
        dist = Categorical(logits=actor(state))
        action = dist.sample()
        log_probs.append(dist.log_prob(action))
        obs, reward, terminated, truncated, info = env.step(action.item())
        rewards.append(reward)
        done = terminated or truncated
    return torch.stack(states), torch.stack(log_probs), rewards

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

def normalize(x):
    return (x - x.mean()) / (x.std() + 1e-8)

def train(seed, method, n_episodes=500, lr=3e-3):
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    actor = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 2))
    params = list(actor.parameters())
    use_critic = method.startswith("actor_critic")
    # REINFORCE에서는 critic을 만들지 않는다. 신경망을 만들 때 초깃값에 난수를 쓰므로,
    # 만들면 뒤의 행동 뽑기 난수가 달라져 S2와 같은 숫자가 나오지 않는다.
    if use_critic:
        critic = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 1))
        params += list(critic.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    episode_returns = []
    for episode in range(n_episodes):
        states, log_probs, rewards = run_episode(env, actor)
        returns = compute_returns(rewards, gamma)
        if method == "reinforce":
            advantages = returns
        elif method == "reinforce_norm":
            advantages = normalize(returns)
        else:
            values = critic(states).squeeze(-1)
            advantages = returns - values.detach()
            if method == "actor_critic_norm":
                advantages = normalize(advantages)
        loss = -(log_probs * advantages).sum()
        if use_critic:
            loss = loss + ((values - returns) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        episode_returns.append(sum(rewards))
    return actor, episode_returns

# 그래프 (색은 정해진 순서로, 선 모양으로도 구분: REINFORCE 점선, Actor-Critic 실선)
STYLES = {
    "reinforce": ("REINFORCE (no baseline)", "#257de0", "--"),
    "reinforce_norm": ("REINFORCE + normalized returns", "#f47230", "--"),
    "actor_critic": ("Actor-Critic (learned V)", "#00b894", "-"),
    "actor_critic_norm": ("Actor-Critic + normalized advantages", "#f2a600", "-"),
}

def plot_curves(results, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for method, (curves, evals) in results.items():
        smooth = np.array([np.convolve(c, np.ones(20) / 20, mode="valid") for c in curves])
        x = np.arange(20, len(curves[0]) + 1)
        mean, std = smooth.mean(axis=0), smooth.std(axis=0)
        label, color, style = STYLES[method]
        ax.plot(x, mean, color=color, linestyle=style, linewidth=2, label=label)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
    ax.set_xlabel("episode", color="#666666")
    ax.set_ylabel("episode return (20-episode moving average)", color="#666666")
    ax.set_title("S3: Actor-Critic vs REINFORCE on CartPole-v1, mean ± std over 3 seeds", loc="left", color="#191919")
    ax.set_ylim(0, 520)
    ax.grid(alpha=0.3)
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, loc="lower right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    print("saved", path)

results = {}
for method in METHODS:
    curves, evals = [], []
    for seed in [0, 1, 2]:
        actor, episode_returns = train(seed, method)
        curves.append(episode_returns)
        evals.append(evaluate(actor, seed)[0])
    results[method] = (curves, evals)
    blocks = [round(float(np.mean([c[i:i + 100] for c in curves]))) for i in range(0, 500, 100)]
    print(f"{method:<18} 평가 {np.mean(evals):5.1f} ± {np.std(evals):5.1f}  시드별 {[round(e, 1) for e in evals]} 100 에피소드 평균 {blocks}")
plot_curves(results, Path(__file__).parent / "results" / "actor_critic_vs_reinforce.png")