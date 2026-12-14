# S3 수업 1-2: Actor-Critic으로 CartPole 학습 (REINFORCE + 학습한 베이스라인 V(s))
import gymnasium as gym
import numpy as np
import torch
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

def train(seed, n_episodes=500, lr=3e-3):
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    actor = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 2))
    critic = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 1))
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=lr)
    episode_returns, critic_losses = [], []
    for episode in range(n_episodes):
        states, log_probs, rewards = run_episode(env, actor)
        returns = compute_returns(rewards, gamma)
        values = critic(states).squeeze(-1)
        advantages = returns - values.detach()
        actor_loss = -(log_probs * advantages).sum()
        critic_loss = ((values - returns) ** 2).mean()
        loss = actor_loss + critic_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        episode_returns.append(sum(rewards))
        critic_losses.append(critic_loss.item())
    return actor, critic, episode_returns, critic_losses

actor, critic, episode_returns, critic_losses = train(seed=0)
curve = [round(float(np.mean(episode_returns[i:i + 100]))) for i in range(0, len(episode_returns), 100)]
closs = [round(float(np.mean(critic_losses[i:i + 100])), 1) for i in range(0, len(critic_losses), 100)]
print(f"100 에피소드마다 평균 반환: {curve}")
print(f"100 에피소드마다 critic 손실: {closs}")
mean, std = evaluate(actor, seed=0)
print(f"마지막 정책 평가 (20 에피소드): {mean:.1f} ± {std:.1f}")
env = gym.make("CartPole-v1")
obs, info = env.reset(seed=123)
with torch.no_grad():
    v0 = critic(torch.as_tensor(obs, dtype=torch.float32)).item()
print(f"시작 상태의 V(s0) = {v0:.1f}")