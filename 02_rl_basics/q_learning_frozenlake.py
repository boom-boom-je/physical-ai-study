import gymnasium as gym
import numpy as np
import random

# ① 환경 확인
env = gym.make("FrozenLake-v1", is_slippery=False)
print("관측 공간:", env.observation_space)
print("행동 공간:", env.action_space)

state, info = env.reset(seed=0)
print("시작 상태:", state)

next_state, reward, terminated, truncated, info = env.step(1)
print(f"아래로 한 칸: 다음 상태 {next_state}, 보상 {reward}, 끝 {terminated or truncated}")

# ② Q 표
n_states = env.observation_space.n
n_actions = env.action_space.n
q_table = np.zeros((n_states, n_actions))
print("Q 표 크기:", q_table.shape)
print("10번 칸:", q_table[10])

# ③ 무작위 기준선
n_episodes = 1000
env.action_space.seed(0)

successes = 0
total_steps = 0
for episode in range(n_episodes):
    state, info = env.reset()
    episode_over = False
    while not episode_over:
        action = env.action_space.sample()
        state, reward, terminated, truncated, info = env.step(action)
        successes += reward
        total_steps += 1
        episode_over = terminated or truncated

print("무작위 성공률:", successes / n_episodes * 100, "%")
print("평균 스텝 수:", total_steps / n_episodes)

# ===== 2-3: ε-greedy로 행동 고르기 =====
random.seed(0)

def choose_action(q_table, state, epsilon):
    if random.random() < epsilon:
        return random.randrange(q_table.shape[1])      
    return int(np.argmax(q_table[state]))

# 확인 1: 2-1 손계산 (다)가 끝난 뒤의 10번 칸
test_table = np.zeros((n_states, n_actions))
test_table[10] = [0, 0.225, 0, 0]

for epsilon in [0.0, 0.2]:
    counts = [0, 0, 0, 0]
    for _ in range(1000):
        a = choose_action(test_table, 10, epsilon)
        counts[a] += 1
    print(f"10번 칸, ε = {epsilon}: {counts}")

# 확인 2: Q가 모두 0인 0번 칸에서 ε = 0
counts = [0, 0, 0, 0]
for _ in range(1000):
    a = choose_action(test_table, 0, 0.0)
    counts[a] += 1
print(f"0번 칸(모두 0), ε = 0.0: {counts}")

# ε 줄이기: 처음 2000 에피소드 동안 1.0에서 0.05까지 직선으로, 그 뒤로는 0.05
max_epsilon = 1.0
min_epsilon = 0.05
decay_episodes = 2000

def get_epsilon(episode):
    fraction = min(episode / decay_episodes, 1.0)
    return min_epsilon + (max_epsilon - min_epsilon) * (1 - fraction)

for episode in [0, 500, 1000, 2000, 5000]:
    print(f"에피소드 {episode}: ε = {get_epsilon(episode):.3f}")

# ===== 2-4: Q-learning 학습 =====
alpha = 0.5
gamma = 0.9
n_train_episodes = 5000
random.seed(0)

episode_rewards = []
for episode in range(n_train_episodes):
    epsilon = get_epsilon(episode)
    state, info = env.reset()
    episode_over = False
    total_reward = 0
    while not episode_over:
        action = choose_action(q_table, state, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)
        if terminated:
            td_target = reward
        else:
            td_target = reward + gamma * np.max(q_table[next_state])

        # 갱신: 새 Q = Q + α × (TD 목표 − Q)  (2-1 손계산과 같은 식)
        q_table[state, action] += alpha * (td_target - q_table[state, action])

        state = next_state
        total_reward += reward
        episode_over = terminated or truncated
    episode_rewards.append(total_reward)

    if (episode + 1) % 500 == 0:
        recent = episode_rewards[-500:]
        print(f"에피소드 {episode + 1}: 최근 500번 성공률 {sum(recent) / len(recent) * 100:.1f}%, ε = {epsilon:.3f}")

print("학습한 0번 칸 Q:", np.round(q_table[0], 3))
print("학습한 10번 칸 Q:", np.round(q_table[10], 3))
print("학습한 14번 칸 Q:", np.round(q_table[14], 3))
env.close()