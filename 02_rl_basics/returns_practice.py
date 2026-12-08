# ① 손으로 먼저
rewards = [1, 0, 0, 0, 10]
gamma_0 = 0.9
gamma_1 = 0.99

G0_09 = 0.0
for k, r in enumerate(rewards):
    G0_09 += (gamma_0 ** k) * r
print(G0_09)

G0_099 = 0.0
for k, r in enumerate(rewards):
    G0_099 += (gamma_1 ** k) * r
print(G0_099)

# ② 모든 시점의 반환
G0_09 = 0.0
result_09 = []
for r in reversed(rewards):
    G0_09 = r + (gamma_0 * G0_09)
    result_09.append(G0_09)
result_09.reverse()
print("gamma = 0.9:", result_09)

G0_099 = 0.0
result_099 = []
for r in reversed(rewards):
    G0_099 = r + (gamma_1 * G0_099)
    result_099.append(G0_099)
result_099.reverse()
print("gamma = 0.99:", result_099)

# ③ HalfCheetah 랜덤 에이전트의 반환
import gymnasium as gym
def discounted_return(rewards, gamma):
    G = 0.0
    for k, r in enumerate(rewards):
        G += (gamma ** k) * r
    return G

# 랜덤 에이전트로 한 에피소드 실행하며 보상 모으기
env = gym.make("HalfCheetah-v5")
observation, info = env.reset(seed=0)
env.action_space.seed(0)
episode_rewards = []
episode_over = False
while not episode_over:
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    episode_rewards.append(reward)
    episode_over = terminated or truncated
env.close()

print("스텝 수:", len(episode_rewards))
print("한 스텝 평균 보상:", sum(episode_rewards) / len(episode_rewards))

for gamma in [0.9, 0.99, 1.0]:
    print(f"gamma = {gamma}: G0 = {discounted_return(episode_rewards, gamma):.2f}")