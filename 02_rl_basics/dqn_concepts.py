# S2 수업 3: DQN 개념
import random
import copy
import torch
from torch import nn
import torch.nn.functional as F
from collections import deque
import gymnasium as gym

torch.manual_seed(0)
n_states, n_actions = 16, 4
gamma = 0.9

# ① Q 신경망: 상태(one-hot 16칸) → 행동 4개의 Q 값
q_net = nn.Sequential(
    nn.Linear(n_states, 32),
    nn.ReLU(),
    nn.Linear(32, n_actions),
)
optimizer = torch.optim.SGD(q_net.parameters(), lr=0.1)

def one_hot(state):
    return F.one_hot(torch.tensor(state), num_classes=n_states).float()

print("학습 전 Q(14, ·):", q_net(one_hot(14)).detach().numpy().round(3))
print("학습 전 Q(10, ·):", q_net(one_hot(10)).detach().numpy().round(3))

# ② 2-1 (나)의 이동 하나: 14에서 오른쪽(2)으로 → 도착점 15, 보상 1, 에피소드 끝
state, action, reward, next_state, terminated = 14, 2, 1.0, 15, True
for step in range(20):
    with torch.no_grad():
        if terminated:
            td_target = torch.tensor(reward)
        else:
            td_target = reward + gamma * q_net(one_hot(next_state)).max()
    q_value = q_net(one_hot(state))[action]
    loss = (td_target - q_value) ** 2
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 5 == 0:
        print(f"step {step}: Q(14, →) = {q_value.item():.3f}, loss = {loss.item():.4f}")

print("학습 후 Q(14, ·):", q_net(one_hot(14)).detach().numpy().round(3))
print("학습 후 Q(10, ·):", q_net(one_hot(10)).detach().numpy().round(3))

# ===== 3-2: 리플레이 버퍼 =====
random.seed(0)

# ① 무작위 에이전트로 경험 모으기 → 버퍼에 쌓기
env = gym.make("FrozenLake-v1", is_slippery=False)
env.reset(seed=0)
env.action_space.seed(0)
buffer = deque(maxlen=1000)
for episode in range(100):
    s, info = env.reset()
    done = False
    while not done:
        a = env.action_space.sample()
        s2, r, terminated, truncated, info = env.step(a)
        buffer.append((s, a, float(r), s2, terminated))
        s = s2
        done = terminated or truncated
print("버퍼에 쌓인 경험:", len(buffer))
print("처음 10개 (순서대로) 상태:", [x[0] for x in list(buffer)[:10]])
print("무작위로 뽑은 10개 상태:", [x[0] for x in random.sample(buffer, 10)])

# ② 순서대로 배우기 vs 섞어서 배우기
def make_net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(n_states, 32), nn.ReLU(), nn.Linear(32, n_actions))

def train(q_net, batch, steps):
    opt = torch.optim.SGD(q_net.parameters(), lr=0.1)
    for _ in range(steps):
        loss = 0
        for s, a, r, s2, done in batch:
            with torch.no_grad():
                target = torch.tensor(r) if done else r + gamma * q_net(one_hot(s2)).max()
            loss = loss + (target - q_net(one_hot(s))[a]) ** 2
        loss = loss / len(batch)
        opt.zero_grad()
        loss.backward()
        opt.step()

def show(tag, q_net):
    print(f"{tag}: Q(14, →) = {q_net(one_hot(14))[2].item():.3f}, Q(10, →) = {q_net(one_hot(10))[2].item():.3f}")

goal_move = (14, 2, 1.0, 15, True)
hole_move = (10, 2, 0.0, 11, True)

# (가) 순서대로: 도착점 이동만 20번, 그다음 구멍 이동만 20번
net = make_net()
train(net, [goal_move], 20); show("(가) 순서대로, 도착점 이동만 20번 뒤", net)
train(net, [hole_move], 20); show("(가) 순서대로, 이어서 구멍 이동만 20번 뒤", net)

# (나) 섞어서: 두 이동을 한 묶음으로 20번씩 두 번
net = make_net()
train(net, [goal_move, hole_move], 20); show("(나) 섞어서 둘 다 20번 뒤", net)
train(net, [goal_move, hole_move], 20); show("(나) 섞어서 둘 다 40번 뒤", net)

# ===== 3-3: 타깃 네트워크 =====
step_move = (10, 1, 0.0, 14, False)
batch = [goal_move, step_move]

def train_with_target(q_net, batch, steps, sync_every):
    target_net = copy.deepcopy(q_net)
    opt = torch.optim.SGD(q_net.parameters(), lr=0.1)
    targets = []
    for step in range(steps):
        if step % sync_every == 0:
            target_net.load_state_dict(q_net.state_dict())
        loss = 0
        for s, a, r, s2, done in batch:
            with torch.no_grad():
                target = torch.tensor(r) if done else r + gamma * target_net(one_hot(s2)).max()
            if not done:
                targets.append(target.item())
            loss = loss + (target - q_net(one_hot(s))[a]) ** 2
        loss = loss / len(batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return targets

for sync_every in [1, 10]:
    net = make_net()
    targets = train_with_target(net, batch, 40, sync_every)
    print(f"sync_every={sync_every:2d} | 10→14 이동의 TD 목표 (처음 25걸음):", [round(t, 2) for t in targets[:25]])
    print(f"              40걸음 뒤: Q(10, ↓) = {net(one_hot(10))[1].item():.3f} (정답 0.9), Q(14, →) = {net(one_hot(14))[2].item():.3f} (정답 1)")