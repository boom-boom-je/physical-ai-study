# S2 수업 4-1: 정책 경사의 아이디어
import torch
from torch.distributions import Categorical

# ① 확률적 정책: 점수(logits) → softmax → 행동 확률 → 확률대로 뽑기
torch.manual_seed(0)
logits = torch.tensor([0.0, 0.0], requires_grad=True)
dist = Categorical(logits=logits)
print("행동 확률:", dist.probs.detach().numpy())
samples = [dist.sample().item() for _ in range(1000)]
print("1000번 뽑았을 때 오른쪽(1)의 비율:", sum(samples) / 1000)

# ② 손계산 확인: 오른쪽(1)을 골랐고 반환이 G였을 때, 경사 하강 한 걸음
for G in [1.0, 10.0]:
    logits = torch.tensor([0.0, 0.0], requires_grad=True)
    optimizer = torch.optim.SGD([logits], lr=0.1)
    dist = Categorical(logits=logits)
    action = torch.tensor(1)
    log_prob = dist.log_prob(action)
    loss = -G * log_prob
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"G = {G:4.1f}: log π(오른쪽) = {log_prob.item():.3f}, 손실 = {loss.item():.3f}, 기울기 = {logits.grad.numpy()}, "   
        f"새 점수 = {logits.detach().numpy()}, 새 확률 = {Categorical(logits=logits).probs.detach().numpy().round(3)}")