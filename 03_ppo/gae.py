# S3 수업 2-2: GAE(Generalized Advantage Estimation) 계산 함수
import torch

def compute_gae(rewards, values, next_values, terminated, dones, gamma, lam):
    """모은 경험 T스텝의 어드밴티지와 critic 목표를 뒤에서부터 계산한다.
    rewards[t]     : 스텝 t의 보상 r_t
    values[t]      : V(s_t)
    next_values[t] : V(s_{t+1}). 에피소드가 잘렸어도 그 다음 상태의 V
    terminated[t]  : 1이면 t 다음에 진짜로 끝남 → 다음 상태 가치 0
    dones[t]       : 1이면 t에서 에피소드가 끝남 (끝났거나 잘림) → 다음 칸은 다른 에피소드
    """
    T = len(rewards)
    advantages = torch.zeros(T)
    last = 0.0
    for t in reversed(range(T)):
        # δ_t = r_t + γ·V(s_{t+1}) − V(s_t). 진짜로 끝났으면 다음 상태 가치는 0
        delta = rewards[t] + gamma * next_values[t] * (1 - terminated[t]) - values[t]
        # A_t = δ_t + γλ·A_{t+1}. t에서 에피소드가 끝났으면 다음 칸의 A를 잇지 않는다
        last = delta + gamma * lam * (1 - dones[t]) * last
        advantages[t] = last
    # critic이 맞출 목표. A = 목표 − V(s)이므로 목표 = ?
    returns = advantages + values
    return advantages, returns

def show(a):
    return [round(x, 4) for x in a.tolist()]

if __name__ == "__main__":
    gamma = 0.9
    # 예제 1: 2-1 손계산 (s2 다음에 막대가 넘어져 끝남)
    r = torch.tensor([1.0, 1.0, 1.0])
    v = torch.tensor([2.0, 1.5, 1.0])
    nv = torch.tensor([1.5, 1.0, 0.8])
    term = torch.tensor([0.0, 0.0, 1.0])
    for lam in [0.0, 0.5, 1.0]:
        adv, ret = compute_gae(r, v, nv, term, term, gamma, lam)
        print(f"예제 1 (끝남), λ = {lam}: A = {show(adv)}")
    print(f"예제 1 (끝남), λ = 1.0: 목표 = {show(ret)}")
    # 예제 2: 같은 경험인데 막대가 넘어진 게 아니라 시간 제한으로 잘림 (2-1 확인 2)
    trunc = torch.tensor([0.0, 0.0, 1.0])
    no_term = torch.tensor([0.0, 0.0, 0.0])
    adv, ret = compute_gae(r, v, nv, no_term, trunc, gamma, 0.5)
    print(f"예제 2 (잘림), λ = 0.5: A = {show(adv)}")
    # 예제 3: 모은 4스텝 안에서 에피소드가 바뀜 (스텝 1에서 끝나고 스텝 2부터 새 에피소드, 스텝 3 뒤로는 계속)
    # 끝난 뒤의 V(9.9)는 쓰이면 안 되는 값이라 일부러 크게 넣었다
    r3 = torch.tensor([1.0, 1.0, 1.0, 1.0])
    v3 = torch.tensor([2.0, 1.0, 2.0, 1.5])
    nv3 = torch.tensor([1.0, 9.9, 1.5, 1.2])
    term3 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    adv, ret = compute_gae(r3, v3, nv3, term3, term3, gamma, 0.5)
    print(f"예제 3 (중간에 끝남), λ = 0.5: A = {show(adv)}")