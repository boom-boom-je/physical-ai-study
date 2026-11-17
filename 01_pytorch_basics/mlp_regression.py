import math
import os
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

torch.manual_seed(0)
device = "cpu"

# ① 데이터 만들기
N = 1000
x = torch.rand(N, 1) * 2 * math.pi - math.pi
y = torch.sin(x) + 0.1 * torch.randn(N, 1)
print("x, y 모양:", x.shape, y.shape)

# ② 학습/테스트 나누기와 로더
idx = torch.randperm(N)
train_idx = idx[:800]
test_idx = idx[800:]

x_train, y_train = x[train_idx], y[train_idx]
x_test, y_test = x[test_idx], y[test_idx]

train_data = TensorDataset(x_train, y_train)
test_data = TensorDataset(x_test, y_test)

train_dataloader = DataLoader(train_data, batch_size=32, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=32, shuffle=True)

# ③ 모델
model = nn.Sequential(
    nn.Linear(1, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
).to(device)

# 출력
print("학습/테스트 개수:", len(train_data), len(test_data))
print("묶음 수:", len(train_dataloader), len(test_dataloader))
xb, yb = next(iter(train_dataloader))
print("묶음 모양:", xb.shape, yb.shape)
print("모델 출력 모양:", model(xb).shape)

# ④ 손실과 옵티마이저
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# ⑤ 학습·평가 함수: fashion_mnist.py에서 복사해서 고치기
# test_loop 함수
def test_loop(dataloader, model, loss_fn):
    model.eval()
    num_batches = len(dataloader)
    test_loss = 0

    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()

    test_loss /= num_batches
    return test_loss

# train_loop 함수
def train_loop(dataloader, model, loss_fn, optimizer):
    model.train()
    total_loss = 0
    for batch, (X, y) in enumerate(dataloader):
        X = X.to(device)
        y = y.to(device)
        num_batches = len(dataloader)
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss / num_batches

before = test_loop(test_dataloader, model, loss_fn)
print("학습 전 테스트 MSE:", before)

# ⑥ 200에폭 반복
epochs = 200
train_losses, test_losses = [], []
for t in range(epochs):
    train_loss = train_loop(train_dataloader, model, loss_fn, optimizer)
    test_loss = test_loop(test_dataloader, model, loss_fn)
    train_losses.append(train_loss)
    test_losses.append(test_loss)
    if (t + 1) % 20 == 0:  
        print(f"에폭 {t+1}: 학습 MSE {train_loss:.4f} | 테스트 MSE {test_loss:.4f}")

# ⑦ 손실 곡선
os.makedirs("01_pytorch_basics/results", exist_ok=True)
x_ep = list(range(1, epochs + 1))
plt.plot(x_ep, train_losses, label="train MSE")
plt.plot(x_ep, test_losses, label="test MSE")
plt.axhline(0.01, linestyle="--", color="gray", label="noise floor 0.01")
plt.yscale("log")
plt.xlabel("epoch")
plt.ylabel("MSE")
plt.legend()
plt.savefig("01_pytorch_basics/results/mlp_regression_loss.png")
plt.close()

# ⑦ 데이터 점 + 모델 곡선
model.eval()
x_line = torch.linspace(-math.pi, math.pi, 200).reshape(-1, 1)
with torch.no_grad():
    y_line = model(x_line)
plt.scatter(x_test, y_test, s=5, label="test data")
plt.plot(x_line, y_line, color="red", label="model")
plt.plot(x_line, torch.sin(x_line), "--", color="black", label="sin(x)")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.savefig("01_pytorch_basics/results/mlp_regression_fit.png")
plt.close()