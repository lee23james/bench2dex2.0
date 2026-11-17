import torch
from torch import nn

torch.manual_seed(42)
torch.set_num_threads(2)

def simulator(s, a):
    return s + 0.5 * a + 0.1 * torch.sin(s)

def policy_a(s):
    return (0.8 * torch.tanh(2 * s)
            + 0.08 * torch.randn_like(s)).clamp(-1, 1)

def policy_b(s):
    return (-0.8 * torch.tanh(2 * s)
            + 0.08 * torch.randn_like(s)).clamp(-1, 1)

s_train = torch.rand(4000, 1) * 2 - 1
a_train = policy_a(s_train)
next_train = simulator(s_train, a_train)

s_test = torch.rand(1000, 1) * 2 - 1
a_test_a = policy_a(s_test)
a_test_b = policy_b(s_test)

next_test_a = simulator(s_test, a_test_a)
next_test_b = simulator(s_test, a_test_b)

wm = nn.Sequential(
    nn.Linear(2, 64),
    nn.Tanh(),
    nn.Linear(64, 64),
    nn.Tanh(),
    nn.Linear(64, 1)
)

def predict(s, a):
    x = torch.cat([s, a], dim=1)
    return s + wm(x)

optimizer = torch.optim.Adam(wm.parameters(), lr=0.003)

for step in range(1, 601):
    idx = torch.randint(0, len(s_train), (128,))
    pred = predict(s_train[idx], a_train[idx])
    loss = ((pred - next_train[idx]) ** 2).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 200 == 0:
        print(f"Step {step}: Train Loss={loss.item():.6f}")

def evaluate(s, a, next_state):
    with torch.no_grad():
        pred = predict(s, a)
        return ((pred - next_state) ** 2).mean().item()

print("\n===== Cross-Policy WM Transfer =====")
print("Policy A Test MSE:", evaluate(s_test, a_test_a, next_test_a))
print("Policy B Test MSE:", evaluate(s_test, a_test_b, next_test_b))
print("Mean Action Difference:", (a_test_a - a_test_b).abs().mean().item())

torch.save(wm.state_dict(), "02_world_model/wm_from_A.pt")
print("World Model saved.")
