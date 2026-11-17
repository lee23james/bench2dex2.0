
import torch
from torch import nn

torch.manual_seed(123)
torch.set_num_threads(2)

def simulator(s, a):
    return s + 0.5 * a + 0.1 * torch.sin(s)

def policy_a(s):
    return (0.8 * torch.tanh(2 * s)
            + 0.08 * torch.randn_like(s)).clamp(-1, 1)

def policy_b(s):
    return (-0.8 * torch.tanh(2 * s)
            + 0.08 * torch.randn_like(s)).clamp(-1, 1)

wm = nn.Sequential(
    nn.Linear(2, 64),
    nn.Tanh(),
    nn.Linear(64, 64),
    nn.Tanh(),
    nn.Linear(64, 1)
)

wm.load_state_dict(
    torch.load("02_world_model/wm_from_A.pt", map_location="cpu", weights_only=True)
)

wm.eval()

for p in wm.parameters():
    p.requires_grad_(False)

def predict(s, a):
    x = torch.cat([s, a], dim=1)
    return s + wm(x)

test_states = torch.rand(1000, 1) * 2 - 1

def evaluate(name, policy_fn):
    s = test_states
    a = policy_fn(s).detach().requires_grad_(True)

    wm_next = predict(s, a)
    sim_next = simulator(s, a)

    wm_grad = torch.autograd.grad(
        wm_next.sum(), a
    )[0]

    sim_grad = torch.autograd.grad(
        sim_next.sum(), a
    )[0]

    state_mse = ((wm_next - sim_next) ** 2).mean()
    grad_mae = (wm_grad - sim_grad).abs().mean()

    print(f"\n===== Policy {name} =====")
    print("State MSE:", state_mse.item())
    print("WM Gradient Mean:", wm_grad.mean().item())
    print("SIM Gradient Mean:", sim_grad.mean().item())
    print("Gradient MAE:", grad_mae.item())

evaluate("A", policy_a)
evaluate("B", policy_b)
