
import copy
from pathlib import Path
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

def make_wm():
    return nn.Sequential(
        nn.Linear(2, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, 1)
    )

folder = Path(__file__).resolve().parent
checkpoint = folder / "wm_from_A.pt"

wm_frozen = make_wm()
wm_frozen.load_state_dict(
    torch.load(checkpoint, map_location="cpu", weights_only=True)
)
wm_frozen.eval()
wm_frozen.requires_grad_(False)

wm_resume = copy.deepcopy(wm_frozen)
wm_resume.requires_grad_(True)

s_test = torch.rand(1000, 1) * 2 - 1
a_test_a = policy_a(s_test)
a_test_b = policy_b(s_test)

def evaluate(name, model):
    print(f"\n===== {name} =====")

    for label, actions in [("A", a_test_a), ("B", a_test_b)]:
        a = actions.detach().clone().requires_grad_(True)
        pred = s_test + model(torch.cat([s_test, a], dim=1))
        true = simulator(s_test, a)

        mse = ((pred - true) ** 2).mean()
        grad = torch.autograd.grad(pred.sum(), a)[0]
        grad_mae = (grad - 0.5).abs().mean()

        print(
            f"Policy {label} | "
            f"State MSE={mse.item():.8f} | "
            f"Gradient MAE={grad_mae.item():.6f}"
        )

evaluate("Frozen WM", wm_frozen)

s_b = torch.rand(512, 1) * 2 - 1
a_b = policy_b(s_b)
next_b = simulator(s_b, a_b)

optimizer = torch.optim.Adam(wm_resume.parameters(), lr=0.001)

for step in range(1, 201):
    idx = torch.randint(0, len(s_b), (128,))

    pred = s_b[idx] + wm_resume(
        torch.cat([s_b[idx], a_b[idx]], dim=1)
    )
    loss = ((pred - next_b[idx]) ** 2).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"Resume Step {step}: Loss={loss.item():.8f}")

wm_resume.eval()
evaluate("Resume WM", wm_resume)

torch.save(
    wm_resume.state_dict(),
    folder / "wm_resumed_on_B.pt"
)

print("\n===== Mixed A+B Training =====")

wm_mix = copy.deepcopy(wm_frozen)
wm_mix.requires_grad_(True)

s_a = torch.rand(512, 1) * 2 - 1
a_a = policy_a(s_a)
next_a = simulator(s_a, a_a)

optimizer_mix = torch.optim.Adam(wm_mix.parameters(), lr=0.001)

for step in range(1, 201):
    idx_a = torch.randint(0, len(s_a), (64,))
    idx_b = torch.randint(0, len(s_b), (64,))

    s_batch = torch.cat([s_a[idx_a], s_b[idx_b]], dim=0)
    a_batch = torch.cat([a_a[idx_a], a_b[idx_b]], dim=0)
    next_batch = torch.cat([next_a[idx_a], next_b[idx_b]], dim=0)

    pred = s_batch + wm_mix(torch.cat([s_batch, a_batch], dim=1))
    loss = ((pred - next_batch) ** 2).mean()

    optimizer_mix.zero_grad()
    loss.backward()
    optimizer_mix.step()

    if step % 100 == 0:
        print(f"Mixed Step {step}: Loss={loss.item():.8f}")

wm_mix.eval()
evaluate("Mixed A+B WM", wm_mix)

torch.save(wm_mix.state_dict(), folder / "wm_mixed_AB.pt")
