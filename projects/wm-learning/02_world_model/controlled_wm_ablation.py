
import copy
from pathlib import Path
import torch
from torch import nn

torch.manual_seed(2027)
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

base = make_wm()
base.load_state_dict(
    torch.load(
        folder / "wm_from_A.pt",
        map_location="cpu",
        weights_only=True
    )
)

base_state = copy.deepcopy(base.state_dict())
base.eval()

s_a = torch.rand(1024, 1) * 2 - 1
a_a = policy_a(s_a)
next_a = simulator(s_a, a_a)

s_b = torch.rand(1024, 1) * 2 - 1
a_b = policy_b(s_b)
next_b = simulator(s_b, a_b)

s_test = torch.rand(1000, 1) * 2 - 1
a_test_a = policy_a(s_test)
a_test_b = policy_b(s_test)

next_test_a = simulator(s_test, a_test_a)
next_test_b = simulator(s_test, a_test_b)


def evaluate(model):
    results = {}

    for name, action, target in [
        ("A", a_test_a, next_test_a),
        ("B", a_test_b, next_test_b)
    ]:
        a = action.detach().clone().requires_grad_(True)

        pred = s_test + model(torch.cat([s_test, a], dim=1))
        mse = ((pred - target) ** 2).mean()

        grad = torch.autograd.grad(pred.sum(), a)[0]
        grad_mae = (grad - 0.5).abs().mean()

        results[name] = (mse.item(), grad_mae.item())

    return results


def train_model(name, mode):
    model = make_wm()
    model.load_state_dict(copy.deepcopy(base_state))

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    generator = torch.Generator().manual_seed(100 + len(name))

    for step in range(200):

        if mode == "Mixed":
            idx_a = torch.randint(
                0, 512, (64,), generator=generator
            )
            idx_b = torch.randint(
                0, 512, (64,), generator=generator
            )

            s = torch.cat([s_a[idx_a], s_b[idx_b]], dim=0)
            a = torch.cat([a_a[idx_a], a_b[idx_b]], dim=0)
            target = torch.cat(
                [next_a[idx_a], next_b[idx_b]], dim=0
            )

        else:
            if mode == "A-only":
                states, actions, targets = s_a, a_a, next_a
            else:
                states, actions, targets = s_b, a_b, next_b

            idx = torch.randint(
                0, 1024, (128,), generator=generator
            )

            s = states[idx]
            a = actions[idx]
            target = targets[idx]

        pred = s + model(torch.cat([s, a], dim=1))
        loss = ((pred - target) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    return model


print("\n===== Controlled WM Ablation =====")

print("\nFrozen WM:", evaluate(base))

models = {}

for name in ["A-only", "B-only", "Mixed"]:
    print(f"\nTraining {name}...")

    model = train_model(name, name)
    models[name] = model

    print(name, evaluate(model))

    torch.save(
        model.state_dict(),
        folder / f"wm_equal_{name.lower()}.pt"
    )

print("\nAll Controlled Experiments Completed!")
