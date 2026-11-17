
import copy
from pathlib import Path
import torch
from torch import nn

torch.manual_seed(2026)
torch.set_num_threads(2)

def simulator(s, a):
    return s + 0.5 * a + 0.1 * torch.sin(s)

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

def make_student():
    return nn.Sequential(
        nn.Linear(2, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, 1),
        nn.Tanh()
    )

folder = Path(__file__).resolve().parent

checkpoints = {
    "Frozen": "wm_from_A.pt",
    "Resume": "wm_resumed_on_B.pt",
    "Mixed": "wm_mixed_AB.pt"
}

world_models = {}

for name, filename in checkpoints.items():
    wm = make_wm()
    path = folder / filename

    wm.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)
    )

    wm.eval()
    wm.requires_grad_(False)

    world_models[name] = wm


# Generate fixed Policy B tasks

s_all = torch.rand(4000, 1) * 2 - 1
a_ref_all = policy_b(s_all)
goal_all = simulator(s_all, a_ref_all)

indices = torch.randperm(4000)

train_idx = indices[:3000]
test_idx = indices[3000:]

s_train = s_all[train_idx]
goal_train = goal_all[train_idx]

s_test = s_all[test_idx]
goal_test = goal_all[test_idx]
a_ref_test = a_ref_all[test_idx]


# Create identical Student initialization

torch.manual_seed(777)

base_student = make_student()
initial_weights = copy.deepcopy(base_student.state_dict())


# Use identical training batches

torch.manual_seed(888)

num_steps = 1000
batch_size = 128

batch_indices = torch.randint(
    0, len(s_train),
    (num_steps, batch_size)
)


def evaluate_student(student, wm):
    with torch.no_grad():
        a = student(torch.cat([s_test, goal_test], dim=1))

        wm_next = s_test + wm(
            torch.cat([s_test, a], dim=1)
        )

        sim_next = simulator(s_test, a)

        wm_loss = ((wm_next - goal_test) ** 2).mean()
        sim_loss = ((sim_next - goal_test) ** 2).mean()
        action_mae = (a - a_ref_test).abs().mean()

    return (
        wm_loss.item(),
        sim_loss.item(),
        action_mae.item()
    )


print("\n===== Cross-Policy Student Learning =====")

for name, wm in world_models.items():

    student = make_student()
    student.load_state_dict(copy.deepcopy(initial_weights))

    optimizer = torch.optim.Adam(
        student.parameters(), lr=0.001
    )

    print(f"\n===== Training Student with {name} WM =====")

    for step in range(1, num_steps + 1):

        idx = batch_indices[step - 1]

        s = s_train[idx]
        goal = goal_train[idx]

        action = student(torch.cat([s, goal], dim=1))

        predicted_next = s + wm(
            torch.cat([s, action], dim=1)
        )

        loss = ((predicted_next - goal) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 200 == 0:
            wm_error, sim_error, action_error = evaluate_student(
                student, wm
            )

            print(
                f"Step {step:04d} | "
                f"WM Loss={wm_error:.8f} | "
                f"SIM Loss={sim_error:.8f} | "
                f"Action MAE={action_error:.6f}"
            )

    final_result = evaluate_student(student, wm)

    print(
        f"\n{name} Final Result | "
        f"WM={final_result[0]:.8f} | "
        f"SIM={final_result[1]:.8f} | "
        f"Action MAE={final_result[2]:.6f}"
    )

    torch.save(
        student.state_dict(),
        folder / f"student_{name.lower()}.pt"
    )

print("\nAll Student Experiments Completed!")
