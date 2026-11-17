
import copy
from pathlib import Path
import torch
from torch import nn

torch.manual_seed(3030)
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
    "A-only": "wm_equal_a-only.pt",
    "B-only": "wm_equal_b-only.pt",
    "Mixed": "wm_equal_mixed.pt"
}

world_models = {}

for name, filename in checkpoints.items():
    wm = make_wm()
    wm.load_state_dict(
        torch.load(
            folder / filename,
            map_location="cpu",
            weights_only=True
        )
    )
    wm.eval()
    wm.requires_grad_(False)
    world_models[name] = wm


s_train = torch.rand(3000, 1) * 2 - 1
a_ref_train = policy_b(s_train)
goal_train = simulator(s_train, a_ref_train)

s_test = torch.rand(1000, 1) * 2 - 1
a_ref_test = policy_b(s_test)
goal_test = simulator(s_test, a_ref_test)


torch.manual_seed(777)
base_student = make_student()
initial_weights = copy.deepcopy(base_student.state_dict())

generator = torch.Generator().manual_seed(888)
num_steps = 1000
batch_size = 128

batch_indices = torch.randint(
    0, len(s_train),
    (num_steps, batch_size),
    generator=generator
)


def evaluate_student(student, wm):
    with torch.no_grad():
        inputs = torch.cat([s_test, goal_test], dim=1)
        action = student(inputs)

        wm_next = s_test + wm(
            torch.cat([s_test, action], dim=1)
        )

        sim_next = simulator(s_test, action)

        wm_loss = ((wm_next - goal_test) ** 2).mean()
        sim_loss = ((sim_next - goal_test) ** 2).mean()
        action_mae = (action - a_ref_test).abs().mean()

    return wm_loss.item(), sim_loss.item(), action_mae.item()


print("\n===== Controlled Cross-Policy Student Learning =====")

results = {}

for name, wm in world_models.items():

    student = make_student()
    student.load_state_dict(copy.deepcopy(initial_weights))

    optimizer = torch.optim.Adam(
        student.parameters(), lr=0.001
    )

    print(f"\n===== Training with {name} WM =====")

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
                f"WM={wm_error:.8f} | "
                f"SIM={sim_error:.8f} | "
                f"Action MAE={action_error:.6f}"
            )

    results[name] = evaluate_student(student, wm)

    torch.save(
        student.state_dict(),
        folder / f"controlled_student_{name.lower()}.pt"
    )


print("\n===== Final Comparison =====")

for name, result in results.items():
    print(
        f"{name:8s} | "
        f"WM={result[0]:.8f} | "
        f"SIM={result[1]:.8f} | "
        f"Action MAE={result[2]:.6f}"
    )

print("\nAll Controlled Student Experiments Completed!")
