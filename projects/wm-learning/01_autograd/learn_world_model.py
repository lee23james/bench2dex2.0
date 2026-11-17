
import torch
import torch.nn as nn

torch.manual_seed(42)
torch.set_num_threads(2)

# ========================================
# 1. 模拟一个真实的环境
# ========================================

def simulator(state, action):
    """
    这个函数模拟真实环境。
    World Model 并不知道这个函数内部的公式。
    """
    next_state = state + 0.5 * action + 0.1 * torch.sin(state)
    return next_state


# ========================================
# 2. 收集训练数据
# ========================================

N = 3000

states = torch.rand(N, 1) * 4 - 2
actions = torch.rand(N, 1) * 2 - 1

next_states = simulator(states, actions)

# 划分训练集和测试集
indices = torch.randperm(N)

train_idx = indices[:2400]
test_idx = indices[2400:]

s_train = states[train_idx]
a_train = actions[train_idx]
next_train = next_states[train_idx]

s_test = states[test_idx]
a_test = actions[test_idx]
next_test = next_states[test_idx]

print("训练数据数量:", len(s_train))
print("测试数据数量:", len(s_test))


# ========================================
# 3. 定义 World Model 神经网络
# ========================================

model = nn.Sequential(
    nn.Linear(2, 32),
    nn.Tanh(),
    nn.Linear(32, 32),
    nn.Tanh(),
    nn.Linear(32, 1)
)

# 模型预测状态变化量
def predict_next(state, action):
    x = torch.cat([state, action], dim=1)
    delta = model(x)
    return state + delta


# ========================================
# 4. 训练 World Model
# ========================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.003
)

print("\n开始训练 World Model...")

for step in range(1, 501):

    # 随机选择一批训练数据
    idx = torch.randint(0, len(s_train), (128,))

    predicted = predict_next(
        s_train[idx],
        a_train[idx]
    )

    loss = ((predicted - next_train[idx]) ** 2).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        with torch.no_grad():
            test_pred = predict_next(s_test, a_test)
            test_loss = ((test_pred - next_test) ** 2).mean()

        print(
            f"Step {step}: "
            f"Train Loss={loss.item():.6f}, "
            f"Test Loss={test_loss.item():.6f}"
        )


# ========================================
# 5. 测试 World Model 的预测能力
# ========================================

print("\n===== 预测测试 =====")

with torch.no_grad():
    s = torch.tensor([[1.0]])
    a = torch.tensor([[0.2]])

    true_next = simulator(s, a)
    predicted_next = predict_next(s, a)

    print("当前状态:", s.item())
    print("执行动作:", a.item())
    print("真实下一状态:", true_next.item())
    print("模型预测状态:", predicted_next.item())


# ========================================
# 6. 冻结模型，计算动作梯度
# ========================================

print("\n===== 动作梯度测试 =====")

for param in model.parameters():
    param.requires_grad_(False)

s = torch.tensor([[1.0]])
a = torch.tensor([[0.2]], requires_grad=True)
target = torch.tensor([[1.5]])

predicted_next = predict_next(s, a)
goal_loss = ((predicted_next - target) ** 2).mean()

goal_loss.backward()

print("预测下一状态:", predicted_next.item())
print("目标状态:", target.item())
print("动作梯度:", a.grad.item())

print("\n实验完成！")


print("\n===== Frozen WM: Optimize Action =====")

model.eval()

state_opt = torch.tensor([[1.0]])
target_opt = torch.tensor([[1.5]])
action_opt = torch.tensor([[0.2]], requires_grad=True)

action_optimizer = torch.optim.SGD([action_opt], lr=0.8)

for step in range(16):
    action_optimizer.zero_grad()

    wm_next = predict_next(state_opt, action_opt)
    wm_loss = ((wm_next - target_opt) ** 2).mean()

    wm_loss.backward()

    with torch.no_grad():
        sim_next = simulator(state_opt, action_opt)
        sim_loss = ((sim_next - target_opt) ** 2).mean()

        print(
            f"{step:02d} | action={action_opt.item():.4f} | "
            f"WM={wm_next.item():.4f} | SIM={sim_next.item():.4f} | "
            f"WM_loss={wm_loss.item():.6f} | "
            f"SIM_loss={sim_loss.item():.6f} | "
            f"grad={action_opt.grad.item():.4f}"
        )

    action_optimizer.step()

with torch.no_grad():
    final_wm = predict_next(state_opt, action_opt)
    final_sim = simulator(state_opt, action_opt)

    print("\n===== Final Result =====")
    print("Final Action:", action_opt.item())
    print("World Model prediction:", final_wm.item())
    print("Simulator result:", final_sim.item())
    print("Target:", target_opt.item())

print("\n===== Training Policy with Frozen WM =====")

for param in model.parameters():
    param.requires_grad_(False)

model.eval()

policy = nn.Sequential(
    nn.Linear(2, 64),
    nn.Tanh(),
    nn.Linear(64, 64),
    nn.Tanh(),
    nn.Linear(64, 1),
    nn.Tanh()
)

policy_optimizer = torch.optim.Adam(policy.parameters(), lr=0.003)

def make_batch(n):
    s = torch.rand(n, 1) * 2 - 1
    a_ref = torch.rand(n, 1) * 1.4 - 0.7

    with torch.no_grad():
        goal = simulator(s, a_ref)

    return s, goal

test_s, test_g = make_batch(256)

def evaluate_policy():
    with torch.no_grad():
        a = policy(torch.cat([test_s, test_g], dim=1))
        wm_loss = ((predict_next(test_s, a) - test_g) ** 2).mean()
        sim_loss = ((simulator(test_s, a) - test_g) ** 2).mean()

    return wm_loss.item(), sim_loss.item()

print("Before Training:", evaluate_policy())

for step in range(1, 501):
    s, goal = make_batch(128)

    a = policy(torch.cat([s, goal], dim=1))
    predicted_next = predict_next(s, a)
    loss = ((predicted_next - goal) ** 2).mean()

    policy_optimizer.zero_grad()
    loss.backward()
    policy_optimizer.step()

    if step % 100 == 0:
        wm_error, sim_error = evaluate_policy()

        print(
            f"Step {step:03d} | "
            f"WM Loss={wm_error:.6f} | "
            f"SIM Loss={sim_error:.6f}"
        )

print("After Training:", evaluate_policy())

print("\n===== Test Policy on Different Goals =====")

new_states = torch.tensor([[-0.8], [0.0], [0.8]])
reference_actions = torch.tensor([[0.5], [-0.3], [0.6]])

with torch.no_grad():
    goals = simulator(new_states, reference_actions)
    inputs = torch.cat([new_states, goals], dim=1)
    predicted_actions = policy(inputs)
    actual_next_states = simulator(new_states, predicted_actions)

for i in range(len(new_states)):
    print(
        f"Task {i+1}: "
        f"State={new_states[i].item():.3f}, "
        f"Goal={goals[i].item():.3f}, "
        f"Action={predicted_actions[i].item():.3f}, "
        f"Actual Next={actual_next_states[i].item():.3f}"
    )

print("\n===== 3-Step Imagined Rollout =====")

state = torch.tensor([[0.0]])
goals = torch.tensor([0.15, 0.30, 0.45]).view(3, 1, 1)

total_loss = torch.zeros(())
policy_optimizer.zero_grad()

for t in range(3):
    goal = goals[t]

    action = policy(torch.cat([state, goal], dim=1))
    state = predict_next(state, action)

    step_loss = ((state - goal) ** 2).mean()
    total_loss = total_loss + step_loss

    print(
        f"t={t} | action={action.item():.4f} | "
        f"state={state.item():.4f} | goal={goal.item():.4f}"
    )

total_loss.backward()

print("Total WM Loss:", total_loss.item())
print(
    "Policy gradient norm:",
    policy[0].weight.grad.norm().item()
)

with torch.no_grad():
    sim_state = torch.tensor([[0.0]])
    sim_total_loss = 0.0

    for t in range(3):
        goal = goals[t]
        action = policy(torch.cat([sim_state, goal], dim=1))
        sim_state = simulator(sim_state, action)
        sim_total_loss += ((sim_state - goal) ** 2).mean().item()

print("Total Simulator Loss:", sim_total_loss)

print("\n===== Multi-step Policy Optimization =====")

def trajectory_loss(dynamics):
    s = torch.tensor([[0.0]])
    total = torch.zeros(())

    for t in range(3):
        goal = goals[t]
        a = policy(torch.cat([s, goal], dim=1))
        s = dynamics(s, a)
        total = total + ((s - goal) ** 2).mean()

    return total


bptt_optimizer = torch.optim.Adam(
    policy.parameters(), lr=0.0005
)

with torch.no_grad():
    print("Before WM:", trajectory_loss(predict_next).item())
    print("Before SIM:", trajectory_loss(simulator).item())

for step in range(1, 101):
    bptt_optimizer.zero_grad()

    loss = trajectory_loss(predict_next)
    loss.backward()
    bptt_optimizer.step()

    if step % 20 == 0:
        with torch.no_grad():
            wm_loss = trajectory_loss(predict_next).item()
            sim_loss = trajectory_loss(simulator).item()

        print(
            f"Step {step:03d} | "
            f"WM Loss={wm_loss:.8f} | "
            f"SIM Loss={sim_loss:.8f}"
        )


print("\n===== Diagnose WM vs Simulator =====")

with torch.no_grad():
    wm_state = torch.tensor([[0.0]])
    sim_state = torch.tensor([[0.0]])

    for t in range(3):
        goal = goals[t]

        wm_action = policy(torch.cat([wm_state, goal], dim=1))
        sim_action = policy(torch.cat([sim_state, goal], dim=1))

        wm_state = predict_next(wm_state, wm_action)
        sim_state = simulator(sim_state, sim_action)

        state_gap = torch.abs(wm_state - sim_state)

        print(
            f"t={t} | "
            f"WM Action={wm_action.item():.5f} | "
            f"SIM Action={sim_action.item():.5f} | "
            f"WM State={wm_state.item():.5f} | "
            f"SIM State={sim_state.item():.5f} | "
            f"Gap={state_gap.item():.6f}"
        )

print("\n===== Compare Action Gradients =====")

s = torch.tensor([[0.0]])

a = policy(torch.cat([s, goals[0]], dim=1))
a = a.detach().requires_grad_(True)

wm_next = predict_next(s, a)
sim_next = simulator(s, a)

wm_grad = torch.autograd.grad(wm_next, a)[0]
sim_grad = torch.autograd.grad(sim_next, a)[0]

print("Action:", a.item())
print("WM Next State:", wm_next.item())
print("SIM Next State:", sim_next.item())
print("WM Gradient:", wm_grad.item())
print("SIM Gradient:", sim_grad.item())

print("\n===== Compare Goal Loss Gradients =====")

wm_goal_loss = ((predict_next(s, a) - goals[0]) ** 2).mean()
sim_goal_loss = ((simulator(s, a) - goals[0]) ** 2).mean()

wm_goal_grad = torch.autograd.grad(wm_goal_loss, a)[0]
sim_goal_grad = torch.autograd.grad(sim_goal_loss, a)[0]

print("WM Goal Loss:", wm_goal_loss.item())
print("SIM Goal Loss:", sim_goal_loss.item())
print("WM Goal Gradient:", wm_goal_grad.item())
print("SIM Goal Gradient:", sim_goal_grad.item())


print("\n===== Gradient Direction Test =====")

new_goal = torch.tensor([[0.146]])

wm_loss_new = ((predict_next(s, a) - new_goal) ** 2).mean()
sim_loss_new = ((simulator(s, a) - new_goal) ** 2).mean()

wm_grad_new = torch.autograd.grad(wm_loss_new, a)[0]
sim_grad_new = torch.autograd.grad(sim_loss_new, a)[0]

print("New Goal:", new_goal.item())
print("WM Goal Gradient:", wm_grad_new.item())
print("SIM Goal Gradient:", sim_grad_new.item())


print("\n===== Verify Gradient Directions =====")

lr_test = 0.5

with torch.no_grad():
    a_wm = a - lr_test * wm_grad_new
    a_sim = a - lr_test * sim_grad_new

    for name, action_test in [
        ("Original", a),
        ("WM-guided", a_wm),
        ("SIM-guided", a_sim),
    ]:
        next_state = simulator(s, action_test)
        loss = ((next_state - new_goal) ** 2).mean()

        print(
            f"{name:12s} | "
            f"Action={action_test.item():.6f} | "
            f"SIM Loss={loss.item():.10f}"
        )
