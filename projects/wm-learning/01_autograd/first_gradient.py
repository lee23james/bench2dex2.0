
import torch

# 1. 机器人当前状态
state = torch.tensor(1.0)

# 2. 我们希望机器人达到的目标状态
target = torch.tensor(1.5)

# 3. 机器人准备执行的动作
action = torch.tensor(0.2, requires_grad=True)

# 4. 学习率
lr = 0.5

# 5. 不断优化动作
for step in range(6):

    # 简化的动力学模型：预测下一状态
    next_state = state + 0.5 * action

    # 预测状态与目标状态之间的误差
    loss = (next_state - target) ** 2

    # 计算 loss 对 action 的梯度
    loss.backward()

    print(
        f"Step {step}: "
        f"action={action.item():.4f}, "
        f"next_state={next_state.item():.4f}, "
        f"loss={loss.item():.6f}, "
        f"gradient={action.grad.item():.4f}"
    )

    # 根据梯度更新动作
    with torch.no_grad():
        action -= lr * action.grad

    # 清空梯度，准备下一轮计算
    action.grad.zero_()
