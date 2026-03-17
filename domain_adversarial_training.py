"""Domain Adversarial Training (DANN) 示例脚本，每行都附有注释。"""  # 模块级文档字符串，说明该脚本用途。

import torch  # 导入 PyTorch 主包，用于张量和自动求导。
import torch.nn as nn  # 导入神经网络模块，简化层和损失函数调用。
import torch.optim as optim  # 导入优化器模块，用于参数更新。
from torch.utils.data import DataLoader, TensorDataset  # 导入数据集与数据加载工具。


class GradientReversalFunction(torch.autograd.Function):  # 定义梯度反转层对应的自定义自动求导函数。
    @staticmethod  # 使用静态方法定义前向传播逻辑。
    def forward(ctx, x, lambda_):  # 前向传播接收输入特征和反转系数。
        ctx.lambda_ = lambda_  # 在上下文中保存 lambda_ 供反向传播使用。
        return x.view_as(x)  # 前向阶段不改变输入，仅按原形状返回。

    @staticmethod  # 使用静态方法定义反向传播逻辑。
    def backward(ctx, grad_output):  # 反向传播接收来自上游的梯度。
        grad_input = -ctx.lambda_ * grad_output  # 将梯度乘以 -lambda_ 实现梯度反转。
        return grad_input, None  # 返回对 x 的梯度，并声明 lambda_ 无需梯度。


class GradientReversalLayer(nn.Module):  # 封装梯度反转层为可复用的模块。
    def __init__(self, lambda_=1.0):  # 初始化时设置默认反转强度。
        super().__init__()  # 调用父类初始化。
        self.lambda_ = lambda_  # 将反转系数保存为实例属性。

    def forward(self, x):  # 定义模块前向传播。
        return GradientReversalFunction.apply(x, self.lambda_)  # 调用自定义函数实现梯度反转。


class FeatureExtractor(nn.Module):  # 定义特征提取器网络。
    def __init__(self, input_dim=20, hidden_dim=64):  # 指定输入维度和隐藏维度。
        super().__init__()  # 调用父类初始化。
        self.net = nn.Sequential(  # 使用顺序容器构建多层感知机。
            nn.Linear(input_dim, hidden_dim),  # 第一层线性映射。
            nn.ReLU(),  # 非线性激活函数。
            nn.Linear(hidden_dim, hidden_dim),  # 第二层线性映射。
            nn.ReLU(),  # 第二个非线性激活。
        )  # 顺序网络定义结束。

    def forward(self, x):  # 定义前向传播。
        return self.net(x)  # 返回提取后的特征表示。


class LabelClassifier(nn.Module):  # 定义标签分类器，用于主任务预测。
    def __init__(self, hidden_dim=64, num_classes=2):  # 指定输入特征维度和类别数。
        super().__init__()  # 调用父类初始化。
        self.fc = nn.Linear(hidden_dim, num_classes)  # 使用单层线性分类头输出类别 logits。

    def forward(self, x):  # 定义前向传播。
        return self.fc(x)  # 返回类别预测 logits。


class DomainClassifier(nn.Module):  # 定义域分类器，用于区分源域和目标域。
    def __init__(self, hidden_dim=64):  # 指定输入特征维度。
        super().__init__()  # 调用父类初始化。
        self.grl = GradientReversalLayer(lambda_=1.0)  # 插入梯度反转层以实现对抗训练。
        self.net = nn.Sequential(  # 构建域分类器网络。
            nn.Linear(hidden_dim, hidden_dim),  # 线性层映射特征。
            nn.ReLU(),  # 激活函数提升表达能力。
            nn.Linear(hidden_dim, 2),  # 输出 2 个域类别 logits（源域/目标域）。
        )  # 域分类器网络定义结束。

    def forward(self, x, lambda_):  # 定义前向传播并接收动态 lambda_。
        self.grl.lambda_ = lambda_  # 在每个 step 更新梯度反转系数。
        reversed_feature = self.grl(x)  # 对输入特征应用梯度反转层。
        return self.net(reversed_feature)  # 返回域分类 logits。


class DANN(nn.Module):  # 定义 Domain-Adversarial Neural Network 总体结构。
    def __init__(self, input_dim=20, hidden_dim=64, num_classes=2):  # 初始化各子模块。
        super().__init__()  # 调用父类初始化。
        self.feature_extractor = FeatureExtractor(input_dim, hidden_dim)  # 创建特征提取器。
        self.label_classifier = LabelClassifier(hidden_dim, num_classes)  # 创建标签分类器。
        self.domain_classifier = DomainClassifier(hidden_dim)  # 创建域分类器。

    def forward(self, x, lambda_=1.0):  # 前向传播同时输出标签与域预测。
        features = self.feature_extractor(x)  # 首先提取共享特征。
        class_logits = self.label_classifier(features)  # 用共享特征做任务分类。
        domain_logits = self.domain_classifier(features, lambda_)  # 用共享特征做域分类。
        return class_logits, domain_logits  # 返回两个头的输出。


def make_toy_dataloaders(batch_size=32):  # 构造用于演示的玩具数据加载器。
    torch.manual_seed(42)  # 固定随机种子以确保结果可复现。
    src_x = torch.randn(1024, 20) + 1.0  # 生成源域特征并加偏移。
    src_y = (src_x[:, 0] + src_x[:, 1] > 0).long()  # 依据前两维构造二分类标签。
    tgt_x = torch.randn(1024, 20) - 1.0  # 生成目标域特征并加相反偏移。
    src_dataset = TensorDataset(src_x, src_y)  # 封装源域样本与标签。
    tgt_dataset = TensorDataset(tgt_x, torch.zeros(1024, dtype=torch.long))  # 目标域仅占位标签。
    src_loader = DataLoader(src_dataset, batch_size=batch_size, shuffle=True)  # 构建源域迭代器。
    tgt_loader = DataLoader(tgt_dataset, batch_size=batch_size, shuffle=True)  # 构建目标域迭代器。
    return src_loader, tgt_loader  # 返回两个数据加载器。


def train_dann(num_epochs=5, lr=1e-3, device="cpu"):  # 定义 DANN 训练流程。
    src_loader, tgt_loader = make_toy_dataloaders()  # 获取源域和目标域数据。
    model = DANN(input_dim=20, hidden_dim=64, num_classes=2).to(device)  # 初始化模型并移动到设备。
    optimizer = optim.Adam(model.parameters(), lr=lr)  # 使用 Adam 优化器。
    class_criterion = nn.CrossEntropyLoss()  # 定义标签分类损失函数。
    domain_criterion = nn.CrossEntropyLoss()  # 定义域分类损失函数。
    total_steps = num_epochs * min(len(src_loader), len(tgt_loader))  # 计算总训练步数。
    step_count = 0  # 初始化全局步计数器。

    for epoch in range(num_epochs):  # 按 epoch 进行多轮训练。
        model.train()  # 将模型设置为训练模式。
        src_iter = iter(src_loader)  # 创建源域迭代器。
        tgt_iter = iter(tgt_loader)  # 创建目标域迭代器。
        num_batches = min(len(src_loader), len(tgt_loader))  # 对齐两个域的最小 batch 数。

        for _ in range(num_batches):  # 按 batch 执行训练更新。
            step_count += 1  # 更新当前训练步。
            p = step_count / total_steps  # 计算训练进度比例。
            lambda_ = 2.0 / (1.0 + torch.exp(torch.tensor(-10.0 * p))) - 1.0  # 按论文常用公式调度 lambda。
            lambda_ = float(lambda_)  # 将张量标量转为 Python 浮点数。

            src_x, src_y = next(src_iter)  # 读取一个源域 batch。
            tgt_x, _ = next(tgt_iter)  # 读取一个目标域 batch。
            src_x, src_y = src_x.to(device), src_y.to(device)  # 将源域数据搬到目标设备。
            tgt_x = tgt_x.to(device)  # 将目标域数据搬到目标设备。

            src_domain_labels = torch.zeros(src_x.size(0), dtype=torch.long, device=device)  # 源域标签设为 0。
            tgt_domain_labels = torch.ones(tgt_x.size(0), dtype=torch.long, device=device)  # 目标域标签设为 1。

            class_logits, src_domain_logits = model(src_x, lambda_=lambda_)  # 前向计算源域的任务与域输出。
            _, tgt_domain_logits = model(tgt_x, lambda_=lambda_)  # 前向计算目标域的域输出。

            class_loss = class_criterion(class_logits, src_y)  # 计算主任务分类损失。
            src_domain_loss = domain_criterion(src_domain_logits, src_domain_labels)  # 计算源域域分类损失。
            tgt_domain_loss = domain_criterion(tgt_domain_logits, tgt_domain_labels)  # 计算目标域域分类损失。
            domain_loss = src_domain_loss + tgt_domain_loss  # 合并域损失。
            loss = class_loss + domain_loss  # 总损失为任务损失与域损失之和。

            optimizer.zero_grad()  # 清空历史梯度。
            loss.backward()  # 反向传播计算梯度。
            optimizer.step()  # 执行一次参数更新。

        print(f"Epoch {epoch + 1}/{num_epochs}, loss={loss.item():.4f}, class_loss={class_loss.item():.4f}, domain_loss={domain_loss.item():.4f}")  # 打印当前 epoch 指标。

    return model  # 返回训练后的模型。


if __name__ == "__main__":  # 当脚本作为主程序执行时进入该分支。
    trained_model = train_dann(num_epochs=3, lr=1e-3, device="cpu")  # 运行训练示例。
    print("Training finished.")  # 输出训练完成提示。
