"""Local 模块：局部学习规则（Forward-Forward）雏形。

目标：验证"局部权重更新"——每层用本地 goodness 标量做局部损失，逐层独立更新，
层间 detach 切断梯度，因此不需要全局误差反向传播。

这是"BP 预训练 + 局部在线适应"混合路线的第一步：先证明局部规则本身能学习。

Forward-Forward（Hinton 2022）核心：
- 每层独立，goodness = 归一化后激活的平方和（本地标量）；
- 正样本（真实数据）应高 goodness，负样本（错误/噪声）应低 goodness；
- 更新只依赖本层激活，`torch.autograd.grad` 只算本层参数梯度，层间 detach。
"""
from . import backend as B


class FFLayer(B.nn.Module):
    """FF 层：归一化 -> 线性 -> ReLU，goodness = 激活平方和。"""

    def __init__(self, in_dim, out_dim, eps=1e-4):
        super().__init__()
        self.eps = eps
        self.fc = B.nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x):
        xn = x / (x.norm(2, dim=1, keepdim=True) + self.eps)
        return B.F.relu(self.fc(xn))

    @staticmethod
    def goodness(x):
        return (x ** 2).mean(dim=1)   # [B] 每个样本一个本地标量


class FFNet(B.nn.Module):
    """多层 Forward-Forward 网络（逐层局部更新，无全局反传）。"""

    def __init__(self, dims, threshold=2.0, lr=0.03):
        super().__init__()
        self.layers = B.nn.ModuleList(
            [FFLayer(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )
        self.threshold = threshold
        # 每层一个独立优化器：只从本层 local goodness 更新本层权重，
        # 用 Adam 自适应步长，避免手动 SGD 对梯度尺度的敏感。
        self.opts = [B.optim.Adam(layer.parameters(), lr=lr) for layer in self.layers]

    def total_goodness(self, x):
        g = 0.0
        for layer in self.layers:
            x = layer(x)
            g = g + layer.goodness(x)
        return g

    def train_step(self, x_pos, x_neg):
        """FF 局部更新：逐层独立更新，层间 detach 切断梯度（无全局反传）。"""
        h_pos, h_neg = x_pos, x_neg
        total = 0.0
        for layer, opt in zip(self.layers, self.opts):
            h_pos = layer(h_pos)
            h_neg = layer(h_neg)
            loss = (
                B.torch.log(1 + B.torch.exp(-(layer.goodness(h_pos) - self.threshold))) +
                B.torch.log(1 + B.torch.exp(layer.goodness(h_neg) - self.threshold))
            ).mean()
            total += loss.item()
            opt.zero_grad()
            # 输入已 detach，backward 只会把梯度累积到本层参数上（无全局反传）
            loss.backward()
            opt.step()
            # 切断层间计算图：下一层拿到的激活是 detach 的，看不到本层梯度
            h_pos = h_pos.detach()
            h_neg = h_neg.detach()
        return total / len(self.layers)


class FFClassifier(B.nn.Module):
    """FF 监督分类：把 one-hot 标签拼进输入，goodness 投票决定类别。

    正样本 = 输入 + 正确标签（goodness 应高），负样本 = 输入 + 错误标签（应低）。
    推理时对每个类别分别拼接 one-hot 标签测 total_goodness，取最高者为预测。
    """

    def __init__(self, in_dim, n_classes, dims, threshold=2.0, lr=0.01):
        super().__init__()
        self.n_classes = n_classes
        self.net = FFNet([in_dim + n_classes] + list(dims),
                         threshold=threshold, lr=lr)

    @staticmethod
    def _embed(y, n_classes):
        return B.F.one_hot(y, n_classes).float()

    def train_step(self, x, y):
        pos = B.torch.cat([x, self._embed(y, self.n_classes)], dim=1)
        # 错误标签：y + k (k ∈ [1, C-1]) 取模，保证 ≠ y
        k = B.torch.randint(1, self.n_classes, y.shape, device=x.device)
        wrong = (y + k) % self.n_classes
        neg = B.torch.cat([x, self._embed(wrong, self.n_classes)], dim=1)
        return self.net.train_step(pos, neg)

    @B.torch.no_grad()
    def predict(self, x):
        scores = []
        for c in range(self.n_classes):
            emb = self._embed(
                B.torch.full((x.size(0),), c, dtype=B.torch.long, device=x.device),
                self.n_classes,
            )
            scores.append(self.net.total_goodness(B.torch.cat([x, emb], dim=1)))
        return B.torch.stack(scores, dim=1).argmax(dim=1)   # [B]


if __name__ == "__main__":
    T = B.torch
    T.manual_seed(0)

    # 合成 3 类高斯 blob（真实多分类任务，非正负 toy）
    C, n_per = 3, 120
    centers = T.tensor([[1.0, 0.0], [-0.5, 0.866], [-0.5, -0.866]]) * 2.2
    X, Y = [], []
    for c in range(C):
        X.append(T.randn(n_per, 2) * 0.6 + centers[c])
        Y.append(T.full((n_per,), c, dtype=T.long))
    X = T.cat(X)
    Y = T.cat(Y)

    # 固定 train / test 划分
    idx = T.randperm(X.size(0))
    n_train = 270
    X_tr, Y_tr = X[idx[:n_train]], Y[idx[:n_train]]
    X_te, Y_te = X[idx[n_train:]], Y[idx[n_train:]]

    clf = FFClassifier(in_dim=2, n_classes=C, dims=[64, 64],
                       threshold=1.0, lr=0.01)
    acc0 = (clf.predict(X_te) == Y_te).float().mean().item()
    print(f"训练前 test 准确率 = {acc0:.1%}")

    for step in range(400):
        loss = clf.train_step(X_tr, Y_tr)
        if step % 100 == 0:
            acc = (clf.predict(X_te) == Y_te).float().mean().item()
            print(f"step {step:3d} loss={loss:.4f} test acc={acc:.1%}")

    acc = (clf.predict(X_te) == Y_te).float().mean().item()
    print(f"训练后 test 准确率 = {acc:.1%}")
    print("OK：FF 局部学习（无全局反传）完成监督分类" if acc > 0.95 else "FAIL：准确率不足")
