import torch
import torch.nn as nn
import torch.nn.functional as F


class GatingNetwork(nn.Module):
    """
    高级 gating network，用于混合两个模型的预测分布。
    输入: 每个模型的预测分布拼接 [batch, 4] (2 + 2)
    输出: softmax 权重 [batch, 2]
    """

    def __init__(self, input_dim=4, hidden_dim=256, dropout=0.1):
        super().__init__()
        # 输入归一化
        self.norm = nn.LayerNorm(input_dim)

        # 两层残差 MLP
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 2)  # 固定输出两个权重
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.norm(x)
        h = self.relu(self.fc1(x))
        h = self.dropout(h)
        h = self.relu(self.fc2(h) + h)  # 残差连接
        logits = self.fc_out(h)
        weights = F.softmax(logits, dim=1)  # 输出权重
        return weights

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path, map_location=None):
        self.load_state_dict(torch.load(path, map_location=map_location))
        self.eval()

def get_model_and_optimizer(input_dim):
    gate_net = GatingNetwork(input_dim)
    optimizer = torch.optim.Adam(gate_net.parameters(), lr=1e-5)
    criterion = nn.CrossEntropyLoss()
    return gate_net, optimizer, criterion
