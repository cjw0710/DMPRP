import math
import torch
import torch.nn as nn


class PatternExpert(nn.Module):
    """
    单个“专家”，基本就是你原来的 PatternMemory 结构：
    输入:  graph_rep  (B, dim)
    输出:  h_q        (B, dim)
    """

    def __init__(self, embeddings_dimension, modelsize=64):
        super(PatternExpert, self).__init__()

        self.know_matrix = nn.Parameter(torch.FloatTensor(modelsize, modelsize))
        self.size = modelsize
        self.dim = embeddings_dimension
        self.leakyrelu = nn.LeakyReLU(0.2)

        self.Wgama = nn.Parameter(torch.FloatTensor(1, modelsize))
        self.Wbeta = nn.Parameter(torch.FloatTensor(1, modelsize))
        self.Ugama = nn.Parameter(torch.FloatTensor(embeddings_dimension, modelsize))
        self.Ubeta = nn.Parameter(torch.FloatTensor(embeddings_dimension, modelsize))

        self.M = nn.Parameter(torch.FloatTensor(modelsize, embeddings_dimension))
        self.Eta = nn.Parameter(torch.FloatTensor(modelsize, 1))

        self.reset_parameters()

    def reset_parameters(self):
        def reset(tensor):
            stdv = math.sqrt(6.0 / (tensor.size(-2) + tensor.size(-1)))
            with torch.no_grad():
                tensor.uniform_(-stdv, stdv)

        reset(self.know_matrix)
        reset(self.Wgama)
        reset(self.Wbeta)
        reset(self.Ugama)
        reset(self.Ubeta)
        reset(self.M)
        reset(self.Eta)

    def forward(self, graph_rep):
        """
        graph_rep: (B, dim)
        return:    (B, dim)
        """
        # 下面这块就是你原来 PatternMemory 的 forward 逻辑
        x_g = torch.matmul(graph_rep, self.Ugama)                      # (B, size)
        x_g = self.leakyrelu(
            torch.matmul(x_g.unsqueeze(2), self.Wgama).permute(0, 2, 1)
        )                                                              # (B, size, size)

        x_b = torch.matmul(graph_rep, self.Ubeta)                      # (B, size)
        x_b = self.leakyrelu(
            torch.matmul(x_b.unsqueeze(2), self.Wbeta).permute(0, 2, 1)
        )                                                              # (B, size, size)

        # 模式查询 + 知识矩阵
        P_q = torch.mul((x_g + 1), self.know_matrix) + x_b             # (B, size, size)

        # 投影到 embedding 维度
        H_q = self.leakyrelu(torch.matmul(P_q, self.M))                # (B, size, dim)
        h_q = H_q.permute(0, 2, 1).matmul(self.Eta).squeeze(2)         # (B, dim)

        return h_q


class PatternMemory(nn.Module):
    """
    KDEX 风格的 PatternMemory：
      - 内部有 num_experts 个 PatternExpert
      - 用一个 router 根据 graph_rep 给每个 expert 分配权重
      - 最后把专家输出按权重加权求和

    这样保持原来的构造接口：
      PatternMemory(embeddings_dimension, modelsize)
    你也可以想调专家个数，就改 num_experts 默认值。
    """

    def __init__(self, embeddings_dimension, modelsize=64, num_experts=3):
        super(PatternMemory, self).__init__()

        self.dim = embeddings_dimension
        self.size = modelsize
        self.num_experts = num_experts

        # 多个“知识多样”的专家
        self.experts = nn.ModuleList(
            [PatternExpert(embeddings_dimension, modelsize) for _ in range(num_experts)]
        )

        # 路由器：根据 graph_rep 预测每个 expert 的权重
        # 这里用一个两层 MLP，你也可以按需要加深
        self.router = nn.Sequential(
            nn.Linear(embeddings_dimension, modelsize),
            nn.ReLU(),
            nn.Linear(modelsize, num_experts)
        )

    def forward(self, graph_rep):
        """
        graph_rep: (B, dim)
        return:    (B, dim)  — 所有专家按路由权重融合后的 pattern 表示
        """
        # 1) 计算每个样本对应的专家权重
        logits = self.router(graph_rep)         # (B, num_experts)
        gate = torch.softmax(logits, dim=1)     # (B, num_experts)

        # 2) 所有专家的输出
        expert_outputs = [expert(graph_rep) for expert in self.experts]    # list of (B, dim)
        stacked = torch.stack(expert_outputs, dim=1)                       # (B, num_experts, dim)

        # 3) 按路由权重加权求和
        gate = gate.unsqueeze(2)                                           # (B, num_experts, 1)
        out = (gate * stacked).sum(dim=1)                                  # (B, dim)

        return out
