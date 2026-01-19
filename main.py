# -*- coding: utf-8 -*-
import argparse
import copy
import random
import sys
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from gin import GIN
from PatternMemory import PatternMemory
from util import data_split, load_data, load_sample

# 让日志写文件/重定向时也能尽量逐行刷新
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

criterion_ce = nn.CrossEntropyLoss()
criterion_cs = nn.CosineSimilarity(dim=1, eps=1e-7)


def _has_user_arg(flag: str) -> bool:
    """判断用户是否在命令行里显式传了某个参数（支持 --x y 或 --x=y）"""
    for a in sys.argv[1:]:
        if a == flag or a.startswith(flag + "="):
            return True
    return False


def f1_macro(pred: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    """macro-F1，pred/labels 一维 long tensor"""
    pred = pred.view(-1).detach().cpu().numpy()
    labels = labels.view(-1).detach().cpu().numpy()
    if pred.size == 0:
        return 0.0

    f1s = []
    for c in range(num_classes):
        tp = np.sum((pred == c) & (labels == c))
        fp = np.sum((pred == c) & (labels != c))
        fn = np.sum((pred != c) & (labels == c))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        f1s.append(f1)

    return float(np.mean(f1s))


def train_gin(args, model, device, graphs, optimizer, epoch):
    """用普通 GIN 训练（warmup/预训练）"""
    model.train()
    print(f"epoch: {epoch}", end=" ")

    loss_accum = 0.0
    minibatch_size = args.batch_size

    idx = np.arange(len(graphs))
    shuffle_idx = np.random.permutation(len(graphs))
    train_graphs = [graphs[i] for i in shuffle_idx]

    for i in range(0, len(train_graphs), minibatch_size):
        selected_idx = idx[i: i + minibatch_size]
        if len(selected_idx) == 0:
            continue

        batch_graph_h = [train_graphs[j] for j in selected_idx]
        output_h = model(batch_graph_h)
        labels_h = torch.LongTensor([g.label for g in batch_graph_h]).to(device)

        loss = criterion_ce(output_h, labels_h)

        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        loss_accum += loss.detach().cpu().item()

    average_loss = loss_accum / float(max(len(train_graphs), 1))
    print(f"loss training: {average_loss:.6f}", end=" ")
    return average_loss


@torch.no_grad()
def pass_data_iteratively_gin(model, graphs, minibatch_size: int = 128):
    """GIN 推理辅助函数"""
    model.eval()
    outputs = []
    idx = np.arange(len(graphs))

    for i in range(0, len(graphs), minibatch_size):
        sampled_idx = idx[i: i + minibatch_size]
        if len(sampled_idx) == 0:
            continue
        batch_graphs = [graphs[j] for j in sampled_idx]
        outputs.append(model(batch_graphs).detach())

    return torch.cat(outputs, dim=0) if outputs else torch.empty((0, 0))


@torch.no_grad()
def test_gin(args, model, device, graphs):
    """测试 GIN：返回 loss, acc_all, correct_head, f1_all, f1_head"""
    model.eval()
    output = pass_data_iteratively_gin(model, graphs)
    if output.numel() == 0:
        return torch.tensor(0.0, device=device), 0.0, 0, 0.0, 0.0

    pred = output.max(1, keepdim=True)[1]
    labels = torch.LongTensor([g.label for g in graphs]).to(device)

    loss = criterion_ce(output, labels)
    correct = pred.eq(labels.view_as(pred)).sum().cpu().item()
    acc = correct / float(max(len(graphs), 1))

    pred1d = pred.view(-1)
    labels1d = labels.view(-1)
    f1_all = f1_macro(pred1d, labels1d, args.num_classes)

    mask_h = torch.tensor([g.nodegroup == 1 for g in graphs], device=device, dtype=torch.bool)
    if mask_h.sum().item() > 0:
        correct_head = pred[mask_h].eq(labels[mask_h].view_as(pred[mask_h])).sum().cpu().item()
        f1_head = f1_macro(pred1d[mask_h], labels1d[mask_h], args.num_classes)
    else:
        correct_head = 0
        f1_head = 0.0

    return loss, acc, correct_head, f1_all, f1_head


def _cos_triplet_loss(query, pos, neg):
    """三元组 logistic 损失（省显存版）"""
    pos_sim = F.cosine_similarity(query, pos, dim=1, eps=1e-7)
    neg_sim = F.cosine_similarity(query, neg, dim=1, eps=1e-7)
    loss = -torch.log(torch.sigmoid(pos_sim - neg_sim) + 1e-12).mean()
    return loss


def _random_walk(neighbors, start, steps):
    """简单随机游走：返回访问到的节点序列（含起点）"""
    walk = [start]
    cur = start
    for _ in range(steps):
        nbrs = neighbors[cur]
        if not nbrs:
            break
        cur = random.choice(nbrs)
        walk.append(cur)
    return walk


def train(args, model, patmem: Optional[nn.Module], device, graphs, samples,
          optimizer, optimizer_p: Optional[optim.Optimizer], epoch):
    """
    SOLT-GIN 主训练：
      - 正常：node/subgraph/rw/dissim + 分类
      - 消融（patmem=None）：只做分类（标准 ablation）
    """
    model.train()
    if patmem is not None:
        patmem.train()

    minibatch_size = args.batch_size
    loss_accum = 0.0

    print(f"epoch: {epoch + 1}", end=" ")

    shuffle_idx = np.random.permutation(len(graphs))
    train_graphs = [graphs[i] for i in shuffle_idx]
    train_samples = [samples[i] for i in shuffle_idx]
    idx = np.arange(len(train_graphs))

    l_h = l_t = l_n = l_g = l_d = l_rw = 0.0

    for i_batch in range(0, len(train_graphs), minibatch_size):
        selected_idx = idx[i_batch: i_batch + minibatch_size]
        if len(selected_idx) == 0:
            continue

        batch_graph_h = [train_graphs[j] for j in selected_idx if train_graphs[j].nodegroup == 1]
        batch_samples_h = [train_samples[j] for j in selected_idx if train_graphs[j].nodegroup == 1]
        batch_graph_t = [train_graphs[j] for j in selected_idx if train_graphs[j].nodegroup == 0]

        n_h = len(batch_graph_h)
        n_t = len(batch_graph_t)
        n = n_h + n_t

        if n_h <= 1 or n_t == 0:
            continue

        # ------------------- Ablation: disable PatternMemory -------------------
        if patmem is None:
            graph_repre_head = model.get_graph_repre(batch_graph_h)
            output_h = model.predict(graph_repre_head)
            labels_h = torch.LongTensor([g.label for g in batch_graph_h]).to(device)
            loss_h = criterion_ce(output_h, labels_h)

            graph_repre_tail = model.get_graph_repre(batch_graph_t)
            output_t = model.predict(graph_repre_tail)
            labels_t = torch.LongTensor([g.label for g in batch_graph_t]).to(device)
            loss_t = criterion_ce(output_t, labels_t)

            loss = 2.0 * (args.alpha * loss_h + (1.0 - args.alpha) * loss_t)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            loss_accum += loss.detach().cpu().item()
            l_h += loss_h.detach().cpu().item()
            l_t += loss_t.detach().cpu().item()
            continue

        # ------------------- Normal SOLT: with PatternMemory -------------------
        embeddings_head = model.get_patterns(batch_graph_h)  # (sum_nodes_head, dim)

        gsize = np.zeros(n_h + 1, dtype=int)
        for gi, g in enumerate(batch_graph_h):
            gsize[gi + 1] = gsize[gi] + g.g.number_of_nodes()

        q_idx_all, pos_idx_all, neg_idx_all = [], [], []
        pos_rep_all, neg_rep_all = [], []

        rw_q_list, rw_pos_list, rw_neg_list = [], [], []

        for gi, graph in enumerate(batch_graph_h):
            # ---- 采样容错 ----
            slist = getattr(batch_samples_h[gi], "sample_list", [])
            ulist = getattr(batch_samples_h[gi], "unsample_list", [])
            if slist and ulist:
                idx_row = epoch % min(len(slist), len(ulist))
                graph.sample_list = slist[idx_row]
                uidx_local = ulist[idx_row]
            else:
                graph.sample_list = list(range(graph.g.number_of_nodes()))
                uidx_local = list(range(graph.g.number_of_nodes()))
            if len(getattr(graph, "sample_list", [])) == 0:
                graph.sample_list = list(range(graph.g.number_of_nodes()))

            if len(uidx_local) == 0:
                uidx_local = list(range(graph.g.number_of_nodes()))

            uidx_global = torch.tensor([gsize[gi] + u for u in uidx_local],
                                       device=device, dtype=torch.long)
            pos_rep_all.append(embeddings_head[uidx_global].sum(dim=0, keepdim=True))

            # subgraph-level neg
            for _ in range(args.n_g):
                neg = np.random.randint(n_h)
                while neg == gi or batch_graph_h[neg].g.number_of_nodes() == 0:
                    neg = np.random.randint(n_h)

                m = min(len(uidx_local), batch_graph_h[neg].g.number_of_nodes())
                perm = np.random.permutation(batch_graph_h[neg].g.number_of_nodes())
                sample_idx = torch.tensor([gsize[neg] + int(x) for x in perm[:m]],
                                          device=device, dtype=torch.long)
                neg_rep_all.append(embeddings_head[sample_idx].sum(dim=0, keepdim=True))

            # node-level triples
            for _ in range(args.n_n):
                neg = np.random.randint(n_h)
                while neg == gi or batch_graph_h[neg].g.number_of_nodes() == 0:
                    neg = np.random.randint(n_h)

                size = min(batch_graph_h[neg].g.number_of_nodes(), graph.g.number_of_nodes())
                size = min(size, args.max_triplet_size)
                if size <= 0:
                    continue

                q_idx = torch.arange(gsize[gi], gsize[gi] + size, device=device, dtype=torch.long)

                perm_pos = np.random.permutation(graph.g.number_of_nodes())
                pos_idx = torch.tensor([gsize[gi] + int(x) for x in perm_pos[:size]],
                                       device=device, dtype=torch.long)

                perm_neg = np.random.permutation(batch_graph_h[neg].g.number_of_nodes())
                neg_idx = torch.tensor([gsize[neg] + int(x) for x in perm_neg[:size]],
                                       device=device, dtype=torch.long)

                q_idx_all.append(q_idx)
                pos_idx_all.append(pos_idx)
                neg_idx_all.append(neg_idx)

            # rw triples
            if args.n_rw > 0 and args.rw_steps > 0:
                num_nodes_g = graph.g.number_of_nodes()
                if num_nodes_g > 0:
                    for _ in range(args.n_rw):
                        start_q = random.randrange(num_nodes_g)
                        walk_q_local = _random_walk(graph.neighbors, start_q, args.rw_steps)
                        if not walk_q_local:
                            continue

                        start_p = random.randrange(num_nodes_g)
                        walk_p_local = _random_walk(graph.neighbors, start_p, args.rw_steps)
                        if not walk_p_local:
                            continue

                        neg_gi = np.random.randint(n_h)
                        while neg_gi == gi or batch_graph_h[neg_gi].g.number_of_nodes() == 0:
                            neg_gi = np.random.randint(n_h)
                        neg_graph = batch_graph_h[neg_gi]
                        num_nodes_neg = neg_graph.g.number_of_nodes()
                        if num_nodes_neg <= 0:
                            continue
                        start_n = random.randrange(num_nodes_neg)
                        walk_n_local = _random_walk(neg_graph.neighbors, start_n, args.rw_steps)
                        if not walk_n_local:
                            continue

                        q_idx_rw = torch.tensor([gsize[gi] + v for v in walk_q_local],
                                                device=device, dtype=torch.long)
                        p_idx_rw = torch.tensor([gsize[gi] + v for v in walk_p_local],
                                                device=device, dtype=torch.long)
                        n_idx_rw = torch.tensor([gsize[neg_gi] + v for v in walk_n_local],
                                                device=device, dtype=torch.long)

                        rw_q_list.append(embeddings_head[q_idx_rw].mean(dim=0))
                        rw_pos_list.append(embeddings_head[p_idx_rw].mean(dim=0))
                        rw_neg_list.append(embeddings_head[n_idx_rw].mean(dim=0))

        if len(q_idx_all) == 0:
            continue

        q_idx_tensor = torch.cat(q_idx_all, dim=0)
        pos_idx_tensor = torch.cat(pos_idx_all, dim=0)
        neg_idx_tensor = torch.cat(neg_idx_all, dim=0)

        if q_idx_tensor.numel() > args.max_triplets:
            perm = torch.randperm(q_idx_tensor.numel(), device=device)[: args.max_triplets]
            q_idx_tensor = q_idx_tensor[perm]
            pos_idx_tensor = pos_idx_tensor[perm]
            neg_idx_tensor = neg_idx_tensor[perm]

        query = patmem(embeddings_head[q_idx_tensor])
        pos = embeddings_head[pos_idx_tensor]
        neg = embeddings_head[neg_idx_tensor]
        loss_n = _cos_triplet_loss(query, pos, neg)

        subgraph_rep = model.subgraph_rep(batch_graph_h)  # (n_h, dim)
        pos_rep_tensor = torch.cat(pos_rep_all, dim=0)    # (n_h, dim)
        neg_rep_tensor = torch.cat(neg_rep_all, dim=0)    # (n_h * n_g, dim)

        query_g = patmem(subgraph_rep).repeat(args.n_g, 1)
        pos_g = pos_rep_tensor.repeat(args.n_g, 1)
        neg_g = neg_rep_tensor
        loss_g = _cos_triplet_loss(query_g, pos_g, neg_g)

        if rw_q_list:
            rw_q = torch.stack(rw_q_list, dim=0)
            rw_pos = torch.stack(rw_pos_list, dim=0)
            rw_neg = torch.stack(rw_neg_list, dim=0)

            if rw_q.size(0) > args.max_triplets:
                perm = torch.randperm(rw_q.size(0), device=device)[: args.max_triplets]
                rw_q = rw_q[perm]
                rw_pos = rw_pos[perm]
                rw_neg = rw_neg[perm]

            rw_q_pat = patmem(rw_q)
            loss_rw = _cos_triplet_loss(rw_q_pat, rw_pos, rw_neg)
        else:
            loss_rw = torch.tensor(0.0, device=device)

        graph_repre_head = model.get_graph_repre(batch_graph_h)
        patterns_head = patmem(graph_repre_head)
        output_h = model.predict(graph_repre_head + patterns_head)
        labels_h = torch.LongTensor([g.label for g in batch_graph_h]).to(device)
        loss_h = criterion_ce(output_h, labels_h)

        graph_repre_tail = model.get_graph_repre(batch_graph_t)
        patterns_tail = patmem(graph_repre_tail)
        output_t = model.predict(graph_repre_tail + patterns_tail)
        labels_t = torch.LongTensor([g.label for g in batch_graph_t]).to(device)
        loss_t = criterion_ce(output_t, labels_t)

        loss_d = (
            criterion_cs(graph_repre_tail, patterns_tail).sum()
            + criterion_cs(graph_repre_head, patterns_head).sum()
        ) / float(max(n, 1))

        l_t += loss_t.detach().cpu().item()
        l_h += loss_h.detach().cpu().item()
        l_n += loss_n.detach().cpu().item()
        l_g += loss_g.detach().cpu().item()
        l_d += loss_d.detach().cpu().item()
        l_rw += loss_rw.detach().cpu().item()

        loss = (
            2.0 * (args.alpha * loss_h + (1.0 - args.alpha) * loss_t)
            + args.mu1 * loss_n
            + args.mu2 * loss_g
            + args.mu3 * loss_rw
            + args.lbd * loss_d
        )

        optimizer.zero_grad(set_to_none=True)
        if optimizer_p is not None:
            optimizer_p.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if optimizer_p is not None:
            optimizer_p.step()

        loss_accum += loss.detach().cpu().item()

    print(
        "Loss Training: {:.6f} "
        "Head: {:.6f} Tail: {:.6f} Node: {:.6f} Graph: {:.6f} RW: {:.6f} Dis: {:.6f}".format(
            loss_accum, l_h, l_t, l_n, l_g, l_rw, l_d
        )
    )
    return loss_accum


@torch.no_grad()
def pass_data_iteratively(args, model, patmem: Optional[nn.Module], graphs, device, minibatch_size: int = 128):
    """带/不带 PatternMemory 的推理辅助函数（patmem=None 即消融）"""
    model.eval()
    if patmem is not None:
        patmem.eval()

    outputs = []
    labels = []
    idx = np.arange(len(graphs))

    for i in range(0, len(graphs), minibatch_size):
        selected_idx = idx[i: i + minibatch_size]
        if len(selected_idx) == 0:
            continue

        batch_graph = [graphs[j] for j in selected_idx]
        embeddings_graph = model.get_graph_repre(batch_graph)

        if patmem is None:
            outputs.append(model.predict(embeddings_graph))
        else:
            patterns = patmem(embeddings_graph)
            outputs.append(model.predict(embeddings_graph + patterns))

        labels.append(torch.LongTensor([g.label for g in batch_graph]))

    if not outputs:
        return torch.empty((0, 0), device=device), torch.empty((0,), device=device, dtype=torch.long)

    return torch.cat(outputs, dim=0), torch.cat(labels, dim=0).to(device)


@torch.no_grad()
def test_tail_only(args, model, patmem: Optional[nn.Module], device, graphs):
    """只在 tail 图上评估：返回 loss_tail, acc_tail, correct_tail, f1_tail"""
    model.eval()
    if patmem is not None:
        patmem.eval()

    output, labels = pass_data_iteratively(args, model, patmem, graphs, device)
    if output.numel() == 0:
        return torch.tensor(0.0, device=device), 0.0, 0, 0.0

    pred = output.max(1, keepdim=True)[1]

    mask_t = torch.tensor([g.nodegroup == 0 for g in graphs], device=device, dtype=torch.bool)
    if mask_t.sum().item() == 0:
        return torch.tensor(0.0, device=device), 0.0, 0, 0.0

    loss = criterion_ce(output[mask_t], labels[mask_t])
    correct = pred[mask_t].eq(labels[mask_t].view_as(pred[mask_t])).sum().cpu().item()
    acc_tail = correct / float(mask_t.sum().item())

    pred1d = pred.view(-1)
    labels1d = labels.view(-1)
    f1_tail = f1_macro(pred1d[mask_t], labels1d[mask_t], args.num_classes)

    return loss, acc_tail, correct, f1_tail


@torch.no_grad()
def evaluate_combined(args, head_model, tail_model, patmem: Optional[nn.Module], device, graphs,
                     minibatch_size: int = 128):
    """
    SOLT 论文评测方式：
      - head: 直接用 base GNN (head_model)
      - tail: 用 SOLT (tail_model + patmem)，若 patmem=None 则退化为 tail_model
    返回：acc_all, f1_all, acc_head, f1_head, acc_tail, f1_tail
    """
    head_model.eval()
    tail_model.eval()
    if patmem is not None:
        patmem.eval()

    n = len(graphs)
    labels = torch.LongTensor([g.label for g in graphs]).to(device)
    logits_all = torch.empty((n, args.num_classes), device=device)

    idx_head = [i for i, g in enumerate(graphs) if g.nodegroup == 1]
    idx_tail = [i for i, g in enumerate(graphs) if g.nodegroup == 0]

    # head
    for i in range(0, len(idx_head), minibatch_size):
        chunk = idx_head[i:i + minibatch_size]
        batch_graphs = [graphs[j] for j in chunk]
        logits = head_model(batch_graphs)
        logits_all[torch.tensor(chunk, device=device, dtype=torch.long)] = logits

    # tail
    for i in range(0, len(idx_tail), minibatch_size):
        chunk = idx_tail[i:i + minibatch_size]
        batch_graphs = [graphs[j] for j in chunk]
        emb = tail_model.get_graph_repre(batch_graphs)
        if patmem is None:
            logits = tail_model.predict(emb)
        else:
            pat = patmem(emb)
            logits = tail_model.predict(emb + pat)
        logits_all[torch.tensor(chunk, device=device, dtype=torch.long)] = logits

    pred = logits_all.max(1, keepdim=True)[1]

    acc_all = pred.eq(labels.view_as(pred)).float().mean().item()
    f1_all = f1_macro(pred.view(-1), labels.view(-1), args.num_classes)

    mask_h = torch.tensor([g.nodegroup == 1 for g in graphs], device=device, dtype=torch.bool)
    mask_t = torch.tensor([g.nodegroup == 0 for g in graphs], device=device, dtype=torch.bool)

    if mask_h.sum().item() > 0:
        acc_h = pred[mask_h].eq(labels[mask_h].view_as(pred[mask_h])).float().mean().item()
        f1_h = f1_macro(pred.view(-1)[mask_h], labels.view(-1)[mask_h], args.num_classes)
    else:
        acc_h, f1_h = 0.0, 0.0

    if mask_t.sum().item() > 0:
        acc_t = pred[mask_t].eq(labels[mask_t].view_as(pred[mask_t])).float().mean().item()
        f1_t = f1_macro(pred.view(-1)[mask_t], labels.view(-1)[mask_t], args.num_classes)
    else:
        acc_t, f1_t = 0.0, 0.0

    return acc_all, f1_all, acc_h, f1_h, acc_t, f1_t


def main():
    parser = argparse.ArgumentParser(description="SOLT-GNN (with F1 + fixes + ablation)")

    parser.add_argument("--dataset", type=str, default="PTC")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--valid_ratio", type=float, default=0.2)

    parser.add_argument("--num_layers", type=int, default=5)
    parser.add_argument("--num_mlp_layers", type=int, default=2)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.5)

    parser.add_argument("--graph_pooling_type", type=str, default="sum", choices=["sum", "average"])
    parser.add_argument("--neighbor_pooling_type", type=str, default="sum", choices=["sum", "average", "max"])

    parser.add_argument("--learn_eps", action="store_true")
    parser.add_argument("--degree_as_tag", action="store_true")
    parser.add_argument("--l2", type=float, default=5e-4)

    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--mu1", type=float, default=1.0)
    parser.add_argument("--mu2", type=float, default=1.0)
    parser.add_argument("--mu3", type=float, default=1.0)
    parser.add_argument("--lbd", type=float, default=1e-4)

    parser.add_argument("--dm", type=int, default=64)
    parser.add_argument("--K", type=int, default=72)

    parser.add_argument("--n_n", type=int, default=1)
    parser.add_argument("--n_g", type=int, default=1)

    parser.add_argument("--n_rw", type=int, default=1)
    parser.add_argument("--rw_steps", type=int, default=5)

    parser.add_argument("--max_triplet_size", type=int, default=256)
    parser.add_argument("--max_triplets", type=int, default=8192)

    # 关键：0=消融（禁用 PatternMemory），>=1=正常（如果你的 PatternMemory 支持多专家可用）
    parser.add_argument("--num_experts", type=int, default=1)

    args = parser.parse_args()

    # ---- 数据集默认超参（只在用户没显式传参时生效）----
    user_set_bs = _has_user_arg("--batch_size")
    user_set_hd = _has_user_arg("--hidden_dim")
    user_set_seed = _has_user_arg("--seed")
    user_set_l2 = _has_user_arg("--l2")
    user_set_learn_eps = _has_user_arg("--learn_eps")

    hidden_dim = args.hidden_dim
    batch_size = args.batch_size
    seed = args.seed
    learn_eps = args.learn_eps
    l2 = args.l2

    if args.dataset == "PROTEINS":
        if not user_set_hd: hidden_dim = 32
        if not user_set_bs: batch_size = 32
        if not user_set_seed: seed = 2022
        if not user_set_learn_eps: learn_eps = False
        if not user_set_l2: l2 = 0.0

    elif args.dataset == "PTC":
        if not user_set_hd: hidden_dim = 32
        if not user_set_bs: batch_size = 32
        if not user_set_seed: seed = 0
        if not user_set_learn_eps: learn_eps = True
        if not user_set_l2: l2 = 5e-4

    elif args.dataset == "IMDBBINARY":
        if not user_set_hd: hidden_dim = 64
        if not user_set_bs: batch_size = 32
        if not user_set_seed: seed = 2020
        if not user_set_learn_eps: learn_eps = True
        if not user_set_l2: l2 = 5e-4

    elif args.dataset == "DD":
        if not user_set_hd: hidden_dim = 32
        if not user_set_bs: batch_size = 128
        if not user_set_seed: seed = 2022
        if not user_set_learn_eps: learn_eps = False
        if not user_set_l2: l2 = 0.0

    elif args.dataset == "FRANK":
        if not user_set_hd: hidden_dim = 32
        if not user_set_bs: batch_size = 128
        if not user_set_seed: seed = 2022
        if not user_set_learn_eps: learn_eps = True
        if not user_set_l2: l2 = 5e-4

    args.hidden_dim = hidden_dim
    args.batch_size = batch_size
    args.l2 = l2
    args.learn_eps = learn_eps
    args.seed = seed

    # ---- 读数据 ----
    degree_state = 0
    graphs, num_classes = load_data(args.dataset, degree_state)
    gsamples = load_sample(args.dataset)
    args.num_classes = num_classes

    # ---- head/tail 划分（按节点数排序，前 K 个 head）----
    nodes_per_graph = torch.zeros(len(graphs))
    for i, g in enumerate(graphs):
        nodes_per_graph[i] = g.g.number_of_nodes()
    _, ind = torch.sort(nodes_per_graph, descending=True)
    for i in ind[: args.K]:
        graphs[int(i)].nodegroup += 1  # head: 1

    train_graphs, valid_graphs, test_graphs, train_samples = data_split(
        graphs, gsamples, args.valid_ratio, args.test_ratio, args.seed
    )

    cnt_node = torch.zeros(2)
    for g in test_graphs:
        cnt_node[g.nodegroup] += 1

    print("The number of graphs in test set:", end=" ")
    print(f"Head: {cnt_node[1]:.0f}", end=", ")
    print(f"Tail: {cnt_node[0]:.0f}")

    times = 5
    test_record = torch.zeros(times)
    test_f1_record = torch.zeros(times)

    head_record = torch.zeros(times)
    head_f1_record = torch.zeros(times)

    tail_record = torch.zeros(times)
    tail_f1_record = torch.zeros(times)

    valid_record = torch.zeros(times)
    valid_f1_record = torch.zeros(times)

    for run_seed in range(times):
        random.seed(run_seed)
        torch.manual_seed(run_seed)
        np.random.seed(run_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(run_seed)
            torch.cuda.manual_seed_all(run_seed)
            torch.backends.cudnn.deterministic = True

        device = torch.device(f"cuda:{args.device}") if torch.cuda.is_available() else torch.device("cpu")
        print(f"Using device: {device}")

        # ------------------- 1) 训练 head 用的 base GIN -------------------
        print("Train GIN firstly for head graphs")

        head_model = GIN(
            args.num_layers,
            args.num_mlp_layers,
            train_graphs[0].node_features.shape[1],
            args.hidden_dim,
            num_classes,
            args.dropout,
            args.learn_eps,
            args.graph_pooling_type,
            args.neighbor_pooling_type,
            device,
        ).to(device)

        optimizer = optim.Adam(head_model.parameters(), lr=args.lr, weight_decay=args.l2)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

        best_valid_acc = 0.0
        best_valid_loss = float("inf")
        best_head_state = None

        patience = 0
        for epoch in range(args.epochs):
            _ = train_gin(args, head_model, device, train_graphs, optimizer, epoch)

            loss_valid, acc_valid, _, f1_valid_all, _ = test_gin(args, head_model, device, valid_graphs)
            print(f"valid loss: {loss_valid:.4f} acc: {acc_valid:.4f} f1: {f1_valid_all:.4f}")

            if loss_valid < best_valid_loss and acc_valid > best_valid_acc:
                best_valid_acc = acc_valid
                best_valid_loss = loss_valid
                best_head_state = copy.deepcopy(head_model.state_dict())
                patience = 0
            else:
                patience += 1
                if patience >= 100:
                    break

            scheduler.step()

        if best_head_state is None:
            best_head_state = copy.deepcopy(head_model.state_dict())

        # ------------------- 2) 训练 tail 用的 SOLT-GIN -------------------
        print("Train SOLTGIN for tail graphs")

        tail_model = GIN(
            args.num_layers,
            args.num_mlp_layers,
            train_graphs[0].node_features.shape[1],
            args.hidden_dim,
            num_classes,
            args.dropout,
            args.learn_eps,
            args.graph_pooling_type,
            args.neighbor_pooling_type,
            device,
        ).to(device)

        optimizer = optim.Adam(tail_model.parameters(), lr=args.lr, weight_decay=args.l2)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

        # num_experts=0 => ablation: disable PatternMemory + related losses
        if args.num_experts == 0:
            patmem = None
            opt_p = None
            args.mu1 = 0.0
            args.mu2 = 0.0
            args.mu3 = 0.0
            args.lbd = 0.0
            print("[Ablation] PatternMemory disabled (num_experts=0). Set mu1=mu2=mu3=lbd=0.")
        else:
            # 兼容 PatternMemory 可能是 2 参数构造
            try:
                patmem = PatternMemory(args.hidden_dim, args.dm, args.num_experts).to(device)
            except TypeError:
                patmem = PatternMemory(args.hidden_dim, args.dm).to(device)
            opt_p = optim.Adam(patmem.parameters(), lr=args.lr, weight_decay=args.l2)

        best_valid_acc_t = 0.0
        best_valid_loss_t = float("inf")
        best_valid_f1_t = 0.0

        best_tail_state = None
        best_patmem_state = None

        patience = 0
        for epoch in range(args.epochs):
            _ = train(args, tail_model, patmem, device, train_graphs, train_samples, optimizer, opt_p, epoch)

            loss_valid, acc_valid, _, f1_valid_tail = test_tail_only(args, tail_model, patmem, device, valid_graphs)
            print(f"valid loss: {loss_valid:.4f} acc: {acc_valid:.4f} f1: {f1_valid_tail:.4f}")

            if loss_valid < best_valid_loss_t and acc_valid > best_valid_acc_t:
                best_valid_acc_t = acc_valid
                best_valid_loss_t = loss_valid
                best_valid_f1_t = f1_valid_tail
                best_tail_state = copy.deepcopy(tail_model.state_dict())
                best_patmem_state = copy.deepcopy(patmem.state_dict()) if patmem is not None else None
                patience = 0
            else:
                patience += 1
                if patience >= 100:
                    break

            scheduler.step()

        if best_tail_state is None:
            best_tail_state = copy.deepcopy(tail_model.state_dict())

        # ------------------- 3) 用 SOLT 论文方式评估：head 用 base，tail 用 SOLT -------------------
        head_model.load_state_dict(best_head_state)
        tail_model.load_state_dict(best_tail_state)
        if patmem is not None and best_patmem_state is not None:
            patmem.load_state_dict(best_patmem_state)

        test_acc_all, test_f1_all, head_acc, head_f1, tail_acc, tail_f1 = evaluate_combined(
            args, head_model, tail_model, patmem, device, test_graphs, minibatch_size=max(1, args.batch_size)
        )

        print(
            "Seed: {} | valid(tail) acc: {:.4f} f1: {:.4f} | "
            "test(all) acc: {:.4f} f1: {:.4f} | "
            "test(head) acc: {:.4f} f1: {:.4f} | "
            "test(tail) acc: {:.4f} f1: {:.4f}".format(
                run_seed, best_valid_acc_t, best_valid_f1_t,
                test_acc_all, test_f1_all,
                head_acc, head_f1,
                tail_acc, tail_f1
            )
        )

        valid_record[run_seed] = best_valid_acc_t
        valid_f1_record[run_seed] = best_valid_f1_t

        test_record[run_seed] = test_acc_all
        test_f1_record[run_seed] = test_f1_all

        head_record[run_seed] = head_acc
        head_f1_record[run_seed] = head_f1

        tail_record[run_seed] = tail_acc
        tail_f1_record[run_seed] = tail_f1

    print("Valid(tail) mean: {:.4f}, std: {:.4f}".format(valid_record.mean().item(), valid_record.std().item()))
    print("Valid(tail) F1 mean: {:.4f}, std: {:.4f}".format(valid_f1_record.mean().item(), valid_f1_record.std().item()))

    print("Test(all) mean: {:.4f}, std: {:.4f}".format(test_record.mean().item(), test_record.std().item()))
    print("Test(all) F1 mean: {:.4f}, std: {:.4f}".format(test_f1_record.mean().item(), test_f1_record.std().item()))

    print("Head mean: {:.4f}, std: {:.4f}".format(head_record.mean().item(), head_record.std().item()))
    print("Head F1 mean: {:.4f}, std: {:.4f}".format(head_f1_record.mean().item(), head_f1_record.std().item()))

    print("Tail mean: {:.4f}, std: {:.4f}".format(tail_record.mean().item(), tail_record.std().item()))
    print("Tail F1 mean: {:.4f}, std: {:.4f}".format(tail_f1_record.mean().item(), tail_f1_record.std().item()))


if __name__ == "__main__":
    main()
