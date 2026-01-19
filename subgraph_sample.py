import os
import argparse
import numpy as np

from util import load_data


def subgraph_sample(dataset, graph_list, border, nums=500):
    print("Sampling Data")

    out_dir = os.path.join("dataset", dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "sampling.txt")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(str(len(graph_list)) + "\n")
        for graph in graph_list:
            if graph.nodegroup == 1:
                graph.sample_list = []
                graph.unsample_list = []
                graph.sample_x = []
                n = graph.g.number_of_nodes()

                # 这里的 K 是“每张 head 图采样的子图大小”
                K = int(min(border - 1, n / 2))
                f.write(str(K) + "\n")
                graph.K = K

                for _ in range(nums):
                    sample_idx = np.random.permutation(n)
                    j = 0
                    sample_set = set()
                    wait_set = []
                    cnt = 0
                    if (len(graph.neighbors[j]) == 0):
                        j += 1
                    wait_set.append(sample_idx[j])

                    while cnt < K:
                        if len(wait_set) != 0:
                            x = wait_set.pop()
                        else:
                            break
                        while x in sample_set:
                            if len(wait_set) != 0:
                                x = wait_set.pop()
                            else:
                                cnt = K
                                break
                        sample_set.add(x)
                        cnt += 1
                        wait_set.extend(graph.neighbors[x])

                    unsample_set = set(range(n)).difference(sample_set)

                    f.write(str(len(sample_set)) + " ")
                    for x in list(sample_set):
                        f.write(str(x) + " ")
                    for x in list(unsample_set):
                        f.write(str(x) + " ")
                    f.write("\n")
            else:
                f.write("0\n")

    print(f"{dataset} Finished -> {out_path}")


def _compute_border_by_topk(graphs, K):
    nodes = np.array([g.g.number_of_nodes() for g in graphs], dtype=int)
    K = max(1, min(int(K), len(nodes)))
    sorted_nodes = np.sort(nodes)[::-1]
    border = int(sorted_nodes[K - 1])  # 第K大节点数
    return border


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=None, help="e.g. REDDIT")
    parser.add_argument("--K", type=int, default=None, help="top-K graphs as head (used to compute border)")
    parser.add_argument("--border", type=int, default=None, help="直接指定节点数阈值border（优先级高于K）")
    parser.add_argument("--nums", type=int, default=500, help="sampling rows per head graph")
    parser.add_argument("--seed", type=int, default=0)
    args, _ = parser.parse_known_args()

    # ✅ 有传 --dataset 就按单数据集跑（支持你要的 REDDIT）
    if args.dataset is not None:
        np.random.seed(args.seed)
        graphs, num_classes = load_data(args.dataset, 0)

        if args.border is not None:
            border = int(args.border)
        else:
            if args.K is None:
                raise ValueError("请提供 --K 或 --border 其中之一")
            border = _compute_border_by_topk(graphs, args.K)

        # 标记 head/tail
        head_cnt = 0
        for g in graphs:
            g.nodegroup = 1 if g.g.number_of_nodes() >= border else 0
            head_cnt += g.nodegroup

        print(f"loading data: {args.dataset}")
        print(f"# classes: {num_classes}")
        print(f"# data: {len(graphs)}")
        print(f"[INFO] K={args.K}, border={border}, head_cnt={head_cnt} (可能略大于K：因为并列border)")

        subgraph_sample(args.dataset, graphs, border, nums=args.nums)

    # ✅ 否则走你原来的批量逻辑（完全兼容旧行为）
    else:
        for dataset in ["PTC", "PROTEINS", "DD", "FRANK", "IMDBBINARY"]:
            np.random.seed(0)
            graphs, num_classes = load_data(dataset, 0)

            if dataset == "PTC":
                border = 35
            elif dataset == "PROTEINS":
                border = 50
            elif dataset == "IMDBBINARY":
                border = 25
            elif dataset == "DD":
                border = 395
            elif dataset == "FRANK":
                border = 22
            else:
                border = 50

            for g in graphs:
                if g.g.number_of_nodes() >= border:
                    g.nodegroup += 1

            subgraph_sample(dataset, graphs, border)
