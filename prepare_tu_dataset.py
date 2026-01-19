import argparse
import os
from collections import defaultdict

def _read_int_lines(path):
    out = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(int(line))
    return out

def _read_edge_pairs(path):
    pairs = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            line = line.replace(",", " ")
            parts = line.split()
            if len(parts) >= 2:
                pairs.append((int(parts[0]), int(parts[1])))
    return pairs

def _auto_detect_prefix(raw_dir):
    for fn in os.listdir(raw_dir):
        if fn.endswith("_A.txt"):
            return fn[:-len("_A.txt")]
    return None

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_dir", type=str, required=True, help="folder contains <PREFIX>_A.txt etc.")
    p.add_argument("--out_name", type=str, required=True, help="dataset folder name + output txt name")
    p.add_argument("--raw_prefix", type=str, default=None, help="e.g. REDDIT-BINARY (auto-detect if omitted)")
    args = p.parse_args()

    raw_dir = args.raw_dir
    prefix = args.raw_prefix or _auto_detect_prefix(raw_dir)
    if prefix is None:
        raise FileNotFoundError(f"Cannot find '*_A.txt' in {raw_dir}")

    a_path = os.path.join(raw_dir, f"{prefix}_A.txt")
    ind_path = os.path.join(raw_dir, f"{prefix}_graph_indicator.txt")
    lab_path = os.path.join(raw_dir, f"{prefix}_graph_labels.txt")

    for pth in [a_path, ind_path, lab_path]:
        if not os.path.exists(pth):
            raise FileNotFoundError(f"Missing file: {pth}")

    graph_indicator = _read_int_lines(ind_path)  # per-node graph id, starts from 1
    raw_labels = _read_int_lines(lab_path)       # per-graph label (often -1/1)

    # map labels -> 0..C-1 (more robust)
    uniq = sorted(set(raw_labels))
    lab_map = {v: i for i, v in enumerate(uniq)}
    graph_labels = [lab_map[v] for v in raw_labels]

    num_nodes = len(graph_indicator)
    num_graphs = len(graph_labels)

    nodes_in_graph = defaultdict(list)
    for global0, gid in enumerate(graph_indicator):
        nodes_in_graph[gid].append(global0)

    edges_by_graph = defaultdict(set)
    for (u1, v1) in _read_edge_pairs(a_path):
        gu, gv = u1 - 1, v1 - 1
        if gu < 0 or gv < 0 or gu >= num_nodes or gv >= num_nodes:
            continue
        gid_u = graph_indicator[gu]
        gid_v = graph_indicator[gv]
        if gid_u != gid_v:
            continue
        a, b = (gu, gv) if gu <= gv else (gv, gu)
        if a != b:
            edges_by_graph[gid_u].add((a, b))

    out_dir = os.path.join("dataset", args.out_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.out_name}.txt")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(str(num_graphs) + "\n")
        for gid in range(1, num_graphs + 1):
            globals0 = nodes_in_graph.get(gid, [])
            n = len(globals0)
            label = int(graph_labels[gid - 1])

            g2l = {g: i for i, g in enumerate(globals0)}
            adj = [set() for _ in range(n)]

            for (a, b) in edges_by_graph.get(gid, set()):
                if a in g2l and b in g2l:
                    la, lb = g2l[a], g2l[b]
                    adj[la].add(lb)
                    adj[lb].add(la)

            f.write(f"{n} {label}\n")
            # no node labels in REDDIT-BINARY -> use degree as tag
            for i in range(n):
                neigh = sorted(adj[i])
                deg = len(neigh)
                if deg == 0:
                    f.write(f"{deg} 0\n")
                else:
                    f.write(f"{deg} {deg} " + " ".join(map(str, neigh)) + "\n")

    print(f"[OK] Detected TU prefix: {prefix}")
    print(f"[OK] Wrote: {out_path}")

if __name__ == "__main__":
    main()
