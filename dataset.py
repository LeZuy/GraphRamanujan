import torch
from torch.utils.data import Dataset
import numpy as np
import networkx as nx


# --------------------------------------------------------------
# Helpers
# --------------------------------------------------------------
def reorder_graph(G, method="BFS"):
    """Return adjacency matrix reordered by BFS/DFS/degree/kcore."""
    if method == "BFS":
        # BFS from highest degree node
        start = max(G.degree, key=lambda x: x[1])[0]
        ordering = list(nx.bfs_tree(G, start).nodes())

    elif method == "DFS":
        start = max(G.degree, key=lambda x: x[1])[0]
        ordering = list(nx.dfs_tree(G, start).nodes())

    elif method == "degree_desc":
        ordering = [n for n, d in sorted(G.degree(), key=lambda x: -x[1])]

    elif method == "degree_asc":
        ordering = [n for n, d in sorted(G.degree(), key=lambda x: x[1])]

    elif method == "kcore":
        core = nx.core_number(G)
        ordering = sorted(G.nodes(), key=lambda x: (-core[x], -G.degree(x)))

    else:  # identity ordering
        ordering = list(G.nodes())

    adj = nx.to_numpy_array(G, nodelist=ordering)
    return adj


def adjacency_to_block_sequence(adj, block_size, stride):
    """
    Chia adjacency matrix thành dãy block K x K hoặc K x t
    autoregressive style: block t gồm K node mới và tất cả node cũ.
    """
    N = adj.shape[0]
    K = block_size
    blocks = []

    for start in range(0, N, stride):
        end = start + K
        if end > N:
            break

        # block adjacency: K nodes vs all previous nodes + itself
        block = adj[start:end, :end]  # shape: K × (start+K)

        # Pad block to K × K (chuẩn hoá vector)
        if block.shape[1] < K:
            pad_w = K - block.shape[1]
            block = np.pad(block, ((0, 0), (0, pad_w)), constant_values=0)

        blocks.append(block)

    return blocks  # list of ndarray K × K

class BlockSeqDataset(Dataset):
    """
    Dataset tạo ra (input_seq, target_seq), mỗi seq là:
    [block_1, block_2, ..., block_T]
    dùng để train transformer autoregressive.
    """

    def __init__(
        self,
        graphs,
        block_size=2,
        stride=2,
        ordering="BFS",
        flatten=True,
    ):
        """
        graphs      : list networkx.Graph
        block_size  : số node mỗi block K
        stride      : bước lấy block
        ordering    : BFS, DFS, kcore, degree_desc, ...
        flatten     : flatten block thành vector (K*K)
        """
        self.graphs = graphs
        self.block_size = block_size
        self.stride = stride
        self.ordering = ordering
        self.flatten = flatten

        self.samples = []  # mỗi sample là 1 sequence blocks

        for G in graphs:
            adj = reorder_graph(G, ordering)
            blocks = adjacency_to_block_sequence(
                adj, block_size=block_size, stride=stride
            )

            if flatten:
                blocks = [b.flatten() for b in blocks]

            if len(blocks) > 1:
                self.samples.append(blocks)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        blocks = self.samples[idx]  # list length T

        # Convert to tensor: shape (T, K*K)
        seq = torch.tensor(np.stack(blocks), dtype=torch.float32)

        # Target: shift 1 step
        # input:  [b1, b2, ..., b_{T-1}]
        # target: [b2, b3, ..., b_T]
        input_seq = seq[:-1]
        target_seq = seq[1:]

        return input_seq, target_seq
