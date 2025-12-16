import torch
from torch.utils.data import Dataset
import numpy as np
import networkx as nx

class RowSeqDataset(Dataset):
    """
    Training data:
        Input:  r1, r2, ..., r(T-1)
        Target: r2, r3, ..., r(T)
    Each row is padded max_nodes.
    """

    def __init__(self, graphs, max_nodes=None):
        self.graphs = graphs

        if max_nodes is None:
            self.max_nodes = max([g.number_of_nodes() for g in graphs])
        else:
            self.max_nodes = max_nodes

        print(f"[RowSeqDataset] max_nodes = {self.max_nodes}")

    def __len__(self):
        return len(self.graphs)

    def graph_to_row_sequence(self, G):
        """
        A = adjacency padded (max_nodes × max_nodes)
        T = max_nodes rows
        Return rows padded shape (T, max_nodes)
        """

        A = nx.to_numpy_array(G)
        N = A.shape[0]
        M = self.max_nodes

        # Pad A to M × M
        A_pad = np.zeros((M, M), dtype=np.float32)
        A_pad[:N, :N] = A

        # Mask upper triangular to enforce autoregressive structure
        # Only lower-triangular part (i > j)
        rows = np.zeros((M, M), dtype=np.float32)
        for i in range(M):
            rows[i, :i] = A_pad[i, :i]   # valid entries
            rows[i, i:] = 0             # future entries must be zero

        return rows   # shape (M, M)

    def __getitem__(self, idx):
        G = self.graphs[idx]

        rows = self.graph_to_row_sequence(G)     # (T, N)

        rows = torch.tensor(rows, dtype=torch.float32)

        # Input: r1..r(T-1)
        # Target: r2..rT
        input_seq  = rows[:-1, :]   # (T-1, N)
        target_seq = rows[1:, :]    # (T-1, N)

        return input_seq, target_seq