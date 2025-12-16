import torch
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

from models import TransformerSeq2Seq
from utils import rows_to_adjacency, generate_causal_mask, load_checkpoint

def sample_rows_encdec(model, max_nodes):
    """
    Autoregressive sampling for RowTransformerEncDec.
    Output: rows (1, T, N)
    """
    device = next(model.parameters()).device
    # Row 0 = all zeros (start row)
    rows = torch.zeros(1, 1, max_nodes, device=device)  # (B=1, T=1, N)

    for t in range(1, max_nodes):
        B, T, N = rows.shape
        causal_mask = generate_causal_mask(T, device)

        with torch.no_grad():
            out = model(
                rows,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=None
            )
        # predict next row (shape 1, N)
        next_row = out[:, -1, :].unsqueeze(1)  # (1,1,N)

        # enforce lower-triangular autoregressive rule:
        # future columns must be zero
        next_row[:, :, t:] = 0.0
        rows = torch.cat([rows, next_row], dim=1)
    return rows.squeeze(0).cpu().numpy()   # (T=max_nodes, N)

def generate_graph_encdec(model, max_nodes):
    print("Sampling adjacency rows...")

    rows = sample_rows_encdec(model, max_nodes)  # (T, N)

    print("Building adjacency matrix...")
    A = rows_to_adjacency(rows)

    print("Building graph...")
    G = nx.from_numpy_array(A)

    return G, A, rows

if __name__ == "__main__":
    model = load_model_from_checkpoint(
        TransformerSeq2Seq,
        "checkpoint48.pt",
        row_dim=max_nodes,
        d_model=128,
        nhead=4,
        num_layers=4,
        max_nodes=max_nodes
    )

    G, A, rows = generate_graph_encdec(model, max_nodes=max_nodes)
    stats = graph_stats(G)
    print(f"Nodes: {stats[0]}, Edges: {stats[1]}, Conectivity: {stats[2]}")
    pos = nx.kamada_kawai_layout(G)
    nx.draw(G, pos, node_size=60, width=0.5, alpha=0.2)
    plt.show()
