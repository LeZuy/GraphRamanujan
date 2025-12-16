import torch
import os

import numpy as np

def generate_causal_mask(T, device):
    # (T, T)
    mask = torch.triu(torch.ones(T, T, device=device), diagonal=1)
    mask = mask.masked_fill(mask == 1, float('-inf'))
    return mask

def generate_padding_mask(input_seq):
    """
    input_seq: (B, T, D)
    Mask True tại các vị trí toàn-zero (padding token)
    """
    pad_mask = (input_seq.abs().sum(dim=-1) == 0)  # (B, T)
    return pad_mask

def rows_to_adjacency_torch(rows):
    """
    rows: (B, T, N)   # T có thể < N
    → Trả về adjacency (B, N, N)
    """
    B, T, N = rows.shape
    rows = torch.sigmoid(rows)
    A = torch.zeros((B, N, N), device=rows.device)
    for i in range(T):
        A[:, i, :i] = rows[:, i, :i]
    A = A + A.transpose(1, 2)
    A = A * (1 - torch.eye(N, device=rows.device).unsqueeze(0))
    return A

def rows_to_adjacency(rows):
    """
    rows: (T, N)
    returns adjacency A (T x T)
    """
    T, N = rows.shape
    assert T == N, "rows must be square (T=N=max_nodes)"
    A = np.zeros((T, T), dtype=np.float32)
    for i in range(T):
        for j in range(i):
            A[i, j] = 1.0 if rows[i, j] > 0.5 else 0.0
    A = A + A.T
    return A

def save_checkpoint(model, optimizer, epoch, val_loss, path="checkpoint.pt"):
    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "val_loss": val_loss,
    }
    torch.save(state, path)
    print(f"Checkpoint saved to {path}")

def load_model_from_checkpoint(model_class, checkpoint_path, device, *model_args, **model_kwargs):
    if not os.path.exists(checkpoint_path):
        print("No checkpoint found.")
        return None

    model = model_class(*model_args, **model_kwargs)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state"])
    model.to(device)
    model.eval()
    print(f"Loaded model from {checkpoint_path}")
    return model