import torch

def spectral_gap_torch(A):
    """
    A: (B, N, N) adjacency
    return λ2 for each graph in batch, shape (B,)
    """

    B, N, _ = A.shape

    deg = torch.sum(A, dim=-1)                # (B, N)
    L = torch.diag_embed(deg) - A             # Laplacian

    # compute all eigenvalues
    eigvals = torch.linalg.eigvalsh(L)        # (B, N)

    # algebraic connectivity = λ2
    lambda2 = eigvals[:, 1]

    return lambda2

def spectral_gap_loss(A, alpha=0.1):
    # normalized laplacian
    deg = A.sum(dim=-1)
    D_inv_sqrt = torch.diag_embed(1.0 / (deg + 1e-8).sqrt())
    L = torch.eye(A.size(-1), device=A.device) - D_inv_sqrt @ A @ D_inv_sqrt

    eigvals = torch.linalg.eigvalsh(L)
    lambda2 = eigvals[:, 1]

    # stronger signal for small lambda2
    return -torch.log(lambda2 + 1e-3).mean() * alpha

def compute_loss(pred, target, pad_mask):
    """
    pred:   (B, T, D)
    target: (B, T, D)
    pad_mask: (B, T)
    """

    loss = (pred - target) ** 2              # (B, T, D)
    loss = loss.mean(dim=-1)                # (B, T)

    loss = loss.masked_fill(pad_mask, 0.0)

    num_tokens = (~pad_mask).sum()
    loss = loss.sum() / num_tokens

    return loss
