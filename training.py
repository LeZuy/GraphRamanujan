from utils import generate_causal_mask, save_checkpoint, rows_to_adjacency_torch
from loss import compute_loss, spectral_gap_loss
import torch
import pickle

@torch.no_grad()
def evaluate(model, data_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    n_batches = 0

    for input_seq, target_seq in data_loader:
        input_seq  = input_seq.to(device)
        target_seq = target_seq.to(device)

        B, T, N = input_seq.shape
        causal_mask = generate_causal_mask(T, device)

        pred = model( input_seq, 
                    tgt_mask=causal_mask,
                    tgt_key_padding_mask=None
        )

        loss = criterion(pred, target_seq).mean()
        running_loss += loss.item()
        n_batches += 1

    return running_loss / n_batches

def train_one_epoch( model, train_loader, optimizer, criterion, device, alpha=0.05):
    model.train()
    running_loss = 0.0
    running_gap_loss = 0.0
    n_batches = 0

    for input_seq, target_seq in train_loader:
        input_seq  = input_seq.to(device)
        target_seq = target_seq.to(device)

        B, T, N = input_seq.shape
        causal_mask = generate_causal_mask(T, device)

        pred = model(
            input_seq,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=None
        )

        recon_loss = criterion(pred, target_seq).mean()

        A_pred = rows_to_adjacency_torch(pred)
        gap_loss = spectral_gap_loss(A_pred)

        loss = (1 - alpha) * recon_loss + alpha * gap_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        running_gap_loss += gap_loss.item()
        n_batches += 1

    avg_loss = running_loss / n_batches
    avg_gap_loss = running_gap_loss / n_batches

    return avg_loss, avg_gap_loss

def train(model, train_loader, test_loader, optimizer, criterion, device, epochs, alpha=0.05):
    
    history = {"train_loss": [],
            "train_gap_loss": [],
            "val_loss": [] }

    for epoch in range(epochs):
        train_loss, gap_loss = train_one_epoch(model, train_loader, optimizer,
            criterion, device, alpha )

        val_loss = evaluate(model, test_loader, criterion, device )

        history["train_loss"].append(train_loss)
        history["train_gap_loss"].append(gap_loss)
        history["val_loss"].append(val_loss)

        print(f"[TransformerSeq2Seq] Epoch {epoch+1}/{epochs} "
            f"Train loss: {train_loss:.4f} | "
            f"Gap loss: {gap_loss:.6f} | "
            f"Val loss: {val_loss:.4f}"
        )

        save_checkpoint(model, optimizer, epoch,
                        val_loss, path=f"checkpoint{epoch}.pt"
        )

    with open("history.pkl", "wb") as f:
        pickle.dump(history, f)
    
    return history