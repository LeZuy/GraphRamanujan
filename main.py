import torch
import pickle
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from loader import RowSeqDataset, row_collate_fn
from model import TransformerSeq2Seq
from training import train

if __name__ == "__main__":

    with open('ramanujan_dataset_full.pkl', 'rb') as f:
        loaded_data = pickle.load(f)
        graphs = [item['graph'] for item in loaded_data]
    print(f"Loaded {len(graphs)} graphs from dataset.")
    max_nodes = max(g.number_of_nodes() for g in graphs)

    train_graphs, test_graphs = train_test_split(graphs, test_size=0.2, random_state=42, shuffle=True)
    print(f"Train set size: {len(train_graphs)}\nTest set size: {len(test_graphs)}")

    train_set = RowSeqDataset(train_graphs)
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True, collate_fn=row_collate_fn)
    test_set = RowSeqDataset(test_graphs)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=True, collate_fn=row_collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TransformerSeq2Seq(
        row_dim=max_nodes,
        d_model=128,
        nhead=4,
        num_layers=4,
        max_nodes=max_nodes
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-5
    )

    criterion = torch.nn.MSELoss(reduction="none")
    alpha = 0.05

    history = train(model, train_loader, test_loader,
                    optimizer, criterion, device,
                    epochs=50, alpha=alpha)
# Mỗi graph có:
# for item in dataset:
#     G = item['graph']           # NetworkX graph
#     n = item['n']               # Số đỉnh
#     d = item['d']               # Bậc
#     gap = item['spectral_gap']  # Khoảng phổ (TARGET)
#     quality = item['quality']   # Chất lượng
#     # ... train model của bạn