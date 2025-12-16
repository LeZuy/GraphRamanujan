import torch
import torch.nn as nn


class TransformerSeq2Seq(nn.Module):
    def __init__(self, row_dim, d_model=128, nhead=4, num_layers=4, dropout=0.1, max_nodes=128):
        super().__init__()

        self.row_dim = row_dim
        self.pos_emb = nn.Embedding(max_nodes, d_model)
        self.input_proj = nn.Linear(row_dim, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=4*d_model, dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=4*d_model, dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)

        self.output_proj = nn.Linear(d_model, row_dim)

    def forward(self, rows, tgt_mask=None, tgt_key_padding_mask=None):
        B, T, N = rows.shape
        device = rows.device

        x = self.input_proj(rows)
        pos = self.pos_emb(torch.arange(T, device=device)).unsqueeze(0)
        x = x + pos

        memory = self.encoder(x)       # encode previous rows
        out = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask
        )
        return self.output_proj(out)