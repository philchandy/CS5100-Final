from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import random
from student_project.feature_selection import apply_encoder, fit_encoder


def prepare_transformer(
        outer_train_raw,
        outer_test_raw,
        y_outer_train,
        y_outer_test,
        selected_features,
        val_size=0.2,
        split_seed=42,
        batch_size=32,
):
    '''
    
    Prepare encoded train, validation, and test data for the transformer.
    Split the outer training data into train and validation sets, fit the
    encoder on the training split only, and apply it to validation and test.
    Return the encoded splits, labels, and batch size.
    '''

    X_in_train_raw, X_in_val_raw, y_train, y_val = train_test_split(
        outer_train_raw,
        y_outer_train,
        test_size=val_size,
        stratify=y_outer_train,
        random_state=split_seed,
    )

    X_in_train_enc, fitted = fit_encoder(X_in_train_raw)
    X_in_val_enc = apply_encoder(X_in_val_raw, fitted)
    X_out_test_enc = apply_encoder(outer_test_raw, fitted)

    #reindex every split to the selected feature order
    X_train_k = X_in_train_enc.reindex(columns=selected_features, fill_value=0).copy()
    X_val_k = X_in_val_enc.reindex(columns=selected_features, fill_value=0).copy()
    X_test_k = X_out_test_enc.reindex(columns=selected_features, fill_value=0).copy()

    #standardize numeric/ordinal cols only leave binry cols unchanged
    numeric_cols = [
        col for col in selected_features 
        if not set(X_train_k[col].dropna().unique()).issubset({0, 1, 0.0, 1.0})
    ]

    if numeric_cols:
        scaler = StandardScaler()
        X_train_k[numeric_cols] = scaler.fit_transform(X_train_k[numeric_cols])
        X_val_k[numeric_cols] = scaler.transform(X_val_k[numeric_cols])
        X_test_k[numeric_cols] = scaler.transform(X_test_k[numeric_cols])

    y_train_arr = y_train.to_numpy()
    y_val_arr = y_val.to_numpy()
    y_test_arr = (y_outer_test.to_numpy() if hasattr(y_outer_test, "to_numpy") else np.asarray(y_outer_test, dtype=np.float32))

    #compute minority class weight from inner train
    num_pos = float((y_train_arr == 1).sum())
    num_neg = float((y_train_arr == 0).sum())
    pos_weight = torch.tensor([num_neg / max(num_pos, 1.0)], dtype=torch.float32)

    X_train_t = torch.tensor(X_train_k.to_numpy(dtype=np.float32))
    y_train_t = torch.tensor(y_train_arr).unsqueeze(-1)

    X_val_t = torch.tensor(X_val_k.to_numpy(dtype=np.float32))
    y_val_t = torch.tensor(y_val_arr).unsqueeze(-1)

    X_test_t = torch.tensor(X_test_k.to_numpy(dtype=np.float32))
    y_test_t = torch.tensor(y_test_arr).unsqueeze(-1)

    #create a shuffled mini-batch loader for the inner training split
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True,
    )

    return train_loader, (X_val_t, y_val_t), (X_test_t, y_test_t), pos_weight

class FeatureTokenizer(nn.Module):
    '''
    
    Tokenize each input feature into a learned embedding and add a learned
    feature-specific bias.
    '''

    def __init__(self, num_features:int, d_model:int = 32):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_features, d_model))
        self.bias = nn.Parameter(torch.empty(num_features, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))

        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        x: Tensor of shape (batch_size, num_features).
        Returns: Tensor of shape (batch_size, num_features + 1, d_model).
        '''
        tokens = x.unsqueeze(-1) * self.weight + self.bias.unsqueeze(0)
        batch_size = x.size(0)
        cls = self.cls.expand(batch_size, -1, -1)
        return torch.cat([cls, tokens], dim=1)

class MultiHeadSelfAttention(nn.Module):
    '''
    
    Multi-head self-attention over the input tokens.
    '''

    def __init__(self, d_model:int = 32, num_heads:int = 4, dropout:float = 0.2):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.nhead = num_heads
        self.d_head = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)
    

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor|None]:
        '''
        
        x: Tensor of shape (batch_size, seq_len, d_model).
        Returns: Tensor of shape (batch_size, seq_len, d_model).
        '''
        batch_size, seq_len, _ = x.shape

        #project to q,k,v and split into heads
        q = self.W_q(x).view(batch_size, seq_len, self.nhead, self.d_head).transpose(1, 2)
        k = self.W_k(x).view(batch_size, seq_len, self.nhead, self.d_head).transpose(1, 2)
        v = self.W_v(x).view(batch_size, seq_len, self.nhead, self.d_head).transpose(1, 2)

        #scaled dot product attention
        #softmax(Q K^T / sqrt(d_head))

        scores = q @ k.transpose(-2, -1) / (self.d_head ** 0.5)
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)
        out = attn @ v

        #merge heads and project back to d_model
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        out = self.proj_dropout(self.W_o(out))
        return out, attn if return_attn else None

class TransformerEncoderBlock(nn.Module):
    '''
    
    Transformer encoder block with multi-head self-attention and a feed-forward network.
    '''
    
    def __init__(self, d_model:int = 32, num_heads:int = 4,dim_feedforward:int = 64, dropout:float = 0.2):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor|None]:
        '''
        x: Tensor of shape (batch_size, seq_len, d_model).
        Returns: Tensor of shape (batch_size, seq_len, d_model).
        '''
        attn_out, attn = self.attn(self.norm1(x), return_attn=return_attn)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn

class TabularTransformer(nn.Module):
    '''
    Transformer encoder for tabular binary classification.
    '''
    def __init__(
            self,
            num_features:int,
            d_model:int = 32,
            num_heads:int = 4,
            dim_feedforward:int = 64,
            num_layers:int = 2,
            dropout:float = 0.2,
    ):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_features=num_features, d_model=d_model)
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model = d_model, num_heads = num_heads, dim_feedforward = dim_feedforward, dropout = dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> tuple[torch.Tensor, list[torch.Tensor]|None]:
        '''
        x: Tensor of shape (batch_size, num_features).
        Returns: Logits of shape (batch_size, 1) and attention weights if requested.
        '''
        x = self.tokenizer(x)
        attn_weights = []
        #collect attention weights from each encoder block when requested
        for block in self.layers:
            x, attn = block(x, return_attn=return_attn)
            if return_attn and attn is not None:
                attn_weights.append(attn)

        x = self.final_norm(x)
        #slice cls token representation
        cls_rep = x[:, 0, :]
        logits = self.classifier(cls_rep)
        return logits, (attn_weights if return_attn else None)

def train_model(
        train_loader: DataLoader,
        val_data: tuple[torch.Tensor, torch.Tensor],
        num_features:int,
        pos_weight: torch.Tensor,
        seed: int = 42,
        d_model:int = 32,
        nhead:int = 4,
        num_layers:int = 2,
        dim_feedforward:int = 64,
        dropout:float = 0.2,
        lr:float = 1e-3,
        weight_decay:float = 1e-2,
        epochs:int = 100,
        patience:int = 10,
) -> tuple[TabularTransformer, dict]:
    '''
    Train TabularTransformer with early stopping on validation loss.
    Returns the best model and its validation loss.
    '''
    #set random seeds for reproducible model initialization and training
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TabularTransformer(
        num_features=num_features,
        d_model=d_model,
        num_heads=nhead,
        dim_feedforward=dim_feedforward,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    #use weighted binary cross-entropy to account for class imbalance
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    #use AdamW with weight decay for optimization
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    #move validation tensors to device
    val_x, val_y = val_data
    val_x = val_x.to(device)
    val_y = val_y.to(device).float().reshape(-1, 1)

    #track the best validation loss and model state for early stopping
    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    #train for up to epochs stop when val loss doesnt improve for patience epochs
    for _ in range(epochs):
        model.train()
        #train on each mini-batch
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device).float().reshape(-1, 1)
            optimizer.zero_grad()
            logits, _ = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            #clip gradients to stabilize training
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        #evaluate validation loss without computing gradients
        model.eval()
        with torch.no_grad():
            val_logits, _ = model(val_x)
            val_loss = criterion(val_logits, val_y).item()

        #update the best state when validation loss improves
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    #keep the model in evaluation mode so dropout is disabled during inference
    model.eval()
    return model, {"best_val_loss": best_val_loss}