

import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from tqdm import tqdm
import itertools
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd
from torch_geometric.utils import to_dense_adj, to_scipy_sparse_matrix
from torch_geometric.utils import to_undirected

from torch_geometric.utils import to_scipy_sparse_matrix
from OtherModels import *

from types import SimpleNamespace
from torch_geometric.nn import (
    GCNConv, GATConv, SAGEConv, APPNP,
    ChebConv, SGConv, GINConv, GPSConv,
    JumpingKnowledge
)
try:
    from torch_geometric.nn import GCN2Conv
except Exception:
    GCN2Conv = None

try:
    from torch_geometric.nn import DirGNNConv
except Exception:
    DirGNNConv = None

import torch
import torch_geometric.data.data as tg_data
import torch_geometric.data.storage as tg_storage

torch.serialization.add_safe_globals([
    tg_data.Data,
    tg_data.DataEdgeAttr,
    tg_data.DataTensorAttr,
    tg_storage.GlobalStorage
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


def log_print(msg, file_path):
    with open(file_path, "a") as f:
        f.write(msg + "\n")


def train_model(model, data, train_mask, val_mask, test_mask, epochs, lr, weight_decay, patience,model_name):

    model = model.to(device)
    data = data.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_acc = 0.0
    best_state = None
    patience_counter = 0

    for epoch in tqdm(range(epochs)):

        model.train()
        optimizer.zero_grad()

        out = model(data.x, data.edge_index)

        loss = F.cross_entropy(out[train_mask], data.y[train_mask])

        loss.backward()
        optimizer.step()
        
        del out, loss

        model.eval()

        with torch.no_grad():
            val_out = model(data.x, data.edge_index)
            pred = val_out.argmax(dim=1)
            val_acc = (pred[val_mask] == data.y[val_mask]).float().mean().item()
            del val_out, pred

        if val_acc > best_val_acc:

            best_val_acc = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience_counter = 0

        else:

            patience_counter += 1

            if patience_counter >= patience:
                break
            

    model.load_state_dict(best_state)
    model = model.to(device)

    model.eval()

    with torch.no_grad():

        test_out = model(data.x, data.edge_index)
        pred = test_out.argmax(dim=1)
    
        test_acc = (pred[test_mask] == data.y[test_mask]).float().mean().item()
        
        gate_values = getattr(model, "last_alpha", None)
        if gate_values is not None:
            gate_values = gate_values.detach().cpu().numpy()
    
        del test_out, pred
    
    log_print(f"test_acc: {test_acc} ({lr}, {weight_decay})", f"log-print-resultsss-{model_name}.txt")


    model = model.cpu()
    data = data.cpu()
    
    del optimizer
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    return test_acc, gate_values 
