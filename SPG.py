

import os
import time
import pickle
import itertools
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.data.data as tg_data
import torch_geometric.data.storage as tg_storage
from sklearn.utils.extmath import randomized_svd
from torch_geometric.nn import (
    APPNP,
    ChebConv,
    GATConv,
    GCNConv,
    GINConv,
    GPSConv,
    JumpingKnowledge,
    SAGEConv,
    SGConv,
)
from torch_geometric.utils import to_dense_adj, to_scipy_sparse_matrix, to_undirected

from OtherModels import GPSFeature, get_model_registry

try:
    from torch_geometric.nn import GCN2Conv
except Exception:
    GCN2Conv = None

try:
    from torch_geometric.nn import DirGNNConv
except Exception:
    DirGNNConv = None


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

torch.serialization.add_safe_globals([
    tg_data.Data,
    tg_data.DataEdgeAttr,
    tg_data.DataTensorAttr,
    tg_storage.GlobalStorage
])

from OtherModels import *


# ======================================================
# Anchor computation
# ======================================================

def compute_high_freq_anchors_static(edge_index, num_nodes, k):
    k = min(k, num_nodes - 1)
    if False: #num_nodes <= 5000:
        A = to_dense_adj(edge_index, max_num_nodes=num_nodes)[0].cpu().numpy()
        deg = np.sum(A, axis=1)
        L = sp.csr_matrix(np.diag(deg) - A)

    else:
        A = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes)
        deg = np.array(A.sum(axis=1)).flatten()
        L = sp.diags(deg) - A
        L = L.tocsr()
    U, _, _ = randomized_svd(L, n_components=k, n_iter=100, random_state=42)

    return torch.from_numpy(U.copy()).float()


class more_anchors:
    @staticmethod
    def tops(edge_index, num_nodes, k):
      k = min(k, num_nodes - 1)
     
      A = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes)
      deg = np.array(A.sum(axis=1)).flatten()
      L = sp.diags(deg) - A
      L = L.tocsr()
      U, _, _ = randomized_svd(L, n_components=k, n_iter=100, random_state=42)
  
      return torch.from_numpy(U.copy()).float()

    @staticmethod
    def lowers(edge_index, num_nodes, k):
          A = to_dense_adj(edge_index, max_num_nodes=num_nodes)[0].cpu().numpy()
          deg = np.sum(A, axis=1)
          L = sp.csr_matrix(np.diag(deg) - A)
          k = min(k, num_nodes - 1)
          lambda_max = np.linalg.norm(L.toarray(), ord=2)  
          L_shifted = lambda_max * np.eye(num_nodes) - L.toarray()
          U, _, _ = randomized_svd(L_shifted, n_components=k, n_iter=100, random_state=42)
          return torch.from_numpy(U.copy()).float()

def compute_k_from_energy(L, energy_threshold=0.8):
    n = L.shape[0]
    max_k = min(1000, n - 1)  
    _, S, _ = randomized_svd(L, n_components=max_k, random_state=42)
    energy = S ** 2
    L2 = L @ L
    total_energy = L2.diagonal().sum()
    cumulative = np.cumsum(energy) / total_energy
    if cumulative[-1] >= energy_threshold:
        k = np.searchsorted(cumulative, energy_threshold) + 1
    else:
        k = max_k
    k = min(max(16, k),max_k)
    return k, energy

def load_or_compute_anchors(dataset_name, anchor_type, edge_index, num_nodes, k):
    file = f"anchors_{dataset_name}_{anchor_type}.pkl"

    if os.path.exists(file):
        print("Loading anchors from", file)
        with open(file, "rb") as f:
            data = pickle.load(f)

        if isinstance(data, dict):
            anchors = torch.tensor(data["anchors"])
        else:
            anchors = torch.tensor(data)

    else:
        print("Computing anchors for", dataset_name)
        start_anchor = time.time()
      
        anchors = more_anchors.tops(edge_index, num_nodes, k)
        anchor_time = time.time() - start_anchor

        # >>> SAVE STRUCTURED DATA
        save_data = {
            "dataset": dataset_name,
            "anchor_type": anchor_type,
            "anchor_time": anchor_time,
            "num_nodes": num_nodes,
            "k": anchors.shape[1],
            "anchors": anchors.numpy()
        }

        with open(file, "wb") as f:
            pickle.dump(save_data, f)

    return anchors


def load_or_compute_anchors2(dataset_name, anchor_type, edge_index, num_nodes, k): #### For Lower and Higher test, always compute new anchor
    file = f"anchors_{dataset_name}_{anchor_type}.pkl"
    
    print("Computing anchors for", dataset_name)

    start_anchor = time.time()
    
    if anchor_type == 'lowers':
        anchors = more_anchors.lowers(edge_index, num_nodes, k)
    elif anchor_type == 'tops':
        anchors = more_anchors.tops(edge_index, num_nodes, k)

    anchor_time = time.time() - start_anchor

    # >>> SAVE STRUCTURED DATA
    save_data = {
        "dataset": dataset_name,
        "anchor_type": anchor_type,
        "anchor_time": anchor_time,
        "num_nodes": num_nodes,
        "k": anchors.shape[1],
        "anchors": anchors.numpy()
    }

    with open(file, "wb") as f:
        pickle.dump(save_data, f)

    return anchors


# ======================================================
# HERO CORE
# ======================================================

class HERO(nn.Module):

    def __init__(self, base, in_channels, hidden_channels, out_channels, anchors, dropout=0.2, gate_bias=2.0):

        super().__init__()

        self.base = base

        self.W0 = nn.Linear(in_channels, hidden_channels, bias=False)

        self.gate = nn.Linear(hidden_channels, 1)
        self.gate.bias.data.fill_(gate_bias)

        self.lin_out = nn.Linear(hidden_channels, out_channels)

        self.register_buffer("U_k", anchors)

        self.dropout = dropout

    def forward(self, x, edge_index):

        H_local = self.base(x, edge_index)

        H0 = self.W0(x)

        C = self.U_k.T @ H0

        H_global = self.U_k @ C

        alpha = torch.sigmoid(self.gate(H_local))
#        self.last_alpha = alpha # Svae GPU-RAM
        self.last_alpha = alpha.detach().cpu()

        H = alpha * H_local + (1 - alpha) * H_global

        H = F.dropout(H, p=self.dropout, training=self.training)

        return self.lin_out(H)


# ======================================================
# HERO MODELS
# ======================================================
class GCNFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([GCNConv(in_channels, hidden_channels)])
        for _ in range(num_layers-1):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class GATFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([GATConv(in_channels, hidden_channels, heads=1, concat=False)])
        for _ in range(num_layers-1):
            self.convs.append(GATConv(hidden_channels, hidden_channels, heads=1, concat=False))
    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class SAGEFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2, aggr='mean'):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([SAGEConv(in_channels, hidden_channels, aggr=aggr)])
        for _ in range(num_layers-1):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels, aggr=aggr))
    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class APPNPFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2, k_appnp = 10, alpha_appnp =  0.5):
        super().__init__()
        self.dropout = dropout
        self.lins = nn.ModuleList([nn.Linear(in_channels, hidden_channels)])
        for _ in range(num_layers-1):
            self.lins.append(nn.Linear(hidden_channels, hidden_channels))
        self.prop = APPNP(k_appnp, alpha_appnp)
    def forward(self, x, edge_index):
        for lin in self.lins:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(lin(x))
        x = self.prop(x, edge_index)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class ChebNetFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2, K=2):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([ChebConv(in_channels, hidden_channels, K)])
        for _ in range(num_layers-1):
            self.convs.append(ChebConv(hidden_channels, hidden_channels, K))
    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class SGCFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2, K=2):
        super().__init__()
        self.dropout = dropout
        self.conv = SGConv(in_channels, hidden_channels, K=K)
    def forward(self, x, edge_index):
        x = self.conv(x, edge_index)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class GINFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.nns = nn.ModuleList()

        self.nns.append(nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels)
        ))
        self.convs.append(GINConv(self.nns[-1]))

        for _ in range(num_layers-1):
            self.nns.append(nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels)
            ))
            self.convs.append(GINConv(self.nns[-1]))
    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x



# ======================================================
# HERO Feature Wrappers for Advanced Models
# ======================================================

class H2GCNFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.encoder = H2GCNCore(in_channels, hidden_channels, k=num_layers, dropout=dropout)

    def forward(self, x, edge_index):
        return self.encoder(x, edge_index)


class FAGCNFeature(nn.Module):
    def __init__(self, data, in_channels, hidden_channels, dropout=0.2, layer_num=2):
        super().__init__()
        self.encoder = FAGCNCore(data, in_channels, hidden_channels, dropout=dropout, layer_num=layer_num)

    def forward(self, x, edge_index):
        data = SimpleNamespace(x=x, edge_index=edge_index, num_nodes=x.size(0))
        return self.encoder(data)


class GCNJKNetFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, dropout=0.2):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.jk = JumpingKnowledge(mode='lstm', channels=hidden_channels, num_layers=2)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x1 = F.relu(self.conv1(x, edge_index))
        x1 = F.dropout(x1, p=self.dropout, training=self.training)
        x2 = F.relu(self.conv2(x1, edge_index))
        x2 = F.dropout(x2, p=self.dropout, training=self.training)
        return self.jk([x1, x2])


class ChebNetIIFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, dropout=0.2):
        super().__init__()
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, hidden_channels)
        self.prop = ChebnetIIProp(K=10)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        x = F.relu(self.prop(x, edge_index))
        return x


class GPRGNNFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, dropout=0.2):
        super().__init__()
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, hidden_channels)
        self.prop = GPRProp(K=10, alpha=0.1, Init='Random')
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        return self.prop(x, edge_index)


class BernNetFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, dropout=0.5):
        super().__init__()
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, hidden_channels)
        self.prop = BernProp(K=10)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        return self.prop(x, edge_index)


class GCNIIFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.convs = nn.ModuleList([
            GCN2Conv(hidden_channels, alpha=0.1, theta=0.5, layer=i + 1)
            for i in range(num_layers)
        ])
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x0 = x = F.relu(self.input_proj(x))
        for conv in self.convs:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(conv(x, x0, edge_index))
        return x


class LINKXFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_nodes):
        super().__init__()
        self.model = LINKXModel(in_channels, hidden_channels, hidden_channels, num_nodes)

    def forward(self, x, edge_index):
        return self.model(x, edge_index)


class DirGNNFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.convs = nn.ModuleList([
            DirGNNConv(GCNConv(hidden_channels, hidden_channels))
            for _ in range(num_layers)
        ])
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.relu(self.input_proj(x))
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class ACMGCNFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2):
        super().__init__()
        self.model = ACMGCNModel(in_channels, hidden_channels, hidden_channels, num_layers, dropout)

    def forward(self, x, edge_index):
        return self.model(x, edge_index)


class TFEFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.model = TFEModel(in_channels, hidden_channels, hidden_channels)

    def forward(self, x, edge_index):
        return self.model(x, edge_index)


class NAGphormerFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.model = NAGphormerModel(in_channels, hidden_channels, hidden_channels)

    def forward(self, x, edge_index):
        return self.model(x, edge_index)


class G2GFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.model = G2GModel(in_channels, hidden_channels, hidden_channels)

    def forward(self, x, edge_index):
        return self.model(x, edge_index)


class PPGNNFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, data):
        super().__init__()
        self.model = PPGNNModel(in_channels, hidden_channels, hidden_channels, data)

    def forward(self, x, edge_index):
        data = SimpleNamespace(x=x, edge_index=edge_index)
        return self.model(data=data)




####################################################################################


class HEROGCN(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = GCNFeature(in_channels, hidden_channels, num_layers, dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout)
        self.gate.bias.data.fill_(-4.0)


class HEROGAT(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = GATFeature(in_channels, hidden_channels, num_layers, dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout)
        self.gate.bias.data.fill_(-4.0)


class HEROSAGE(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = SAGEFeature(in_channels, hidden_channels, num_layers, dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout)
        self.gate.bias.data.fill_(4.0)


class HEROAPPNP(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = APPNPFeature(in_channels, hidden_channels, num_layers, dropout) # K=10, alpha=0.5
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout)
        self.gate.bias.data.fill_(-4.0)


class HEROChebNet(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2, cheb_k=3):
        base = ChebNetFeature(in_channels, hidden_channels, num_layers, dropout, K=cheb_k)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout)
        self.gate.bias.data.fill_(4.0)


class HEROSGC(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2, sgc_k=3):
        base = SGCFeature(in_channels, hidden_channels, num_layers, dropout, K=sgc_k)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout)
        self.gate.bias.data.fill_(-4.0)


class HEROGIN(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = GINFeature(in_channels, hidden_channels, num_layers, dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout)
        self.gate.bias.data.fill_(4.0)


class HEROH2GCN(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.5):
        base = H2GCNFeature(in_channels, hidden_channels, num_layers=num_layers, dropout=dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)


class HEROFAGCN(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2, data=None):
        if data is None:
            raise ValueError("HEROFAGCN requires data")
        base = FAGCNFeature(data, in_channels, hidden_channels, dropout=dropout, layer_num=num_layers)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)


class HEROGCNJKNet(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = GCNJKNetFeature(in_channels, hidden_channels, dropout=dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)


class HEROChebNetII(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = ChebNetIIFeature(in_channels, hidden_channels, dropout=dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)


class HEROGPRGNN(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = GPRGNNFeature(in_channels, hidden_channels, dropout=dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)


class HEROBernNet(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.5):
        base = BernNetFeature(in_channels, hidden_channels, dropout=dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)


class HEROGCNII(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.5):
        base = GCNIIFeature(in_channels, hidden_channels, num_layers=num_layers, dropout=dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)


class HEROLINKX(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2, num_nodes=None):
        if num_nodes is None:
            raise ValueError("HEROLINKX requires num_nodes")
        base = LINKXFeature(in_channels, hidden_channels, num_nodes)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)


class HERODirGNN(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.5):
        base = DirGNNFeature(in_channels, hidden_channels, num_layers=num_layers, dropout=dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)


class HEROACMGCN(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = ACMGCNFeature(in_channels, hidden_channels, num_layers=num_layers, dropout=dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)


class HEROTFE(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = TFEFeature(in_channels, hidden_channels)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)


class HERONAGphormer(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = NAGphormerFeature(in_channels, hidden_channels)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)


class HEROG2G(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = G2GFeature(in_channels, hidden_channels)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)


class HEROGPS(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = GPSFeature(in_channels, hidden_channels, num_layers, dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout)
        self.gate.bias.data.fill_(4.0)
        
class HEROPPGNN(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.5, data=None):
        if data is None:
            raise ValueError("HEROPPGNN requires data")
        base = PPGNNFeature(in_channels, hidden_channels, data)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout=dropout)
        self.gate.bias.data.fill_(4.0)





def make_baseline_model(model_name, BaselineClass, data, dataset, h, layers, dropout):
    in_channels = data.x.size(1)
    out_channels = dataset.num_classes

    
    if model_name == "ChebNet":
        return BaselineClass(in_channels, h, out_channels, layers, dropout, K=3)

    if model_name == "SGC":
        return BaselineClass(in_channels, h, out_channels, layers, dropout, K=3)

    if model_name == "FAGCN":
        return BaselineClass(data, in_channels, h, out_channels, dropout=dropout, layer_num=layers)

    if model_name == "LINKX":
        return BaselineClass(in_channels, h, out_channels, data.num_nodes, num_layers=layers, dropout=dropout)

    if model_name == "PPGNN":
        return BaselineClass(in_channels, h, out_channels, data, dropout=dropout)

    if model_name == "GCNJKNet":
        return BaselineClass(in_channels, h, out_channels, dropout)

    if model_name == "H2GCN":
        return BaselineClass(in_channels, h, out_channels, k=layers, dropout=dropout)

    if model_name == "ChebNetII":
        return BaselineClass(in_channels, h, out_channels, K=3, dropout=dropout)

    if model_name == "GPRGNN":
        return BaselineClass(in_channels, h, out_channels, K=10, dropout=dropout)

    if model_name == "BernNet":
        return BaselineClass(in_channels, h, out_channels, dropout=dropout, K=10)

    if model_name == "NAGphormer":
        return BaselineClass(in_channels, h, out_channels, num_layers=layers, dropout=dropout)

    return BaselineClass(in_channels, h, out_channels, layers, dropout)


def make_hero_model(model_name, HEROClass, data, dataset, h, anchor_tensor, layers, dropout):
    in_channels = data.x.size(1)
    out_channels = dataset.num_classes

    if model_name == "FAGCN":
        return HEROClass(in_channels, h, out_channels, anchor_tensor, layers, dropout, data=data)

    if model_name == "LINKX":
        return HEROClass(in_channels, h, out_channels, anchor_tensor, layers, dropout, num_nodes=data.num_nodes)

    if model_name == "PPGNN":
        return HEROClass(in_channels, h, out_channels, anchor_tensor, layers, dropout, data=data)

    return HEROClass(in_channels, h, out_channels, anchor_tensor, layers, dropout)