
import pickle
with open("best_hypers_dict.pkl", "rb") as f:
    best_hypers_dict = pickle.load(f)

import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch_geometric.datasets import WikipediaNetwork, Planetoid, WebKB
from torch_geometric.nn import GCNConv, ChebConv, APPNP
from torch_geometric.utils import to_scipy_sparse_matrix

from scipy.sparse import diags
from sklearn.utils.extmath import randomized_svd

with open("best_hypers_dict.pkl", "rb") as f:
    best_hypers_dict = pickle.load(f)

epochs = 500
patience = 50
mc_runs = 10
k_fixed = 256
L_values = [2, 4, 8, 16, 32]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def get_hyper(model_name, dataset_name):
    ds_key = dataset_name.lower()
    model_key = model_name.lower()
    if (ds_key, model_key) in best_hypers_dict:
        t = best_hypers_dict[(ds_key, model_key)]
        return t['wd'], t['lr'], t['do'], t['hs']
    else:
        print(f"  WARNING: No hypers for ({ds_key}, {model_key}), using defaults")
        return 1e-3, 0.01, 0.2, 64

def compute_anchors(edge_index, num_nodes, k):
    k = min(k, num_nodes - 1)
    A = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes)
    deg = np.array(A.sum(axis=1)).flatten()
    L = diags(deg) - A
    L = L.tocsr()
    U, _, _ = randomized_svd(L, n_components=k, n_iter=100, random_state=42)
    return torch.from_numpy(U.copy()).float()

class GCNBase(nn.Module):
    def __init__(self, in_dim, hidden, L, dropout):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([GCNConv(in_dim, hidden)])
        for _ in range(L - 1):
            self.convs.append(GCNConv(hidden, hidden))

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class ChebBase(nn.Module):
    def __init__(self, in_dim, hidden, L, dropout, K=3):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([ChebConv(in_dim, hidden, K)])
        for _ in range(L - 1):
            self.convs.append(ChebConv(hidden, hidden, K))

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class APPNPBase(nn.Module):
    def __init__(self, in_dim, hidden, L, dropout, K=10, alpha=0.1):
        super().__init__()
        self.dropout = dropout
        self.lins = nn.ModuleList([nn.Linear(in_dim, hidden)])
        for _ in range(L - 1):
            self.lins.append(nn.Linear(hidden, hidden))
        self.prop = APPNP(K, alpha)

    def forward(self, x, edge_index):
        for lin in self.lins:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(lin(x))
        x = self.prop(x, edge_index)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x

def eidx_to_sp(n: int, edge_index: torch.Tensor, device=None) -> torch.sparse.Tensor:
    values = torch.ones(edge_index.size(1), dtype=torch.float32, device=edge_index.device)
    coo = torch.sparse_coo_tensor(indices=edge_index, values=values, size=[n, n])
    if device is None:
        device = edge_index.device
    return coo.coalesce().to(device)

class H2GCNCore(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, k: int = 2, dropout: float = 0.5, use_relu: bool = True):
        super().__init__()
        self.dropout = dropout
        self.k = k
        self.act = F.relu if use_relu else (lambda x: x)
        self.w_embed = nn.Parameter(torch.zeros(size=(in_dim, hidden_dim)), requires_grad=True)
        self.w_classify = nn.Parameter(torch.zeros(size=((2 ** (self.k + 1) - 1) * hidden_dim, hidden_dim)), requires_grad=True)
        self.initialized = False
        self.a1 = None
        self.a2 = None
        self.reset_params()

    def reset_params(self):
        nn.init.xavier_uniform_(self.w_embed)
        nn.init.xavier_uniform_(self.w_classify)

    @staticmethod
    def _indicator(sp_tensor: torch.sparse.Tensor) -> torch.sparse.Tensor:
        csp = sp_tensor.coalesce()
        return torch.sparse_coo_tensor(
            indices=csp.indices(),
            values=torch.where(csp.values() > 0, torch.ones_like(csp.values()), torch.zeros_like(csp.values())),
            size=csp.size(),
            dtype=torch.float32,
            device=csp.device,
        ).coalesce()

    @staticmethod
    def _spspmm(sp1: torch.sparse.Tensor, sp2: torch.sparse.Tensor) -> torch.sparse.Tensor:
        return torch.sparse.mm(sp1, sp2).coalesce()

    @classmethod
    def _adj_norm(cls, adj: torch.sparse.Tensor) -> torch.sparse.Tensor:
        n = adj.size(0)
        deg = torch.sparse.sum(adj, dim=1).to_dense()
        d_diag = torch.pow(deg, -0.5)
        d_diag = torch.where(torch.isinf(d_diag), torch.zeros_like(d_diag), d_diag)
        idx = torch.arange(n, device=adj.device)
        d_tiled = torch.sparse_coo_tensor(
            indices=torch.stack([idx, idx]),
            values=d_diag,
            size=(n, n),
            dtype=torch.float32,
            device=adj.device,
        ).coalesce()
        return cls._spspmm(cls._spspmm(d_tiled, adj), d_tiled)

    def _prepare_prop(self, adj):
        n = adj.size(0)
        device = adj.device
        self.initialized = True
        idx = torch.arange(n, device=device)
        sp_eye = torch.sparse_coo_tensor(
            indices=torch.stack([idx, idx]),
            values=torch.ones(n, device=device),
            size=(n, n),
            dtype=torch.float32,
            device=device,
        ).coalesce()
        a1 = self._indicator(adj - sp_eye)
        a2 = self._indicator(self._spspmm(adj, adj) - adj - sp_eye)
        self.a1 = self._adj_norm(a1)
        self.a2 = self._adj_norm(a2)

    def forward(self, x, edge_index):
        n = x.size(0)
        adj = eidx_to_sp(n, edge_index, device=x.device)
        if not self.initialized or self.a1 is None or self.a1.device != x.device:
            self._prepare_prop(adj)
        rs = [self.act(torch.mm(x, self.w_embed))]
        for _ in range(self.k):
            r_last = rs[-1]
            r1 = torch.sparse.mm(self.a1, r_last)
            r2 = torch.sparse.mm(self.a2, r_last)
            rs.append(self.act(torch.cat([r1, r2], dim=1)))
        r_final = torch.cat(rs, dim=1)
        r_final = F.dropout(r_final, self.dropout, training=self.training)
        return torch.mm(r_final, self.w_classify)


class H2GCNBase(nn.Module):
    def __init__(self, in_channels, hidden_channels, L, dropout=0.5, k=2):
        super().__init__()
        self.encoder = H2GCNCore(in_channels, hidden_channels, k=k, dropout=dropout)

    def forward(self, x=None, edge_index=None):
        return self.encoder(x, edge_index)

from torch_geometric.nn import GPSConv
class GPSFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2):
        super().__init__()

        self.dropout = dropout
        self.input_proj = nn.Linear(in_channels, hidden_channels)

        self.convs = nn.ModuleList([
            GPSConv(
                channels=hidden_channels,
                conv=GCNConv(hidden_channels, hidden_channels),
                heads=1,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, x, edge_index):

        x = self.input_proj(x)

        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.dropout(x, p=self.dropout, training=self.training)

        return x

class GPSBase(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2):
        super().__init__()
        self.encoder = GPSFeature(in_channels, hidden_channels, num_layers, dropout)

    def forward(self, x=None, edge_index=None):
        return self.encoder(x, edge_index)

# SPG wrapper
class SPG(nn.Module):
    def __init__(self, base, in_dim, hidden, out_dim, anchors, dropout, gate_bias):
        super().__init__()
        self.base = base
        self.W0 = nn.Linear(in_dim, hidden, bias=False)
        self.gate = nn.Linear(hidden, 1)
        self.gate.bias.data.fill_(gate_bias)
        self.lin_out = nn.Linear(hidden, out_dim)
        self.register_buffer("U_k", anchors)
        self.dropout = dropout

    def forward(self, x, edge_index):
        H_local = self.base(x, edge_index)
        H0 = self.W0(x)
        C = self.U_k.T @ H0
        H_global = self.U_k @ C
        alpha = torch.sigmoid(self.gate(H_local))
        H = alpha * H_local + (1 - alpha) * H_global
        H = F.dropout(H, p=self.dropout, training=self.training)
        return self.lin_out(H)

# Full model wrappers (base + lin_out) for standalone baseline
class BaseWrapper(nn.Module):
    def __init__(self, base, hidden, out_dim, dropout):
        super().__init__()
        self.base = base
        self.lin_out = nn.Linear(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index):
        H = self.base(x, edge_index)
        H = F.dropout(H, p=self.dropout, training=self.training)
        return self.lin_out(H)

# Training
def train_model(model, data, train_mask, val_mask, test_mask, lr, wd):
    model = model.to(device)
    data = data.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    best_val_acc = 0.0
    best_state = None
    counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(data.x, data.edge_index).argmax(dim=1)
            val_acc = (pred[val_mask] == data.y[val_mask]).float().mean().item()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(data.x, data.edge_index).argmax(dim=1)
        test_acc = (pred[test_mask] == data.y[test_mask]).float().mean().item()
    return test_acc

# Dataset loader
def load_dataset(name):
    name_lower = name.lower()
    BASE = "/home/projects/u7586175/datasets"

    if name_lower in ["chameleon", "squirrel"]:
        return WikipediaNetwork(
            root=f"{BASE}/WikipediaNetwork",
            name=name_lower.capitalize()
        )

    elif name_lower in ["cora", "citeseer", "pubmed"]:
        return Planetoid(
            root=f"{BASE}/Planetoid",
            name=name_lower.capitalize()
        )

    elif name_lower in ["texas", "wisconsin", "cornell"]:
        return WebKB(
            root=f"{BASE}/WebKB",
            name=name_lower.capitalize()
        )

    else:
        raise ValueError(f"Unknown dataset: {name}")

# ======================================================
# ======================================================
# Main experiment
# ======================================================
# ======================================================

model_specs = [
    ("H2GCN",   H2GCNBase,    4.0, '^', 'tab:red'),
    ("GPS",     GPSBase,      4.0, 'v', 'tab:purple'),
    ("GCN",     GCNBase,     -4.0, 'o', 'tab:blue'),
    ("ChebNet", ChebBase,     4.0, 's', 'tab:orange'),
    ("APPNP",   APPNPBase,   -4.0, 'D', 'tab:green'),
]


datasets = ["Texas", "Cora", "Wisconsin", "Actor", "Cornell", "Chameleon", "Cornell" ]
all_results = {}

for dataset_name in datasets: 
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*60}")

    dataset = load_dataset(dataset_name)
    data = dataset[0]
    n_nodes = data.num_nodes
    in_dim = data.num_features
    out_dim = dataset.num_classes

    # Load splits
    splits = []
    for i in range(mc_runs):
        if dataset_name.lower() == 'actor':
            fname = f"data/film_split_0.6_0.2_{i}.npz"
        else:
            fname = f"data/{dataset_name.lower()}_split_0.6_0.2_{i}.npz"
        
        if os.path.exists(fname):
            s = np.load(fname)
            splits.append((
                torch.from_numpy(s['train_mask']).bool(),
                torch.from_numpy(s['val_mask']).bool(),
                torch.from_numpy(s['test_mask']).bool()
            ))
    if not splits:
        raise ValueError(f"No splits for {dataset_name}")

    k_eff = min(k_fixed, n_nodes - 1)
    anchors = compute_anchors(data.edge_index, n_nodes, k_eff).to(device)

    results = {}

    for model_name, BaseClass, gate_bias, marker, color in model_specs:
        print(f"\n--- {model_name} / {model_name}+ ---")

        wd_base, lr_base, do_base, hidden_base = get_hyper(model_name, dataset_name)
        wd_plus, lr_plus, do_plus, hidden_plus = get_hyper(f"{model_name}+", dataset_name)

        base_accs = []
        plus_accs = []

        for L in L_values:
            accs_base = []
            accs_plus = []

            for train_mask, val_mask, test_mask in splits:
                # Base (uses base hypers)
                base_enc = BaseClass(in_dim, hidden_base, L, do_base)
                base = BaseWrapper(base_enc, hidden_base, out_dim, do_base)
                accs_base.append(train_model(base, data, train_mask, val_mask, test_mask, lr_base, wd_base))

                # SPG (uses + hypers)
                base_spg = BaseClass(in_dim, hidden_plus, L, do_plus)
                spg = SPG(base_spg, in_dim, hidden_plus, out_dim, anchors, do_plus, gate_bias)
                accs_plus.append(train_model(spg, data, train_mask, val_mask, test_mask, lr_plus, wd_plus))

            base_accs.append((np.mean(accs_base) * 100, np.std(accs_base) * 100))
            plus_accs.append((np.mean(accs_plus) * 100, np.std(accs_plus) * 100))

            print(f"  L={L:2d}: {model_name}={base_accs[-1][0]:.2f}±{base_accs[-1][1]:.2f}  "
                  f"{model_name}+={plus_accs[-1][0]:.2f}±{plus_accs[-1][1]:.2f}")

        results[model_name] = {"base": base_accs, "plus": plus_accs}

    all_results[dataset_name] = results

print(f"\n\n\n all_results is {all_results}")

# Plotting: 
try:
    for dataset_name, results in all_results.items():
        plt.figure(figsize=(12, 7), dpi=600)

        for model_name, _, _, marker, color in model_specs:
            if model_name not in results:
                continue
            base_means = [x[0] for x in results[model_name]["base"]]
            plus_means = [x[0] for x in results[model_name]["plus"]]

            plt.plot(L_values, base_means, f'-{marker}', color=color, linewidth=2.5, markersize=9,
                    label=model_name)
            plt.plot(L_values, plus_means, f'--{marker}', color=color, linewidth=2.5, markersize=9,
                    label=f"{model_name}+")

        plt.xlabel("Layers (L)", fontsize=16, fontweight='bold')
        plt.ylabel("Accuracy (%)", fontsize=16, fontweight='bold')
        plt.title(f"Depth vs Accuracy on {dataset_name}", fontsize=16, fontweight='bold')
        plt.legend(fontsize=10, ncol=2)
        plt.grid(True, alpha=0.3)
        plt.xticks(L_values)
        plt.tight_layout()
        plt.savefig(f"depth_{dataset_name}.png", dpi=600, bbox_inches='tight')
        plt.show()

except:
    print("Errorrrrrrrrrrrrrrrrrrr!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
print("\nDone!")

