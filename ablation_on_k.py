import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, ChebConv, APPNP
from torch_geometric.datasets import WikipediaNetwork
import matplotlib.pyplot as plt
from scipy.sparse import diags
from sklearn.utils.extmath import randomized_svd
from torch_geometric.utils import to_scipy_sparse_matrix

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

import pickle

with open("best_hypers_dict.pkl", "rb") as f:
    best_hypers_dict = pickle.load(f)

learning_rate = 0.01
weight_decay = 1e-7
dropout = 0.2
epochs = 500
patience = 50
mc_runs = 10
k_values = [32, 64, 128, 256, 512]
cheb_k = 3

def get_manual():
    hiddensize = 64
    lr = 0.01
    wd = 1e-7
    do = 0.2
    layers = 2
    return wd,lr,do,hiddensize,layers

def get_hyper(modelname,datasetname):


    datasetname2 = datasetname.replace("_plus", "+") if datasetname.endswith("_plus") else datasetname
    temp = best_hypers_dict[(datasetname2.lower(),modelname.lower())]
    wd = temp['wd']
    lr = temp['lr']
    do = temp['do']
    hiddensize = temp['hs']
    layers = temp['layers']

    return wd,lr,do,hiddensize,layers

get_hyper("GPS+","chameleon")

"""## Chamellon and Cora"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch_geometric.datasets import WikipediaNetwork, Planetoid
from torch_geometric.nn import GCNConv, ChebConv, APPNP
from torch_geometric.utils import to_scipy_sparse_matrix

from scipy.sparse import diags
from sklearn.utils.extmath import randomized_svd

epochs = 500
patience = 50
mc_runs = 10
k_values = [32, 64, 128, 256, 512]
cheb_k = 3

# ======================================================
# Anchor computation (UNCHANGED)
# ======================================================
def compute_anchors(edge_index, num_nodes, k):
    k = min(k, num_nodes - 1)
    A = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes)
    deg = np.array(A.sum(axis=1)).flatten()
    L = diags(deg) - A
    L = L.tocsr()
    U, _, _ = randomized_svd(L, n_components=k, n_iter=100, random_state=42)
    return torch.from_numpy(U.copy()).float()

class GCNFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([GCNConv(in_channels, hidden_channels)])
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class ChebNetFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2, K=3):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([ChebConv(in_channels, hidden_channels, K)])
        for _ in range(num_layers - 1):
            self.convs.append(ChebConv(hidden_channels, hidden_channels, K))

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class APPNPFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2, K=3, alpha=0.5):
        super().__init__()
        self.dropout = dropout
        self.lins = nn.ModuleList([nn.Linear(in_channels, hidden_channels)])
        for _ in range(num_layers - 1):
            self.lins.append(nn.Linear(hidden_channels, hidden_channels))
        self.prop = APPNP(K, alpha)

    def forward(self, x, edge_index):
        for lin in self.lins:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(lin(x))
        x = self.prop(x, edge_index)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class H2GCNFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class NAGphormerFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.lin = nn.Linear(in_channels, hidden_channels)
        self.conv = GCNConv(hidden_channels, hidden_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.lin(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x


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
        H = alpha * H_local + (1 - alpha) * H_global
        H = F.dropout(H, p=self.dropout, training=self.training)
        return self.lin_out(H)

class GCNPlus(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = GCNFeature(in_channels, hidden_channels, num_layers, dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout)
        self.gate.bias.data.fill_(-4.0)

class ChebNetPlus(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = ChebNetFeature(in_channels, hidden_channels, num_layers, dropout, K=3)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout)
        self.gate.bias.data.fill_(4.0)

class APPNPPlus(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = APPNPFeature(in_channels, hidden_channels, num_layers, dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout)
        self.gate.bias.data.fill_(-4.0)

class H2GCNPlus(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.5):
        base = H2GCNFeature(in_channels, hidden_channels, num_layers, dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout)
        self.gate.bias.data.fill_(4.0)

class GraphGPSPlus(HERO):
    def __init__(self, in_channels, hidden_channels, out_channels, anchors, num_layers=2, dropout=0.2):
        base = NAGphormerFeature(in_channels, hidden_channels, num_layers, dropout)
        super().__init__(base, in_channels, hidden_channels, out_channels, anchors, dropout)
        self.gate.bias.data.fill_(4.0)


def train_model(model, data, train_mask, val_mask, test_mask, epochs, lr, wd, patience):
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

def load_dataset(name):
    if name == "Chameleon":
        return WikipediaNetwork(root="/tmp/WikipediaNetwork", name="Chameleon")
    elif name == "Cora":
        return Planetoid(root="/tmp/Planetoid", name="Cora")
    else:
        raise ValueError("Unknown dataset")

model_classes = {
    "GCN+": GCNPlus,
    "ChebNet+": ChebNetPlus,
    "APPNP+": APPNPPlus,
    "H2GCN+": H2GCNPlus,
    "GPS+": GraphGPSPlus,
}
all_results = {}

for datasetname in ["Chameleon", "Cora"]:

    print(f"\n{'='*60}")
    print(f"Running on {datasetname}")
    print(f"{'='*60}")

    dataset = load_dataset(datasetname)
    data = dataset[0]

    n_nodes = data.num_nodes
    in_dim = data.num_features
    out_dim = dataset.num_classes


    splits = []

    for i in range(mc_runs):
        split_file = f"data/{datasetname.lower()}_split_0.6_0.2_{i}.npz"

        if os.path.exists(split_file):
            s = np.load(split_file)
            splits.append((
                torch.from_numpy(s['train_mask']).bool(),
                torch.from_numpy(s['val_mask']).bool(),
                torch.from_numpy(s['test_mask']).bool()
            ))

    if len(splits) == 0:
        raise ValueError(f"No split files found for {datasetname}")

    results = {model: {k: [] for k in k_values} for model in model_classes}

    for model_name, ModelClass in model_classes.items():
        print(f"\nRunning {model_name}")

        # weight_decay,learning_rate,dropout_rate,hidden_size,layers = get_manual() ##########################
        weight_decay,learning_rate,dropout_rate,hidden_size,layers = get_hyper(model_name,datasetname)

        for k in k_values:
            anchors = compute_anchors(data.edge_index, n_nodes, min(k, n_nodes-1)).to(device)

            accs = []
            for train_mask, val_mask, test_mask in splits:
                model = ModelClass(in_dim, hidden_size, out_dim, anchors,
                                   num_layers=2, dropout=dropout_rate)

                acc = train_model(model, data, train_mask, val_mask, test_mask,
                                  epochs, learning_rate, weight_decay, patience)
                accs.append(acc)

            mean_acc = np.mean(accs) * 100
            std_acc = np.std(accs) * 100
            results[model_name][k] = (mean_acc, std_acc)

            print(f"{model_name} | k={k}: {mean_acc:.2f} ± {std_acc:.2f}")

    all_results[datasetname] = results

for datasetname, results in all_results.items():

    plt.figure(figsize=(10, 6), dpi=600)

    colors = ['steelblue', 'coral', 'green', 'purple', 'brown']
    styles = ['-', '--', '-.', ':', (0, (3, 1, 1, 1))]
    markers = ['o', 's', 'D', '^', 'v']

    for idx, (model_name, color, style, marker) in enumerate(
        zip(model_classes.keys(), colors, styles, markers)
    ):

        means = [results[model_name][k][0] for k in k_values]

        plt.plot(
            k_values,
            means,
            linestyle=style,
            marker=marker,
            color=color,
            linewidth=3,
            markersize=12,
            label=model_name
        )

    plt.xlabel('k', fontsize=24, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=24, fontweight='bold')
    plt.title(f'Ablation Study: Effect of k on {datasetname}', fontsize=24, fontweight='bold')

    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)

    plt.legend(fontsize=16)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

