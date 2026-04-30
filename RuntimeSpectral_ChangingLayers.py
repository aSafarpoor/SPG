import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import WebKB, Planetoid, Actor, WikipediaNetwork
from scipy.sparse import diags
from sklearn.utils.extmath import randomized_svd
from torch_geometric.utils import to_scipy_sparse_matrix
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.utils import to_undirected
import torch

from torch.serialization import add_safe_globals
import torch_geometric.data.data as tg_data
import torch_geometric.data.storage as tg_storage


from OtherModels import (
    GCNBaseline,
    ChebNetBaseline,
    APPNPBaseline,
    LINKXModel,
)

torch.manual_seed(42)
np.random.seed(42)

add_safe_globals([
    tg_data.Data,
    tg_data.DataEdgeAttr,
    tg_data.DataTensorAttr,
    tg_storage.GlobalStorage
])


def load_ogbn_arxiv(root="/tmp/ogb", make_undirected=True):
    dataset = PygNodePropPredDataset(
        name="ogbn-arxiv",
        root=root
    )

    data = dataset[0]
    data.y = data.y.squeeze()

    if make_undirected:
        data.edge_index = to_undirected(data.edge_index)

    # official OGB splits
    split_idx = dataset.get_idx_split()

    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    val_mask   = torch.zeros(data.num_nodes, dtype=torch.bool)
    test_mask  = torch.zeros(data.num_nodes, dtype=torch.bool)

    train_mask[split_idx['train']] = True
    val_mask[split_idx['valid']]   = True
    test_mask[split_idx['test']]   = True

    return dataset, data, train_mask, val_mask, test_mask




class PlusModel(nn.Module):
    def __init__(self, base_model, in_channels, hidden_channels, out_channels, anchors, dropout=0.2):
        super().__init__()
        self.base = base_model
        self.W0 = nn.Linear(in_channels, hidden_channels, bias=False)
        self.gate = nn.Linear(hidden_channels, 1)
        self.gate.bias.data.fill_(-4.0)
        self.classifier = nn.Linear(hidden_channels, out_channels)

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
        return self.classifier(H)
        

        
        
MODEL_REGISTRY = {
    "GCN": GCNBaseline,
    "ChebNet": ChebNetBaseline,
    "APPNP": APPNPBaseline,
    "LINKX": LINKXModel,
}

def train_model_total_time_full_graph(model, data, train_mask, epochs, lr, wd):
    model = model.to(device)
    data = data.to(device)
    train_mask = train_mask.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    # Warm-up
    for _ in range(10):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start = time.time()

    # Measure
    for _ in tqdm(range(epochs)):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    return time.time() - start


hidden_size = 64
learning_rate = 0.01
weight_decay = 1e-7
dropout = 0.2
epochs = 500
mc_runs = 10
k = 256


def compute_anchors(edge_index, num_nodes, k):
    k = min(k, num_nodes - 1)
    A = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes)
    deg = np.array(A.sum(axis=1)).flatten()
    L = diags(deg) - A
    L = L.tocsr()
    U, _, _ = randomized_svd(L, n_components=k, n_iter=100, random_state=42)
    return torch.from_numpy(U.copy()).float()


def load_dataset(dataset_name):
    name_lower = dataset_name.lower()

    if name_lower == "ogbn-arxiv":
        dataset = PygNodePropPredDataset(name="ogbn-arxiv", root="/tmp/ogb")
        data = dataset[0]
        data.y = data.y.squeeze()
        data.edge_index = to_undirected(data.edge_index)
        return dataset, data

    elif name_lower in ["texas", "wisconsin", "cornell"]:
        dataset = WebKB(root="/tmp/WebKB", name=dataset_name)

    elif name_lower in ["cora", "citeseer", "pubmed"]:
        dataset = Planetoid(root="/tmp/Planetoid", name=dataset_name)

    elif name_lower in ["actor", "film"]:
        try:
            dataset = Actor(root="/tmp/Film")
        except:
            dataset = Actor(root="/tmp/Actor")

    elif name_lower in ["squirrel", "chameleon"]:
        dataset = WikipediaNetwork(root="/tmp/WikipediaNetwork", name=dataset_name)

    else:
        return None, None

    return dataset, dataset[0]

def load_dataset_with_masks(dataset_name):
    name_lower = dataset_name.lower()

    if name_lower == "ogbn-arxiv":
        dataset, data, train_mask, _, _ = load_ogbn_arxiv()
        return dataset, data, train_mask

    else:
        dataset, data = load_dataset(dataset_name)

        if hasattr(data, 'train_mask'):
            train_mask = data.train_mask
            if train_mask.dim() > 1:
                train_mask = train_mask[:, 0]   
            return dataset, data, train_mask

        n = data.num_nodes
        idx = torch.randperm(n)

        train_size = int(0.6 * n)
        train_mask = torch.zeros(n, dtype=torch.bool)
        train_mask[idx[:train_size]] = True

        return dataset, data, train_mask


datasets = [
    "ogbn-arxiv","Texas",
    "Chameleon", "Cora",
    "Actor", "Squirrel", "PubMed",
]


def build_base_model(name, in_dim, hidden, out_dim, dropout = 0.2, num_of_nodes = -2, num_layers = 2):
    if name == "ChebNet":
        return ChebNetBaseline(in_dim, hidden, out_dim, dropout=dropout, K=2, num_layers = num_layers)

    if name == "APPNP":
        return APPNPBaseline(in_dim, hidden, out_dim, dropout=dropout, num_layers = num_layers)

    if name == "LINKX":
        return LINKXModel(in_dim, hidden, out_dim, num_nodes = num_of_nodes, num_layers = num_layers)
        
    return GCNBaseline(in_dim, hidden, out_dim, num_layers = num_layers)

results = []


for dataset_name in datasets:
    print(f"dataset_name  : {dataset_name}")
  
    dataset, data, train_mask = load_dataset_with_masks(dataset_name)
    if dataset is None:
        continue

    n_nodes = data.num_nodes
    in_dim = data.num_features
    out_dim = dataset.num_classes
    
    anchors = compute_anchors(
        data.edge_index,
        n_nodes,
        min(k, n_nodes - 1)
    )
    
    print(f"num_of_nodes: {n_nodes}")
    for num_layers in [2,4,6,8,10]:
      print(f"num_layers = {num_layers}")
      
      for modelName in ['GCN','ChebNet','APPNP','LINKX','GPS'][:1]:
          print(f"modelName {modelName}")
      
  
          # --------------
          # Model baseline
          # --------------
          print("  Measuring Base...")
          model_times = []
          for _ in range(mc_runs):
              model = build_base_model(modelName, in_dim, hidden_size, out_dim, dropout, num_of_nodes = n_nodes, num_layers = num_layers)
              t = train_model_total_time_full_graph(
                  model, data, train_mask, epochs, learning_rate, weight_decay
              )
              model_times.append(t)
  
          # ----------
          # Model Plus
          # -----------
          print("  Measuring +...")
          modelPlus_times = []
  
          for _ in range(mc_runs):
              base_hidden = build_base_model(modelName, in_dim, hidden_size, hidden_size, dropout, num_of_nodes = n_nodes, num_layers = num_layers)
  
              model_plus = PlusModel(
                  base_hidden,
                  in_dim,
                  hidden_size,
                  out_dim,
                  anchors,
                  dropout
              )
  
              t = train_model_total_time_full_graph(
                  model_plus, data, train_mask, epochs, learning_rate, weight_decay
              )
  
              modelPlus_times.append(t)
  
          
          results.append({
              "num_layers" : num_layers,
              "dataset": dataset_name,
              "model": modelName,
              "nodes": n_nodes,
              "base": np.mean(model_times),
              "base_std": np.std(model_times),
              "plus": np.mean(modelPlus_times),
              "plus_std": np.std(modelPlus_times),
          })
          print(results[-1])


    import pickle

    with open(f"results_{dataset_name}.pkl", "wb") as f:
        pickle.dump(results, f)
