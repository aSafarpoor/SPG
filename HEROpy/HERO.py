import os
import math
import time
import pickle
import random
import argparse
from itertools import product

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm

from torch_geometric.datasets import Actor, WikipediaNetwork, Planetoid, WebKB
from torch_geometric.utils import to_dense_adj
from torch_geometric.nn.models.jumping_knowledge import JumpingKnowledge


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on {device}")



class MLP(nn.Module):
    def __init__(self, num_features, expansion_factor, dropout, spec_dim=None):
        super().__init__()
        num_hidden = num_features * expansion_factor
        self.fc1 = nn.Linear(num_features, num_hidden)
        self.dropout1 = nn.Dropout(dropout)
        if spec_dim is None:
            self.fc2 = nn.Linear(num_hidden, num_features, bias=False)
        else:
            self.fc2 = nn.Linear(num_hidden, spec_dim, bias=False)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout1(F.relu(self.fc1(x)))
        x = self.dropout2(self.fc2(x))
        return x


class PatchMixer(nn.Module):
    def __init__(self, num_features, num_patches, expansion_factor, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(num_features)
        self.mlp = MLP(num_patches, expansion_factor, dropout)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = x.transpose(1, 2)
        x = self.mlp(x)
        x = x.transpose(1, 2)
        out = x + residual
        return out


class FeatureMixer(nn.Module):
    def __init__(self, num_features, num_patches, expansion_factor, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(num_features)
        self.mlp = MLP(num_features, expansion_factor, dropout)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.mlp(x)
        out = x + residual
        return out


class MixerLayer(nn.Module):
    def __init__(self, num_features, num_patches, expansion_factor, dropout):
        super().__init__()
        self.patch_mixer = PatchMixer(
            num_features, num_patches, expansion_factor, dropout
        )
        self.feature_mixer = FeatureMixer(
            num_features, num_patches, expansion_factor, dropout
        )

    def forward(self, x):
        x = self.patch_mixer(x)
        x = self.feature_mixer(x)
        return x


class Patcher(nn.Module):
    def __init__(self, num_features, num_node, filter_num, dropout, trick=True, mode="None"):
        super().__init__()
        self.num_node = num_node

        self.filter_bank = nn.Parameter(torch.rand(filter_num, num_node, device=device))
        self.biases = nn.Parameter(torch.rand(num_node, device=device))

        self.mode = mode

    def forward(self, x, eigV_ori, eigVec_ori, k, print_patch):
        filtered = torch.zeros(self.num_node, device=x.device)
        eigV = eigV_ori.clone()
        eigVec = eigVec_ori.clone()

        for i, p in enumerate(self.filter_bank):
            if self.mode == "bandpass":
                filtered += torch.sin(math.pi / (2 * 100) * (eigV ** (i + 1) - 100 * (i - 2)))
            elif self.mode == "heat":
                filtered += torch.exp(-i * eigV ** (i + 1))
            else:
                filtered += torch.mul(p ** (i + 1), eigV ** (i + 1))

        eigV_diag = torch.diag(filtered)
        atts = eigVec.matmul(eigV_diag)
        atts = atts.matmul(eigVec.T)
        selected_k_val, selected_k_ind = torch.topk(atts.T, k - 1)

        returned = []
        if print_patch:
            print(selected_k_ind[0:10, :20], selected_k_val[0:5, :5])

        start_time = time.perf_counter()
        for step, (indices, vals) in enumerate(zip(selected_k_ind, selected_k_val)):
            patch = torch.index_select(
                x,
                0,
                torch.cat((torch.tensor([step], device=indices.device), indices))
            )
            vals = F.softmax(vals, dim=-1)
            returned.append(patch)

        returned = torch.stack(returned)
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        return returned, selected_k_ind


class HeroFilter(nn.Module):
    def __init__(
        self,
        v,
        e,
        patch_size=5,
        in_channels=1703,
        num_features=128,
        num_nodes=2708,
        expansion_factor=1,
        num_layers=2,
        num_classes=7,
        window_sz=10,
        order=10,
        dropout=0.5,
        trick=True
    ):
        super().__init__()
        self.v = v
        self.e = e
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_features = num_features
        self.num_nodes = num_nodes
        self.expansion_factor = expansion_factor
        self.num_layers = num_layers
        self.order = order
        self.dropout = dropout
        self.trick = trick
        self.reset_params()

    def reset_params(self):
        self.dim_red = MLP(self.in_channels, 2, self.dropout, self.num_features)
        self.pos_emb = torch.rand(self.patch_size, device=device).unsqueeze(0).unsqueeze(2)

        self.patcher = Patcher(
            self.num_features * 2 * self.patch_size,
            self.num_nodes,
            self.order,
            self.dropout,
            self.trick
        )

        self.mixers = nn.Sequential(
            *[
                MixerLayer(self.num_features, self.patch_size, self.expansion_factor, self.dropout)
                for _ in range(self.num_layers)
            ]
        )

        self.dim_red_spe_spa = nn.Linear(self.num_features * 2, self.num_features)
        self.norm = nn.LayerNorm(self.num_features)
        self.trick = self.trick

    def forward(self, data, neighbors=None, print_patch=False, mlp=False, residual=True):
        x = data.x

        start_time = time.perf_counter()
        embedding_mixer, _ = self.patcher(x, self.v, self.e, self.patch_size, print_patch)
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        # print(f"Patching Elapsed time: {elapsed_time:.6f} seconds")

        start_time = time.perf_counter()
        embedding_mixer = self.dim_red(embedding_mixer)
        embedding_mixer = self.mixers(embedding_mixer)

        self.pos_emb = F.softmax(self.pos_emb, dim=1)
        embedding_mixer = self.pos_emb * embedding_mixer
        embedding_mixer = embedding_mixer.sum(dim=1)

        if residual:
            embedding = embedding_mixer + self.dim_red(x)
        else:
            embedding = embedding_mixer

        embedding = self.norm(embedding)
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        # print(f"Inference Elapsed time: {elapsed_time:.6f} seconds")

        return embedding



class classifier(nn.Module):
    def __init__(self, num_features, num_classes, submodel, dropout=0.2):
        super().__init__()
        self.submodel = submodel
        self.norm = nn.LayerNorm(num_features)
        self.bb_classifier = nn.Sequential(
            nn.Linear(num_features, num_classes)
        )

    def forward(self, data):
        embedding = self.submodel(data)
        logits = self.bb_classifier(self.norm(embedding))
        return F.log_softmax(logits, dim=1)


###################
#Experiment Header#
###################

hidden_dims = [8, 16, 32, 64]
expansion_factors = [1]
dropouts = [0, 0.2]
lrs = [0.1, 0.01]
weight_decays = [1e-3, 1e-5, 1e-7]
num_layers = [2]

patch_size = 20
order = 10
patience = 50
ITER = 500
mc_runs = 10

save_dir = "results_pickles"
os.makedirs(save_dir, exist_ok=True)


parser = argparse.ArgumentParser()
parser.add_argument(
    "--dataset",
    type=str,
    default="Cora",
    choices=["Texas", "Wisconsin", "Cornell", "Cora", "Citeseer", "PubMed", "Actor", "Chameleon", "Squirrel"]
)
args = parser.parse_args()


datasets = [args.dataset]



def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Classifier(nn.Module):
    def __init__(self, num_features, num_classes, submodel):
        super().__init__()
        self.submodel = submodel
        self.norm = nn.LayerNorm(num_features)
        self.classifier = nn.Linear(num_features, num_classes)

    def forward(self, data):
        emb = self.submodel(data)
        return F.log_softmax(self.classifier(self.norm(emb)), dim=1)



def load_dataset(name):
    if name in ["Cora", "Citeseer", "PubMed"]:
        dataset = Planetoid(root="data", name=name)

    elif name in ["Texas", "Wisconsin", "Cornell"]:
        dataset = WebKB(root="data", name=name)

    elif name == "Actor":
        dataset = Actor(root="data/Actor")

    elif name == "Chameleon":
        dataset = WikipediaNetwork(root="data/Chameleon", name="chameleon")
    elif name == "Squirrel":
        dataset = WikipediaNetwork(root="data/Squirrel", name="squirrel")

    else:
        raise ValueError(f"Unknown dataset: {name}")

    return dataset[0], dataset.num_features, dataset.num_classes
    
    

def load_splits(name):
    if name.lower() == 'actor':
      name = 'Film'
    splits = []
    for i in range(mc_runs):
        f = f"data/{name.lower()}_split_0.6_0.2_{i}.npz"
        if os.path.exists(f):
            s = np.load(f)
            splits.append({
                "train": torch.tensor(s["train_mask"]).bool(),
                "val": torch.tensor(s["val_mask"]).bool(),
                "test": torch.tensor(s["test_mask"]).bool()
            })
    return splits


def normalized_adj(edge_index, n):
    A = to_dense_adj(edge_index, max_num_nodes=n)[0].to(device)
    A = A + torch.eye(n, device=device)
    deg = A.sum(1)
    D = torch.diag(torch.pow(deg, -0.5))
    return D @ A @ D


def compute_eigen(A):
    eigvals, eigvecs = torch.linalg.eigh(A)
    return eigvals, eigvecs


def train_model(data_for_model, label_data, model, split, lr, wd):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    best_val = -1.0
    best_test = -1.0
    best_state = None
    wait = 0

    for epoch in tqdm(range(ITER)):
        model.train()
        opt.zero_grad()

        out = model(data_for_model)
        loss = F.nll_loss(out[split["train"]], label_data.y[split["train"]])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            out = model(data_for_model)
            pred = out.argmax(1)

            val = (pred[split["val"]] == label_data.y[split["val"]]).float().mean().item()
            test = (pred[split["test"]] == label_data.y[split["test"]]).float().mean().item()

        if val > best_val:
            best_val = val
            best_test = test
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return best_val, best_test


def save_result(name, dataset, res):
    path = os.path.join(save_dir, f"{name}_{dataset}.pkl")
    with open(path, "wb") as f:
        pickle.dump(res, f)


for d in datasets:
    print(f"\n{'=' * 80}")
    print(f"Dataset: {d}")
    print(f"{'=' * 80}")

    data, in_dim, num_classes = load_dataset(d)
    splits = load_splits(d)

    if len(splits) == 0:
        print(f"No splits found for {d}, skipping.")
        continue

    data = data.to(device)
    splits = [{k: v.to(device) for k, v in split.items()} for split in splits]

    config_space = list(product(
        hidden_dims,
        expansion_factors,
        dropouts,
        lrs,
        weight_decays,
        num_layers
    ))

    print(f"\n Preparing spectral decomposition for {d}")
    A = normalized_adj(data.edge_index, data.num_nodes)
    eigvals, eigvecs = compute_eigen(A)

    best_val_global = -1.0
    best_test_global = -1.0
    best_config_global = None
    all_results = []

    for config in config_space:
        hidden_dim, expansion_factor, dropout, lr, wd, n_layers = config

        val_scores = []
        test_scores = []

        for split_id, split in enumerate(splits):
            set_seed(split_id)

            model = Classifier(
                hidden_dim,
                num_classes,
                HeroFilter(
                    v=eigvals,
                    e=eigvecs,
                    patch_size=min(patch_size, data.num_nodes),
                    in_channels=in_dim,
                    num_features=hidden_dim,
                    num_nodes=data.num_nodes,
                    expansion_factor=expansion_factor,
                    num_layers=n_layers,
                    order=order,
                    dropout=dropout
                )
            ).to(device)

            val, test = train_model(data, data, model, split, lr, wd)
            val_scores.append(val)
            test_scores.append(test)

        avg_val = float(np.mean(val_scores))
        avg_test = float(np.mean(test_scores))

        print(
            f"[{d}] "
            f"hidden={hidden_dim} exp={expansion_factor} drop={dropout} "
            f"lr={lr} wd={wd} layers={n_layers} "
            f"val={avg_val:.4f} test={avg_test:.4f}"
        )

        all_results.append({
            "config": config,
            "val_scores": val_scores,
            "test_scores": test_scores,
            "avg_val": avg_val,
            "avg_test": avg_test
        })

        if avg_val > best_val_global:
            best_val_global = avg_val
            best_test_global = avg_test
            best_config_global = config

    print(f"][{d}] BEST config={best_config_global} best_val={best_val_global:.4f} best_test={best_test_global:.4f}")

    save_result("HERO", d, {
        "best_config": best_config_global,
        "best_val": best_val_global,
        "best_test": best_test_global,
        "all_results": all_results
    })

   