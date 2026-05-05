
from torch_geometric.datasets import (
    WebKB,
    Planetoid,
    Actor,
    WikipediaNetwork
)

from ogb.nodeproppred import PygNodePropPredDataset

from torch_geometric.utils import (
    homophily,
)

import torch

import torch_geometric.data.data as tg_data
import torch_geometric.data.storage as tg_storage

import pandas as pd


torch.serialization.add_safe_globals([
    tg_data.Data,
    tg_data.DataEdgeAttr,
    tg_data.DataTensorAttr,
    tg_storage.GlobalStorage
])


def load_dataset(dataset_name):

    name_lower = dataset_name.lower()

    if name_lower in ["texas", "wisconsin", "cornell"]:

        dataset = WebKB(
            root="/tmp/WebKB",
            name=dataset_name
        )

        data = dataset[0]

    elif name_lower in ["cora", "citeseer", "pubmed"]:

        dataset = Planetoid(
            root="/tmp/Planetoid",
            name=dataset_name
        )

        data = dataset[0]

    elif name_lower == "actor":

        dataset = Actor(
            root="/tmp/Actor"
        )

        data = dataset[0]

    elif name_lower in ["squirrel", "chameleon"]:

        dataset = WikipediaNetwork(
            root="/tmp/WikipediaNetwork",
            name=dataset_name
        )

        data = dataset[0]

    elif name_lower == "ogbn-arxiv":

        dataset = PygNodePropPredDataset(
            name="ogbn-arxiv",
            root="/tmp/ogb"
        )

        data = dataset[0]
        data.y = data.y.squeeze()

    else:
        raise ValueError(f"{dataset_name} not supported")

    return data


dataset_order = [
    "Texas",
    "Wisconsin",
    "Actor",
    "Squirrel",
    "Chameleon",
    "Cornell",
    "ogbn-arxiv",
    "Citeseer",
    "PubMed",
    "Cora"
]


import pandas as pd
rows = []


for name in dataset_order:

    data = load_dataset(name)
    num_edges = data.edge_index.size(1)
    num_nodes = data.num_nodes


    h = homophily(
        data.edge_index,
        data.y,
        method="edge"
    )

    rows.append({
        'name':name,
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "homophily": h
    })

df = pd.DataFrame(rows)

df['homophily'] = df['homophily'].round(2)
df = df.T.loc[
    ['name', 'homophily', 'num_nodes', 'num_edges']
]
print(df)

