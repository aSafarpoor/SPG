from torch_geometric.datasets import WebKB, Planetoid, Actor, WikipediaNetwork
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.utils import to_undirected
import numpy as np
import torch
import os

def data_reader(dataset_name):
    name_lower = dataset_name.lower()

    if name_lower in ["texas", "wisconsin", "cornell"]:
        dataset = WebKB(root="/tmp/WebKB", name=dataset_name)

    elif name_lower in ["cora", "citeseer", "pubmed"]:
        dataset = Planetoid(root="/tmp/Planetoid", name=dataset_name)

    elif name_lower == "actor":
        dataset = Actor(root="/tmp/Actor")

    elif name_lower in ["squirrel", "chameleon"]:
        dataset = WikipediaNetwork(root="/tmp/WikipediaNetwork", name=dataset_name)
  
    
    elif name_lower == "ogbn-arxiv":
        dataset = PygNodePropPredDataset(
            name="ogbn-arxiv",
            root="/tmp/ogb"
        )
        data = dataset[0]
        data.y = data.y.squeeze()
        data.edge_index = to_undirected(data.edge_index)
    else:
        raise ValueError(f"Dataset {dataset_name} not supported")
        
    if name_lower != "ogbn-arxiv":
        data = dataset[0]

    return dataset,data

def split_reader(dataset_name, dataset, data, mc_runs):
    name_lower = dataset_name.lower()
    split_files = []

    if name_lower == 'actor':
      name_lower2 = "film"
    else:
      name_lower2 = name_lower
          
    if name_lower2 == "ogbn-arxiv":
        split_idx = dataset.get_idx_split()
        
        train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        val_mask   = torch.zeros(data.num_nodes, dtype=torch.bool)
        test_mask  = torch.zeros(data.num_nodes, dtype=torch.bool)
        
        train_mask[split_idx['train']] = True
        val_mask[split_idx['valid']] = True
        test_mask[split_idx['test']] = True
        
        fixed_splits = [(train_mask, val_mask, test_mask)] * mc_runs
    
    else:
        for i in range(mc_runs):
    
            split_file = f"data/{name_lower2}_split_0.6_0.2_{i}.npz"
    
            if os.path.exists(split_file):
                split_files.append(split_file)
    
        if len(split_files) != mc_runs:
            raise FileNotFoundError(f"Expected {mc_runs} split files, found {len(split_files)}")
    
        fixed_splits = []
    
        for split_file in split_files:
    
            splits = np.load(split_file)
    
            train_mask = torch.from_numpy(splits['train_mask']).bool()
            val_mask = torch.from_numpy(splits['val_mask']).bool()
            test_mask = torch.from_numpy(splits['test_mask']).bool()
    
            fixed_splits.append((train_mask, val_mask, test_mask))
        
    return fixed_splits, train_mask, val_mask, test_mask