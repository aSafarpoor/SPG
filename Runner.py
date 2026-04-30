

import os
import pickle
import numpy as np
import torch
import time
import itertools

from OtherModels import get_model_registry
import torch
import torch_geometric.data.data as tg_data
import torch_geometric.data.storage as tg_storage
torch.serialization.add_safe_globals([
    tg_data.Data,
    tg_data.DataEdgeAttr,
    tg_data.DataTensorAttr,
    tg_storage.GlobalStorage
])

from SPG import load_or_compute_anchors, load_or_compute_anchors2, make_baseline_model, make_hero_model, HEROGCN,HEROGAT,HEROSAGE,HEROAPPNP,HEROChebNet,HEROSGC,HEROH2GCN,HEROFAGCN,HEROGCNJKNet,HEROGPRGNN,HEROGCNII,HEROLINKX,HEROTFE,HERONAGphormer,HEROGPS,HEROG2G

from ReadData import data_reader, split_reader
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

from TrainingTesting import train_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ======================================================
# Hyperparameters
# ======================================================
hidden_sizes = [8, 16, 32, 64]
learning_rates = [0.1, 0.01]
weight_decays = [1e-3, 1e-5, 1e-7]
anchor_nums = [256]
num_layers = [2]
dropout_rates = [0,0.2]
epochs = 500
patience = 50
mc_runs = 10

# Defualt parameters in functions, should change them there, if you need to ...
'''
# alpha_appnp = 0.5
# k_appnp = 10 
# cheb_k = 3 
# sgc_k = 3 
'''


def save_results_pickle(dataset, results):
    file = f"results_naff_include_adaptives_{dataset}.pkl"
    with open(file, "wb") as f:
        pickle.dump(results, f)
    print("Saved results to", file)


def run_hyperparameter_search(dataset_name, anchor_type, mc_runs=3, patience=50):

    dataset,data = data_reader(dataset_name)

    n_nodes = data.num_nodes
    max_anchors = max(anchor_nums)

    fixed_splits, train_mask, val_mask, test_mask = split_reader(dataset_name, dataset, data, mc_runs)


    #  For sensetivity study use load_or_compute_anchors2  ==>  options "lower" and "top"
    anchors_full = load_or_compute_anchors(
        dataset_name = dataset_name,
        anchor_type = anchor_type, 
        edge_index = data.edge_index,
        num_nodes = n_nodes,
        k = max_anchors
    )


    


    registry = get_model_registry()

    model_pairs = [
        ("GCN", registry["GCN"], HEROGCN),
        ("GAT", registry["GAT"], HEROGAT),
        ("SAGE", registry["SAGE"], HEROSAGE),
        ("APPNP", registry["APPNP"], HEROAPPNP),
        ("ChebNet", registry["ChebNet"], HEROChebNet),
        ("SGC", registry["SGC"], HEROSGC),
        ("H2GCN", registry["H2GCN"], HEROH2GCN),
        ("FAGCN", registry["FAGCN"], HEROFAGCN),
        ("GCNJKNet", registry["GCNJKNet"], HEROGCNJKNet),
        ("GPRGNN", registry["GPRGNN"], HEROGPRGNN),
        ("GCNII", registry["GCNII"], HEROGCNII),
        ("LINKX", registry["LINKX"], HEROLINKX),
        ("TFE", registry["TFE"], HEROTFE),
        ("NAGphormer", registry["NAGphormer"], HERONAGphormer),
        ("GPS", registry["GPS"], HEROGPS),
        ("G2G", registry["G2G"], HEROG2G),
    ]

    results = {}
    print( 'model_pairs:',model_pairs)
    for model_name, BaselineClass, HEROClass in model_pairs:
      
        print(f"\n{'-'*40}")
        print(f"{model_name} Results")
        print(f"{'-'*40}")

        # ======================================================
        # Baseline
        # ======================================================
        
        
        print("\nBaseline:")
        
        best_baseline = {"acc": 0, "params": None, "runtime": None, "num_params": None}
        
        for h, lr, wd, layers, dropout in itertools.product(
            hidden_sizes, learning_rates, weight_decays, num_layers, dropout_rates):
        
            accs = []
            runtimes = []   # <<< ADD
        
            for mc in range(mc_runs):
        
                train_mask, val_mask, test_mask = fixed_splits[mc]
        
                model = make_baseline_model(
                    model_name,
                    BaselineClass,
                    data,
                    dataset,
                    h,
                    layers,
                    dropout
                )
                num_params = count_parameters(model)
        
                # ===== TIME START =====
                start = time.time()
        
                acc,_ = train_model(
                    model,
                    data,
                    train_mask,
                    val_mask,
                    test_mask,
                    epochs,
                    lr,
                    wd,
                    patience,
                    model_name+"base"
                )
        
                runtime = time.time() - start
                # ===== TIME END =====
        
                accs.append(acc)
                runtimes.append(runtime)  
        
            mean_acc = np.mean(accs)
            std_acc = np.std(accs)
        
            mean_runtime = np.mean(runtimes)   
            std_runtime = np.std(runtimes)    
        
            if mean_acc > best_baseline["acc"]:
        
                best_baseline["acc"] = mean_acc
                best_baseline["params"] = {
                    'hidden': h,
                    'layers': layers,
                    'lr': lr,
                    'wd': wd,
                    'dropout': dropout,
                    'std': std_acc
                }
                best_baseline["runtime"] = mean_runtime
                best_baseline["num_params"] = num_params
        
            print(
                f"h={h:2d}, layers={layers}, lr={lr:.3f}, wd={wd:.0e}, dropout={dropout} "
                f"=> {mean_acc:.4f}±{std_acc:.4f} | time: {mean_runtime:.2f}s"
            )
        
        
        
        # ======================================================
        # HERO
        # ======================================================

        print("\nHERO:")

        best_hero = {"acc": 0, "params": None, "gates": None, "runtime": None, "num_params": None}

        for h, lr, wd, anchors, layers, dropout in itertools.product(
            hidden_sizes, learning_rates, weight_decays,
            anchor_nums, num_layers, dropout_rates):

            accs = []
            runtimes = []
            if anchor_type == 'static':
                anchor_tensor = anchors_full[:, :anchors]
            else:
                anchor_tensor = anchors_full.clone()

            for mc in range(mc_runs):

                train_mask, val_mask, test_mask = fixed_splits[mc]

                model = make_hero_model(
                    model_name,
                    HEROClass,
                    data,
                    dataset,
                    h,
                    anchor_tensor,
                    layers,
                    dropout
                )
                num_params = count_parameters(model)
                start = time.time()

                acc, gates = train_model(
                    model,
                    data,
                    train_mask,
                    val_mask,
                    test_mask,
                    epochs,
                    lr,
                    wd,
                    patience,
                    model_name+"hero"
                )
                runtime = time.time() - start

                accs.append(acc)
                runtimes.append(runtime)

            mean_acc = np.mean(accs)
            std_acc = np.std(accs)
            mean_runtime = np.mean(runtimes)
            std_runtime = np.std(runtimes)

            if mean_acc > best_hero["acc"]:

                best_hero["acc"] = mean_acc
                best_hero["runtime"] = mean_runtime 
                best_hero["params"] = {
                    'hidden': h,
                    'layers': layers,
                    'lr': lr,
                    'wd': wd,
                    'k': anchor_tensor.shape[1],
                    'dropout': dropout,
                    'std': std_acc
                }
                best_hero["gates"] = gates
                best_hero["num_params"] = num_params

            print(f"h={h:2d}, layers={layers}, lr={lr:.3f}, wd={wd:.0e}, anchors={anchors} => {mean_acc:.4f}±{std_acc:.4f}")
        
        try:
        
            improvement = (best_hero['acc'] - best_baseline['acc']) * 100
            np.save(
                f"gates_{dataset_name}_{model_name}_{anchor_type}.npy",
                best_hero["gates"]
            )
    
            results[model_name] = {
                'baseline': best_baseline,
                'hero': best_hero,
                'gates': best_hero["gates"],
                'improvement': improvement
            }
    
            print(f"\nBest Baseline: {best_baseline['acc']:.4f}")
            print(f"Best HERO: {best_hero['acc']:.4f}")
            print(f"Improvement: {improvement:+.2f}%")
        except:
            np.save(
                f"gates_{dataset_name}_{model_name}_{anchor_type}.npy",
                best_hero["gates"]
            )
    
            results[model_name] = {
                'baseline': best_baseline,
                'gates': best_hero["gates"],
                'hero': best_hero
            }
    
            print(f"\nBest Baseline: {best_baseline['acc']:.4f}")
            print(f"Best HERO: {best_hero['acc']:.4f}")
        # ======================================================
        # Save dataset results
        # ======================================================
        
        save_results_pickle(f"{dataset_name}--{model_name}", results)

    return results

import argparse
import traceback

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Run HERO experiments on a dataset")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=[
            "Texas",
            "Cornell",
            "Wisconsin",
            "Chameleon",
            "Cora",
            "Citeseer",
            "Squirrel",
            "Actor",
            "PubMed",
            "ogbn-arxiv"
        ],
        help="Dataset name"
    )

    args = parser.parse_args()

    dataset_name = args.dataset

    print(f"\n{'='*60}")
    print(f"Running experiments on {dataset_name} with HERO")
    print(f"{'='*60}")

    try:
        for anchor_type in ['Origin']:
            results = run_hyperparameter_search(
                dataset_name,
                mc_runs=mc_runs,
                patience=patience,
                anchor_type = anchor_type
            )
    
            print("\n" + "="*80)
            print(f"FINAL SUMMARY - {dataset_name}")
            print("="*80)
    
            for model_name, model_results in results.items():
    
                baseline = model_results["baseline"]
                hero = model_results["hero"]
                improvement = model_results["improvement"]
    
                print(
                    f"anchor_type {anchor_type}"
                    f"{model_name:8}: "
                   f"Baseline={baseline['acc']:.4f} → "
                    f"HERO {anchor_type}={hero['acc']:.4f} "
                    f"({improvement:+.2f}%)"
                )

    except Exception as e:

        print(f"Error while running {dataset_name}: {e}")
        traceback.print_exc()

