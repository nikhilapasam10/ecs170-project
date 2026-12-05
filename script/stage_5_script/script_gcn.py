'''
Stage 5 GCN experiments for graph node classification.

'''

import argparse
import csv
import json
import os
import random
import numpy as np
import torch

from local_code.stage_5_code.dataset_loader import Dataset_Loader
from local_code.stage_5_code.evaluation_metrics import Evaluate_Metrics
from local_code.stage_5_code.method_gcn import Method_GCN
from local_code.stage_5_code.result_saver import Result_Saver

BASE_SEED = 2 
DEFAULT_NUM_SEEDS = 5
DATASETS = ['cora', 'pubmed', 'citeseer']
METRICS = ['accuracy', 'precision', 'recall', 'f1']
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA_DIR = os.path.join(REPO_ROOT, 'data', 'stage_5_data')
RESULT_DIR = os.path.join(REPO_ROOT, 'result', 'stage_5_result')

# per-dataset training hyper-parameters
DATASET_CONFIG = {
    'cora': {'hidden_dim': 16, 'dropout': 0.5, 'learning_rate': 0.01,
             'weight_decay': 5e-4, 'max_epoch': 200, 'patience': None},
    'citeseer': {'hidden_dim': 16, 'dropout': 0.5, 'learning_rate': 0.01,
                 'weight_decay': 5e-4, 'max_epoch': 200, 'patience': None},
    'pubmed': {'hidden_dim': 16, 'dropout': 0.5, 'learning_rate': 0.01,
               'weight_decay': 5e-4, 'max_epoch': 200, 'patience': None},
}

# ablation variants
ABLATION_VARIANTS = [
    ('Baseline (2-layer, h=16, drop=0.5)', {}),
    ('1 layer (no hidden)', {'num_layers': 1}),
    ('3 layers', {'num_layers': 3}),
    ('Hidden = 8', {'hidden_dim': 8}),
    ('Hidden = 32', {'hidden_dim': 32}),
    ('Hidden = 64', {'hidden_dim': 64}),
    ('No dropout (drop=0.0)', {'dropout': 0.0}),
]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_dataset(dataset_name, seed):
    set_seed(seed)
    data_obj = Dataset_Loader(dName=dataset_name)
    data_obj.dataset_source_folder_path = os.path.join(DATA_DIR, dataset_name)
    data = data_obj.load()
    graph = data['graph']
    splits = data['train_test_val']
    labels = graph['y']
    return {
        'features': graph['X'],
        'adj': graph['utility']['A'],
        'labels': labels,
        'idx_train': splits['idx_train'],
        'idx_val': splits['idx_val'],
        'idx_test': splits['idx_test'],
        'true_y': labels[splits['idx_test']].cpu().numpy(),
        'num_features': data['num_features'],
        'num_classes': data['num_classes'],
    }

def train_and_evaluate(ds, model_name, config, seed, verbose=True):
    '''Train one GCN with the given config and seed; return (score, model, pred_y).'''
    set_seed(seed)
    model = Method_GCN(
        model_name, '',
        num_features=ds['num_features'],
        num_classes=ds['num_classes'],
        **config,
    )
    model.verbose = verbose
    pred_y = model.run(ds['features'], ds['adj'], ds['labels'],
                       ds['idx_train'], ds['idx_val'], ds['idx_test'])
    evaluator = Evaluate_Metrics('metrics', '')
    evaluator.data = {'true_y': ds['true_y'], 'pred_y': pred_y}
    score = {k: float(v) for k, v in evaluator.evaluate().items()}
    return score, model, pred_y

def aggregate(scores):
    '''List of per-seed score dicts -> {metric: {'mean': .., 'std': ..}}.'''
    return {m: {'mean': float(np.mean([s[m] for s in scores])),
                'std': float(np.std([s[m] for s in scores]))}
            for m in METRICS}

def fmt(agg, metric):
    return f'{agg[metric]["mean"]:.4f} ± {agg[metric]["std"]:.4f}'

def save_history(name, history):
    os.makedirs(RESULT_DIR, exist_ok=True)
    csv_path = os.path.join(RESULT_DIR, f'{name}_history.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc'])
        rows = zip(history['train_loss'], history['train_acc'],
                   history['val_loss'], history['val_acc'])
        for i, (tl, ta, vl, va) in enumerate(rows, start=1):
            w.writerow([i, f'{tl:.6f}', f'{ta:.6f}', f'{vl:.6f}', f'{va:.6f}'])
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print(f'matplotlib not installed, saved {csv_path}')
        return
    epochs = np.arange(1, len(history['train_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, history['train_loss'], 'b-', label='train')
    ax1.plot(epochs, history['val_loss'], 'r-', label='val')
    ax1.set(title='Loss', xlabel='Epoch', ylabel='NLL Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax2.plot(epochs, np.array(history['train_acc']) * 100.0, 'b-', label='train')
    ax2.plot(epochs, np.array(history['val_acc']) * 100.0, 'r-', label='val')
    ax2.set(title='Accuracy', xlabel='Epoch', ylabel='Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig.suptitle(name.replace('_', ' ').title())
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, f'{name}_learning_curve.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

def save_pickle(name, data):
    saver = Result_Saver('saver', '')
    saver.result_destination_folder_path = RESULT_DIR
    saver.result_destination_file_name = name
    saver.data = data
    saver.save()

def run_dataset(dataset_name, seeds):
    print(f'\n===== {dataset_name.upper()} =====')
    config = DATASET_CONFIG[dataset_name]
    per_seed = []
    for i, seed in enumerate(seeds):
        print(f'--- seed {seed} ---')
        ds = load_dataset(dataset_name, seed)
        score, model, pred_y = train_and_evaluate(
            ds, f'{dataset_name}-gcn', config, seed, verbose=(i == 0))
        per_seed.append(score)
        print(f'  seed {seed}: {score}')
        # learning curves and predictions come from the first seed's run
        if i == 0:
            history = {
                'train_loss': model.train_loss_history,
                'train_acc': model.train_acc_history,
                'val_loss': model.val_loss_history,
                'val_acc': model.val_acc_history,
            }
            save_history(dataset_name, history)
            save_pickle(f'{dataset_name}_prediction_result.pkl', {
                'seed': seed,
                'pred_y': pred_y,
                'true_y': ds['true_y'],
                'scores': score,
                'history': history,
                'config': config,
            })
    agg = aggregate(per_seed)
    print(f'{dataset_name.upper()} test scores over {len(seeds)} seeds: '
          + ', '.join(f'{m}={fmt(agg, m)}' for m in METRICS))
    return {'seeds': list(seeds), 'per_seed': per_seed, 'aggregate': agg}

def write_summary(results, seeds):
    json_path = os.path.join(RESULT_DIR, 'summary.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    txt_path = os.path.join(RESULT_DIR, 'summary.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('Stage 5 GCN Node Classification Summary\n')
        f.write(f'Mean ± std over {len(seeds)} seeds: {seeds}\n\n')
        f.write(summary_table(results))
    print(f'\nsummary saved to {txt_path} and {json_path}')

def summary_table(results):
    lines = ['Dataset   | Accuracy        | Precision       | Recall          | F1',
             '----------+-----------------+-----------------+-----------------+----------------']
    for name, res in results.items():
        agg = res['aggregate']
        lines.append(f'{name:<9} | ' + ' | '.join(fmt(agg, m) for m in METRICS))
    return '\n'.join(lines) + '\n'

def run_ablation(seeds):
    '''Vary depth, hidden width, and dropout, comparing test metrics
    (mean ± std over seeds) across all three datasets.'''
    print('\n========== ABLATION STUDIES ==========')
    rows = []
    for dataset_name in DATASETS:
        print(f'\n----- ablation on {dataset_name.upper()} -----')
        datasets_by_seed = {seed: load_dataset(dataset_name, seed) for seed in seeds}

        for label, overrides in ABLATION_VARIANTS:
            config = dict(DATASET_CONFIG[dataset_name])
            config.update(overrides)
            scores = [
                train_and_evaluate(datasets_by_seed[seed],
                                   f'{dataset_name}-gcn-ablation',
                                   config, seed, verbose=False)[0]
                for seed in seeds
            ]
            agg = aggregate(scores)
            rows.append((dataset_name, label, agg))
            print(f'  {label:<36} ' + ' '.join(f'{m}={fmt(agg, m)}' for m in METRICS))
    csv_path = os.path.join(RESULT_DIR, 'ablation_results.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)   # quotes labels that contain commas
        header = ['dataset', 'variant', 'num_seeds']
        for m in METRICS:
            header += [f'{m}_mean', f'{m}_std']
        w.writerow(header)
        for dataset_name, label, agg in rows:
            row = [dataset_name, label, len(seeds)]
            for m in METRICS:
                row += [agg[m]['mean'], agg[m]['std']]
            w.writerow(row)
    print(f'\nablation results saved to {csv_path}')
    return rows

def parse_args():
    parser = argparse.ArgumentParser(description='Stage 5 GCN experiments')
    parser.add_argument('--ablation', action='store_true',
                        help='also run the (optional) ablation studies')
    parser.add_argument('--num-seeds', type=int, default=DEFAULT_NUM_SEEDS,
                        help=f'number of random seeds (default {DEFAULT_NUM_SEEDS})')
    return parser.parse_args()

def main():
    args = parse_args()
    seeds = [BASE_SEED + i for i in range(args.num_seeds)]
    os.makedirs(RESULT_DIR, exist_ok=True)
    results = {name: run_dataset(name, seeds) for name in DATASETS}
    write_summary(results, seeds)
    print(f'\n===== FINAL RESULTS (mean ± std over {len(seeds)} seeds) =====')
    print(summary_table(results))
    if args.ablation:
        run_ablation(seeds)

if __name__ == '__main__':
    main()
