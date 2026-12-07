"""MuleNet additions to the vendored trainer that need neither torch nor PyG.

Per-run export of val/test probabilities and the run metrics file, plus the
edge-id tables written with the dataset. The module imports nothing from
MegaGNN so that it can be unit tested on its own.
"""
import copy
import hashlib
import json
import logging
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SPLITS = ('val', 'test')
IN_PROGRESS = 'in_progress'
F1_TOLERANCE = 1e-6
SCORES_SCHEMA = pa.schema([('edge_id', pa.int64()), ('split', pa.string()),
                           ('prob', pa.float32()), ('label', pa.int8())])

# Settings that differ between runs of the same model without changing what
# is trained, so they are left out of the config hash.
_VOLATILE = (('out_dir',), ('run_dir',), ('cfg_dest',), ('seed',), ('device',),
             ('name_tag',), ('params',), ('wandb',), ('dataset', 'dir'),
             ('train', 'resume_from'), ('train', 'auto_resume'),
             ('train', 'max_wall_hours'))


def model_name(dataset_name, multi_edge_agg, edge_updates):
    if dataset_name != 'Small-HI':
        raise ValueError(f"MuleNet runs only AML Small-HI, got '{dataset_name}'")
    if multi_edge_agg:
        return 'mega_pna'
    if edge_updates:
        return 'multi_pna_eu'
    raise ValueError('config is neither MEGA-PNA (gnn.multi_edge_agg) nor '
                     'Multi-PNA+EU (gnn.edge_updates)')


def config_sha256(cfg_dict):
    cfg_dict = copy.deepcopy(cfg_dict)
    for path in _VOLATILE:
        node = cfg_dict
        for key in path[:-1]:
            node = node.get(key, {})
        node.pop(path[-1], None)
    blob = json.dumps(cfg_dict, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def f1_binary(prob, label, thresh):
    """F1 of class 1 under the trainer's rule: predict 1 when prob > thresh.

    Mirrors Logger._get_pred_int followed by sklearn's f1_score, including the
    float32 comparison against the threshold.
    """
    pred = np.asarray(prob, dtype=np.float32) > np.float32(thresh)
    true = np.asarray(label) == 1
    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & ~true))
    fn = int(np.sum(~pred & true))
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


class ScoreCollector:
    """Per-edge scores of one split, gathered batch by batch in one evaluation."""

    def __init__(self):
        self._ids, self._prob, self._label = [], [], []

    def add(self, edge_ids, prob, label):
        edge_ids, prob, label = (np.asarray(a).reshape(-1)
                                 for a in (edge_ids, prob, label))
        if not len(edge_ids) == len(prob) == len(label):
            raise ValueError(f'batch has {len(edge_ids)} edge ids, {len(prob)} '
                             f'scores and {len(label)} labels')
        if np.any((label != 0) & (label != 1)):
            raise ValueError('labels are not binary')
        self._ids.append(edge_ids.astype(np.int64))
        self._prob.append(prob.astype(np.float32))
        self._label.append(label.astype(np.int8))

    def arrays(self):
        if not self._ids:
            return (np.empty(0, np.int64), np.empty(0, np.float32),
                    np.empty(0, np.int8))
        return (np.concatenate(self._ids), np.concatenate(self._prob),
                np.concatenate(self._label))


def scores_frame(collectors):
    parts = []
    for split in SPLITS:
        edge_id, prob, label = collectors[split].arrays()
        parts.append(pd.DataFrame({'edge_id': edge_id, 'split': split,
                                   'prob': prob, 'label': label}))
    return pd.concat(parts, ignore_index=True)


def _write_atomic(path, write):
    tmp = path + '.tmp'
    write(tmp)
    os.replace(tmp, path)


def write_scores(frame, path):
    table = pa.Table.from_pandas(frame, schema=SCORES_SCHEMA, preserve_index=False)
    _write_atomic(path, lambda tmp: pq.write_table(table, tmp))


def write_json(obj, path):
    def write(tmp):
        with open(tmp, 'w') as f:
            json.dump(obj, f, indent=2)
    _write_atomic(path, write)


def check_scores(frame, logged_f1, thresh, ndigits):
    """Recompute F1 per split from the exported probabilities.

    Logs EXPORT_MISMATCH when it differs from the F1 the trainer logged, which
    is rounded to `ndigits` places, and returns whether all splits agree.
    """
    ok = True
    for split in SPLITS:
        rows = frame[frame['split'] == split]
        recomputed = round(f1_binary(rows['prob'], rows['label'], thresh), ndigits)
        if abs(recomputed - logged_f1[split]) > F1_TOLERANCE:
            logging.error('EXPORT_MISMATCH split=%s exported_f1=%s logged_f1=%s',
                          split, recomputed, logged_f1[split])
            ok = False
    return ok


def check_coverage(frame, expected):
    """Logs EXPORT_COVERAGE when a split is not scored exactly once per edge."""
    ok = True
    for split in SPLITS:
        ids = frame.loc[frame['split'] == split, 'edge_id']
        if len(ids) != expected[split] or ids.nunique() != len(ids):
            logging.error('EXPORT_COVERAGE split=%s rows=%d unique=%d expected=%d',
                          split, len(ids), ids.nunique(), expected[split])
            ok = False
    return ok


def best_from_perf(epoch, val_perf, test_perf):
    return {'epoch': epoch,
            'val_f1': val_perf['f1'],
            'test_f1': test_perf['f1'],
            'test_precision': test_perf['precision'],
            'test_recall': test_perf['recall'],
            'test_pr_auc': test_perf['pr-auc']}


class RunExport:
    """Writes `edge_scores.parquet` and `run_metrics.json` under `export_dir`.

    The scores are rewritten whenever the validation F1 beats the best one so
    far, using the same strict comparison as the trainer's argmax over epochs.
    `best` is the state to carry across a resume.
    """

    def __init__(self, export_dir, meta, expected, thresh, ndigits, best=None):
        self.export_dir = export_dir
        self.meta = meta
        self.expected = expected
        self.thresh = thresh
        self.ndigits = ndigits
        self.best = best
        os.makedirs(export_dir, exist_ok=True)

    def update(self, epoch, val_perf, test_perf, collectors, epochs_run,
               train_seconds):
        if self.best is not None and val_perf['f1'] <= self.best['val_f1']:
            return False
        frame = scores_frame(collectors)
        write_scores(frame, os.path.join(self.export_dir, 'edge_scores.parquet'))
        check_scores(frame, {'val': val_perf['f1'], 'test': test_perf['f1']},
                     self.thresh, self.ndigits)
        check_coverage(frame, self.expected)
        self.best = best_from_perf(epoch, val_perf, test_perf)
        self.write_metrics(epochs_run, train_seconds, IN_PROGRESS)
        return True

    def write_metrics(self, epochs_run, train_seconds, stopped_reason):
        write_json({
            'model': self.meta['model'],
            'seed': self.meta['seed'],
            'config_sha256': self.meta['config_sha256'],
            'code_version': self.meta['code_version'],
            'best_epoch': self.best['epoch'],
            'epochs_run': epochs_run,
            'val_f1': self.best['val_f1'],
            'test_f1': self.best['test_f1'],
            'test_precision': self.best['test_precision'],
            'test_recall': self.best['test_recall'],
            'test_pr_auc': self.best['test_pr_auc'],
            'train_seconds': train_seconds,
            'gpu_name': self.meta['gpu_name'],
            'torch_version': self.meta['torch_version'],
            'stopped_reason': stopped_reason,
            'target_epochs': self.meta['target_epochs'],
        }, os.path.join(self.export_dir, 'run_metrics.json'))


def edge_map_frame(edge_ids):
    """EdgeID to the 0-based data row of the raw transactions CSV.

    format_dataset numbers the edges by raw row, so the two are equal. The
    check keeps that true if the numbering ever changes.
    """
    edge_ids = np.sort(np.asarray(edge_ids, dtype=np.int64))
    if not np.array_equal(edge_ids, np.arange(len(edge_ids))):
        raise ValueError('EdgeID is not a permutation of 0..n-1, so it is no '
                         'longer the raw row index')
    return pd.DataFrame({'edge_id': edge_ids, 'raw_row': edge_ids.copy()})


def split_ids_frame(edge_ids, split_positions):
    """Split of every edge, from positions into `edge_ids` per split name."""
    edge_ids = np.asarray(edge_ids, dtype=np.int64)
    split = np.full(len(edge_ids), '', dtype=object)
    for name, positions in split_positions.items():
        positions = np.asarray(positions, dtype=np.int64)
        if np.any(split[positions] != ''):
            raise ValueError(f"split '{name}' overlaps another split")
        split[positions] = name
    if np.any(split == ''):
        raise ValueError('some edges belong to no split')
    order = np.argsort(edge_ids)
    return pd.DataFrame({'edge_id': edge_ids[order], 'split': split[order]})
