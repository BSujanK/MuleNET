"""MuleNet additions to the vendored trainer that need neither torch nor PyG.

Per-run export of val/test probabilities and the run metrics file, the
edge-id tables written with the dataset, the wall-clock stop rule and resume
bookkeeping. The module imports nothing from MegaGNN so that it can be unit
tested on its own.
"""
import copy
import hashlib
import json
import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SPLITS = ('val', 'test')
IN_PROGRESS = 'in_progress'
F1_TOLERANCE = 1e-6
SCORES_SCHEMA = pa.schema([('edge_id', pa.int64()), ('split', pa.string()),
                           ('prob', pa.float32()), ('label', pa.int8())])
EDGE_MAP_SCHEMA = pa.schema([('EdgeID', pa.int64()), ('raw_row', pa.int64())])
SPLIT_IDS_SCHEMA = pa.schema([('edge_id', pa.int64()), ('split', pa.string())])
BEST_METADATA = b'mulenet.best'

# Settings that differ between runs of the same model without changing what
# is trained, so they are left out of the config hash.
_VOLATILE = (('out_dir',), ('run_dir',), ('cfg_dest',), ('seed',), ('device',),
             ('name_tag',), ('params',), ('wandb',), ('dataset', 'dir'),
             ('train', 'resume_from'), ('train', 'auto_resume'),
             ('train', 'max_wall_hours'))


def model_name(multi_edge_agg):
    return 'mega_pna' if multi_edge_agg else 'multi_pna_eu'


def config_sha256(cfg_dict):
    cfg_dict = copy.deepcopy(cfg_dict)
    for path in _VOLATILE:
        node = cfg_dict
        for key in path[:-1]:
            node = node.get(key, {})
        node.pop(path[-1], None)
    blob = json.dumps(cfg_dict, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def should_stop(elapsed_seconds, epoch_seconds, max_wall_hours):
    """True when another epoch of the mean length would cross the wall limit."""
    if max_wall_hours <= 0 or not epoch_seconds:
        return False
    mean_epoch = sum(epoch_seconds) / len(epoch_seconds)
    return elapsed_seconds + mean_epoch > max_wall_hours * 3600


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
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.',
                                     suffix='.tmp', delete=False) as f:
        tmp = Path(f.name)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_parquet(frame, path, schema):
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    _write_atomic(path, lambda tmp: pq.write_table(table, tmp))


def write_scores(frame, path, best=None):
    schema = SCORES_SCHEMA
    if best is not None:
        schema = schema.with_metadata({BEST_METADATA: json.dumps(best)})
    _write_parquet(frame, path, schema)


def write_json(obj, path):
    def write(tmp):
        with open(tmp, 'w') as f:
            json.dump(obj, f, indent=2)
    _write_atomic(path, write)


def read_run_metrics(export_dir):
    export_dir = Path(export_dir)
    scores = export_dir / 'edge_scores.parquet'
    if not scores.is_file():
        return None
    metrics = export_dir / 'run_metrics.json'
    result = None
    if metrics.is_file():
        with metrics.open() as f:
            result = json.load(f)
    # The Parquet footer travels with the scores if a process stops between
    # the two atomic replaces. Older exports have only the JSON.
    metadata = pq.read_schema(scores).metadata or {}
    if BEST_METADATA in metadata:
        best = json.loads(metadata[BEST_METADATA])
        best['best_epoch'] = best.pop('epoch')
        result = {**(result or {}), **best}
    return result


def check_scores(frame, logged_f1, thresh, ndigits):
    """Recompute F1 per split from the exported probabilities.

    Logs EXPORT_MISMATCH when it differs from the F1 the trainer logged, which
    is rounded to `ndigits` places, and returns whether all splits agree.
    """
    ok = True
    for split in SPLITS:
        rows = frame[frame['split'] == split]
        recomputed = round(f1_binary(rows['prob'], rows['label'], thresh), ndigits)
        if not np.isfinite(logged_f1[split]) or abs(recomputed - logged_f1[split]) > F1_TOLERANCE:
            logging.error('EXPORT_MISMATCH split=%s exported_f1=%s logged_f1=%s',
                          split, recomputed, logged_f1[split])
            ok = False
    return ok


def check_coverage(frame, expected):
    """Logs EXPORT_COVERAGE when a split is not scored exactly once per edge.

    When expected contains edge IDs, they must be sorted.
    """
    ok = True
    for split in SPLITS:
        ids = frame.loc[frame['split'] == split, 'edge_id']
        split_ids = expected[split]
        count = split_ids if isinstance(split_ids, int) else len(split_ids)
        if len(ids) != count or ids.nunique() != len(ids):
            logging.error('EXPORT_COVERAGE split=%s rows=%d unique=%d expected=%d',
                          split, len(ids), ids.nunique(), count)
            ok = False
        elif not isinstance(split_ids, int) and not np.array_equal(
                np.sort(ids.to_numpy()), split_ids):
            logging.error('EXPORT_COVERAGE split=%s contains unexpected edge IDs', split)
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
        if not check_coverage(frame, self.expected):
            raise ValueError('cannot export incomplete val/test scores')
        best = best_from_perf(epoch, val_perf, test_perf)
        write_scores(frame, os.path.join(self.export_dir, 'edge_scores.parquet'), best)
        check_scores(frame, {'val': val_perf['f1'], 'test': test_perf['f1']},
                     self.thresh, self.ndigits)
        self.best = best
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


def copy_run_dir(src, dst):
    """Copy a run directory without carrying over read-only permission bits.

    The source may sit on a read-only mount such as /kaggle/input.
    """
    src, dst = Path(src).resolve(strict=True), Path(dst).resolve()
    if not src.is_dir():
        raise NotADirectoryError(src)
    if src == dst or src in dst.parents or dst in src.parents:
        raise ValueError('train.resume_from must be separate from the new run directory')
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError(f'resume destination is not empty: {dst}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        staging = Path(temp) / dst.name
        # Copy contents without applying the read-only source permissions.
        for root, _, files in os.walk(src):
            target = staging / Path(root).relative_to(src)
            target.mkdir(parents=True, exist_ok=True)
            for name in files:
                shutil.copyfile(Path(root) / name, target / name)
        if dst.exists():
            dst.rmdir()
        staging.replace(dst)


def edge_map_frame(edge_ids):
    """EdgeID to the 0-based data row of the raw transactions CSV.

    format_dataset numbers the edges by raw row, so the two are equal. The
    check keeps that true if the numbering ever changes.
    """
    edge_ids = np.sort(np.asarray(edge_ids, dtype=np.int64))
    if not np.array_equal(edge_ids, np.arange(len(edge_ids))):
        raise ValueError('EdgeID is not a permutation of 0..n-1, so it is no '
                         'longer the raw row index')
    return pd.DataFrame({'EdgeID': edge_ids, 'raw_row': edge_ids.copy()})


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


def write_dataset_exports(processed_dir, edge_ids, split_positions):
    processed_dir = Path(processed_dir)
    _write_parquet(edge_map_frame(edge_ids), processed_dir / 'edge_map.parquet', EDGE_MAP_SCHEMA)
    _write_parquet(split_ids_frame(edge_ids, split_positions),
                   processed_dir / 'split_ids.parquet', SPLIT_IDS_SCHEMA)


def format_transactions(in_path, out_path, datatable=None):
    """Assign IDs in raw row order, then sort by timestamp, keeping ties stable."""
    if datatable is None:
        raw = pd.read_csv(in_path, dtype=str, keep_default_na=False, skipinitialspace=True)
        fields = list(raw.columns)
        rows = raw.itertuples(index=False, name=None)
    else:
        raw = datatable.fread(str(in_path), columns=datatable.str32)
        fields = list(raw.names)
        rows = _datatable_rows(raw)

    columns = (fields.index('Timestamp'), fields.index('From Bank'), 2,
               fields.index('To Bank'), 4, fields.index('Amount Received'),
               fields.index('Receiving Currency'), fields.index('Amount Paid'),
               fields.index('Payment Currency'), fields.index('Payment Format'),
               fields.index('Is Laundering'))

    currency, payment_format, account = {}, {}, {}
    header = ('EdgeID,from_id,to_id,Timestamp,Amount Sent,Sent Currency,'
              'Amount Received,Received Currency,Payment Format,Is Laundering\n')

    def write(tmp):
        first_ts = None
        with tmp.open('w', newline='') as writer:
            writer.write(header)
            for i, row in enumerate(rows):
                (ts, from_bank, from_account, to_bank, to_account, received,
                 receive_currency, paid, pay_currency, fmt, label) = (row[j] for j in columns)
                date = datetime.strptime(ts, '%Y/%m/%d %H:%M')
                if first_ts is None:
                    first_ts = datetime(date.year, date.month, date.day).timestamp() - 10
                cur1 = currency.setdefault(receive_currency, len(currency))
                cur2 = currency.setdefault(pay_currency, len(currency))
                fmt = payment_format.setdefault(fmt, len(payment_format))
                from_id = account.setdefault(from_bank + from_account, len(account))
                to_id = account.setdefault(to_bank + to_account, len(account))
                writer.write('%d,%d,%d,%d,%f,%d,%f,%d,%d,%d\n' %
                             (i, from_id, to_id, date.timestamp() - first_ts,
                              float(paid), cur2, float(received), cur1, fmt, int(label)))
        # Keep the six-decimal amounts generated above and use the same stable
        # sort and line endings regardless of the CSV reader.
        formatted = pd.read_csv(tmp, dtype={'Amount Sent': str, 'Amount Received': str})
        formatted.sort_values('Timestamp', kind='stable').to_csv(
            tmp, index=False, lineterminator='\n')

    _write_atomic(out_path, write)


def _datatable_rows(raw):
    for start in range(0, raw.nrows, 65536):
        yield from zip(*raw[start:start + 65536, :].to_list())


@contextmanager
def dataset_lock(path):
    """Serialize cache checks and writes using a persistent lock file."""
    try:
        import fcntl
    except ImportError:
        import msvcrt

        with open(path, 'a+b') as lock:
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            yield
    else:
        with open(path, 'a+b') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            yield
