import copy
import logging
import os
import time
from typing import List, Optional, Dict, Any, Union, Tuple

import torch
import numpy as np
import yaml
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader
from torch_geometric.nn import summary

from MegaGNN.graphgym.checkpoint import (
    clean_ckpt,
    load_ckpt,
    restore_rng_state,
    rng_state,
    save_ckpt,
)

from MegaGNN.graphgym.config import cfg
from MegaGNN.graphgym.loss import compute_loss
from MegaGNN.graphgym.register import register_train
from MegaGNN.graphgym.utils.epoch import is_ckpt_epoch, is_eval_epoch
from MegaGNN.graphgym.utils.comp_budget import params_count

from MegaGNN.utils import make_wandb_name, cfg_to_dict, flatten_dict
from MegaGNN.logger import CustomLogger
from MegaGNN.mulenet import (SPLITS, RunExport, ScoreCollector, config_sha256,
                             model_name, read_run_metrics, should_stop)

from .utils import add_missing_rev_edges

def train_epoch(
    logger: CustomLogger,
    loader: DataLoader,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: _LRScheduler,
    batch_accumulation: int
) -> None:
    """Train the model for one epoch.
    
    Args:
        logger: Logger for tracking training statistics
        loader: DataLoader for training data
        model: Neural network model
        optimizer: PyTorch optimizer
        scheduler: Learning rate scheduler
        batch_accumulation: Number of batches to accumulate gradients before updating
    """
    model.train()
    optimizer.zero_grad()

    time_start = time.time()
    for it,batch in enumerate(loader):
        batch.split = 'train'
        batch.to(torch.device(cfg.device))

        pred, true = model(batch) # pred is logits 
        time_used = time.time() - time_start

        loss, pred_score = compute_loss(pred, true) # pred_score is probability, after sigmoid
        _true = true.detach().to('cpu', non_blocking=True)
        _pred = pred_score.detach().to('cpu', non_blocking=True)
        
        loss.backward()

        if ((it + 1) % batch_accumulation == 0) or (it + 1 == len(loader)):
            if cfg.optim.clip_grad_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                            cfg.optim.clip_grad_norm_value)
            optimizer.step()
            optimizer.zero_grad()
        
        cfg.params = params_count(model)
        logger.update_stats(true=_true,
                            pred=_pred, 
                            loss=loss.detach().cpu().item(),
                            lr=scheduler.get_last_lr()[0],
                            time_used=time_used,
                            params=cfg.params, 
                            index = None
                            )
        time_start = time.time()
    scheduler.step()


def batch_edge_ids(batch, model, split):
    """EdgeIDs of the rows that the edge head scores, in the head's row order.

    Repeats the row selection of HeteroGNNEdgeHead._apply_index. The head scores
    the sampled edges whose index in the split graph is that of a seed edge of
    this batch; `input_id` is the position of a seed in the split's seed list.
    The sampled subgraph is not in seed order, and its edge indices are local
    to the split graph, so neither says which transaction a row is. The edge_id
    attribute of the split graph, sliced with the sampled edges, does.
    """
    store = batch[cfg.dataset.task_entity]
    seeds = getattr(model.post_mp, f'{split}_inds')[store.input_id]
    return store.edge_id[torch.isin(store.e_id, seeds)]


def missing_seed_batch(batch, graph, split_inds):
    """Build an export-only batch for seeds omitted by neighbor sampling."""
    task = cfg.dataset.task_entity
    store = batch[task]
    seeds = split_inds[store.input_id]
    missing = ~torch.isin(seeds, store.e_id)
    if not missing.any():
        return None

    extra = copy.copy(batch)
    target = extra[task]
    target.input_id = store.input_id[missing]
    e_ids = seeds[missing]
    endpoints = store.edge_label_index[:, missing]
    target.edge_index = torch.cat((store.edge_index, endpoints), dim=1)
    target.e_id = torch.cat((store.e_id, e_ids))
    for name in ('edge_id', 'y', 'edge_attr', 'simp_edge_batch', 'currency_type'):
        if name in store:
            target[name] = torch.cat((store[name], graph[task][name][e_ids]))
    return extra


def collect_scores(collector, batch, model, split, pred_score, true):
    prob = pred_score.exp()[:, 1] if pred_score.ndim == 2 else pred_score
    collector.add(batch_edge_ids(batch, model, split).cpu().numpy(),
                  prob.detach().cpu().numpy(), true.detach().cpu().numpy())


@torch.no_grad()
def eval_epoch(
    logger: CustomLogger,
    loader: DataLoader,
    model: nn.Module, 
    split: str,
    collector: Optional[ScoreCollector] = None
    ) -> None:
    """Evaluate the model on a dataset.
    
    Args:
        logger: Logger for tracking evaluation statistics
        loader: DataLoader for evaluation data
        model: Neural network model
        collector: If given, receives the EdgeID, score and label of every
            scored row
    """
    model.eval()
    time_start = time.time()
    if collector is not None:
        split_inds = getattr(model.post_mp, f'{split}_inds').cpu()
        graph = loader.loader.data
    
    for batch in loader:
        batch.split = split
        extra = missing_seed_batch(batch, graph, split_inds) if collector is not None else None
        batch.to(torch.device(cfg.device))
        pred, true = model(batch)

        loss, pred_score = compute_loss(pred, true)
        _true = true.detach().to('cpu', non_blocking=True)
        _pred = pred_score.detach().to('cpu', non_blocking=True)

        if collector is not None:
            collect_scores(collector, batch, model, split, pred_score, true)
        
        logger.update_stats(true=_true,
                            pred=_pred,
                            loss=loss.detach().cpu().item(),
                            lr=0, time_used=time.time() - time_start,
                            params=cfg.params, index=None)
        if extra is not None:
            # Keep the original sampled predictions and metric input intact.
            del batch
            extra.to(torch.device(cfg.device))
            pred, true = model(extra)
            _, pred_score = compute_loss(pred, true)
            collect_scores(collector, extra, model, split, pred_score, true)
        time_start = time.time()


def setup_wandb(cfg) -> Optional[Any]:
    """Initialize Weights & Biases logging if enabled."""
    if not cfg.wandb.use:
        return None
    
    try:
        import wandb
    except ImportError:
        raise ImportError('WandB is not installed.')
    
    wandb_name = cfg.wandb.name if cfg.wandb.name else make_wandb_name(cfg)
    run = wandb.init(
        entity=cfg.wandb.entity,
        project=cfg.wandb.project,
        name=wandb_name,
        dir=cfg.wandb.save_dir
    )
    run.config.update(cfg_to_dict(cfg))
    return run


def setup_export(model, loaders, best):
    """Build the exporter of val/test scores, or fail before training starts."""
    if cfg.metric_best != 'f1' or cfg.metric_agg != 'argmax' or cfg.gnn.head != 'hetero_edge':
        raise ValueError('The score export needs metric_best f1, metric_agg argmax '
                         'and the hetero_edge head')
    gpu_name = (torch.cuda.get_device_name(torch.device(cfg.device))
                if cfg.device.startswith('cuda') else 'cpu')
    meta = {
        'model': model_name(cfg.gnn.multi_edge_agg),
        'seed': cfg.seed,
        'config_sha256': config_sha256(yaml.safe_load(cfg.dump())),
        'code_version': os.environ.get('MULENET_COMMIT', 'unknown'),
        'gpu_name': gpu_name,
        'torch_version': torch.__version__,
        'target_epochs': cfg.optim.max_epoch,
    }
    task = cfg.dataset.task_entity
    expected = {split: np.sort(loader.loader.data[task].edge_id[
                    getattr(model.post_mp, f'{split}_inds').cpu()].numpy())
                for split, loader in zip(SPLITS, loaders[1:])}
    return RunExport(os.path.join(cfg.run_dir, 'export'), meta, expected,
                     cfg.model.thresh, cfg.round, best=best)


@register_train('custom')
def custom_train(
    loggers: List[CustomLogger],
    loaders: List[DataLoader],
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: _LRScheduler,
    wall_start: Optional[float] = None,
) -> None:
    """
    Customized training pipeline.

    Args:
        loggers: List of loggers for different data splits (train/val/test)
        loaders: List of data loaders for different splits
        model: Neural Network model to train
        optimizer: PyTorch optimizer
        scheduler: PyTorch learning rate scheduler

    Features:
        - Automatic checkpoint loading and saving
        - Weights & Biases integration for experiment tracking
        - Performance metrics tracking across splits
        - Configurable evaluation and checkpointing frequencies
        - Support for best model checkpointing
    """
    if wall_start is None:
        wall_start = time.perf_counter()
    start_epoch, state = 0, {}
    export_run = cfg.dataset.format == 'AML' and cfg.dataset.name == 'Small-HI'
    resumable = export_run or cfg.train.max_wall_hours > 0 or bool(cfg.train.resume_from)
    if cfg.train.auto_resume:
        if resumable:
            start_epoch = load_ckpt(model, optimizer, scheduler, cfg.train.epoch_resume, state)
            if cfg.train.resume_from and not start_epoch:
                raise FileNotFoundError('no checkpoint found in train.resume_from')
        else:
            # The upstream auto_resume path is also used for fine-tuning.
            start_epoch = load_ckpt(model, epoch=cfg.train.epoch_resume)
    if start_epoch == cfg.optim.max_epoch:
        logging.info('Checkpoint found, Task already done')
    else:
        logging.info('Start from epoch %s', start_epoch)


    # Training setup
    num_splits = len(loggers)
    split_names = [ 'val','test']
    full_epoch_times = []
    perf = state.get('perf', [[] for _ in range(num_splits)])
    prior_seconds = state.get('train_seconds', 0.0)
    export = None
    if export_run:
        best = state.get('best')
        if start_epoch:
            prior_export = read_run_metrics(os.path.join(cfg.run_dir, 'export'))
            # Older checkpoints may have no extra state. An interrupted run
            # can also have published a best score after its last checkpoint.
            if prior_export is not None and (best is None or prior_export['val_f1'] > best['val_f1']):
                best = {key: prior_export[key] for key in
                        ('val_f1', 'test_f1', 'test_precision', 'test_recall', 'test_pr_auc')}
                best['epoch'] = prior_export['best_epoch']
        export = setup_export(model, loaders, best)

    # Zero-shot evaluation: Evaluate loaded checkpoint before any training
    if cfg.train.auto_resume and start_epoch > 0 and not resumable:
        logging.info('='*80)
        logging.info('ZERO-SHOT EVALUATION: Testing loaded checkpoint before training')
        logging.info('='*80)
        
        # Evaluate on all splits (val and test)
        for i in range(1, num_splits):
            eval_epoch(loggers[i], loaders[i], model, split=split_names[i-1])
            zero_shot_perf = loggers[i].write_epoch(start_epoch - 1)
            
            logging.info(f'Zero-shot {split_names[i-1]} performance:')
            for metric, value in zero_shot_perf.items():
                logging.info(f'  {split_names[i-1]}_{metric}: {value:.4f}')
        
        logging.info('='*80)

    # Setup wandb if enabled
    run = setup_wandb(cfg)
    if run is not None and cfg.wandb.watch_model:
        run.watch(model, log="all", log_freq=1)

    # Print model summary
    if 'rng' in state:
        # Summarizing consumes a training batch. Continuation skips that
        # extra forward and restores the checkpoint's process RNG streams.
        restore_rng_state(state['rng'])
    else:
        logging.info(get_model_summary(model, loaders))

    # # Training setup
    # num_splits = len(loggers)
    # split_names = ['val', 'test']
    # full_epoch_times = []
    # perf = [[] for _ in range(num_splits)]

    # Main training loop
    if cfg.train.auto_resume and not resumable:
        end_epoch = start_epoch + cfg.optim.max_epoch
    else:
        end_epoch = cfg.optim.max_epoch

    epochs_done = start_epoch
    stopped_reason = 'max_epoch'
    eval_start = 0 if resumable and perf[1] else start_epoch
    for cur_epoch in range(start_epoch, end_epoch):
        start_time = time.perf_counter()
        
        # Training phase
        train_epoch(loggers[0], loaders[0], model, optimizer, scheduler,
                   cfg.optim.batch_accumulation)
        perf[0].append(loggers[0].write_epoch(cur_epoch))

        # Evaluation phase
        evaluate = is_eval_epoch(cur_epoch, eval_start)
        if evaluate:
            collectors = {split: ScoreCollector() for split in SPLITS}
            for i in range(1, num_splits):
                eval_epoch(loggers[i], loaders[i], model, split=split_names[i-1],
                           collector=collectors[split_names[i-1]] if export else None)
                perf[i].append(loggers[i].write_epoch(cur_epoch))
            if export is not None:
                export.update(cur_epoch, perf[1][-1], perf[2][-1], collectors,
                              cur_epoch + 1,
                              prior_seconds + sum(full_epoch_times) + time.perf_counter() - start_time)
        else:
            for i in range(1, num_splits):
                perf[i].append(perf[i][-1])

        val_perf = perf[1]
        full_epoch_times.append(time.perf_counter() - start_time)

        # Log to wandb if enabled
        if cfg.wandb.use:
            run.log(flatten_dict(perf), step=cur_epoch)

        # Log current best stats on eval epoch.
        if evaluate:
            best_epoch = np.array([vp['loss'] for vp in val_perf]).argmin()
            best_train = best_val = best_test = ""
            if cfg.metric_best != 'auto':
                # Select again based on val perf of `cfg.metric_best`.
                m = cfg.metric_best
                best_epoch = getattr(np.array([vp[m] for vp in val_perf]),
                                     cfg.metric_agg)()
                if m in perf[0][best_epoch]:
                    best_train = f"train_{m}: {perf[0][best_epoch][m]:.4f}"
                else:
                    # Note: For some datasets it is too expensive to compute the main metric on the training set.
                    best_train = f"train_{m}: {0:.4f}"
                best_val = f"val_{m}: {perf[1][best_epoch][m]:.4f}"
                best_test = f"test_{m}: {perf[2][best_epoch][m]:.4f}"

                if cfg.wandb.use:
                    bstats = {"best/epoch": best_epoch}
                    for i, s in enumerate(['train', 'val', 'test']):
                        bstats[f"best/{s}_loss"] = perf[i][best_epoch]['loss']
                        if m in perf[i][best_epoch]:
                            bstats[f"best/{s}_{m}"] = perf[i][best_epoch][m]
                            run.summary[f"best_{s}_perf"] = \
                                perf[i][best_epoch][m]
                        for x in ['hits@1', 'hits@3', 'hits@10', 'mrr']:
                            if x in perf[i][best_epoch]:
                                bstats[f"best/{s}_{x}"] = perf[i][best_epoch][x]

                    # Log best R2 independently (argmax), even when primary
                    # model selection metric is different (e.g., MAE/F1/loss).
                    if all('r2' in vp for vp in val_perf):
                        best_r2_epoch = np.array([vp['r2'] for vp in val_perf]).argmax()
                        bstats["best/r2"] = perf[2][best_r2_epoch]['r2']

                    run.log(bstats, step=cur_epoch)
                    run.summary["full_epoch_time_avg"] = np.mean(full_epoch_times)
                    run.summary["full_epoch_time_sum"] = np.sum(full_epoch_times)

            best_epoch_number = cur_epoch - len(val_perf) + 1 + best_epoch
            # Log epoch stats
            logging.info(
                    f"> Epoch {cur_epoch}: took {full_epoch_times[-1]:.1f}s "
                    f"(avg {np.mean(full_epoch_times):.1f}s) | "
                    f"Best so far: epoch {best_epoch_number}\t"
                    f"train_loss: {perf[0][best_epoch]['loss']:.4f} {best_train}\t"
                    f"val_loss: {perf[1][best_epoch]['loss']:.4f} {best_val}\t"
                    f"test_loss: {perf[2][best_epoch]['loss']:.4f} {best_test}"
                )

        epochs_done = cur_epoch + 1
        wall_stop = epochs_done < end_epoch and should_stop(
            time.perf_counter() - wall_start, full_epoch_times, cfg.train.max_wall_hours)
        save_best = (evaluate and cfg.train.ckpt_best and best_epoch_number == cur_epoch
                     and (export is None or export.best['epoch'] == cur_epoch))
        periodic = (resumable or not cfg.train.ckpt_best) and is_ckpt_epoch(cur_epoch)
        if wall_stop or (cfg.train.enable_ckpt and (periodic or save_best)):
            extra = None
            if resumable:
                extra = {'rng': rng_state(), 'best': export.best if export else None,
                         'train_seconds': prior_seconds + sum(full_epoch_times), 'perf': perf}
            save_ckpt(model, optimizer, scheduler, cur_epoch, extra=extra)
            if cfg.train.ckpt_clean and cfg.train.ckpt_best:
                clean_ckpt(export.best['epoch'] if export else None)
        if wall_stop:
            stopped_reason = 'wall_clock'
            logging.info('Wall-clock limit: stopping after epoch %s', cur_epoch)
            break

    if export is not None and export.best is not None:
        export.write_metrics(epochs_done, prior_seconds + sum(full_epoch_times), stopped_reason)

    if full_epoch_times:
        logging.info(f"Avg time per epoch: {np.mean(full_epoch_times):.2f}s")
    logging.info(f"Total train loop time: {np.sum(full_epoch_times) / 3600:.2f}h")
    
    # Cleanup
    for logger in loggers:
        logger.close()
    if cfg.train.ckpt_clean:
        clean_ckpt(export.best['epoch'] if export and export.best else None)
    if cfg.wandb.use:
        run.finish()
        run = None

    logging.info('Task done, results saved in %s', cfg.run_dir)

def get_model_summary(model, loaders):
    """Generate a summary of the model architecture and parameters.
    
    Args:
        model: The neural network model to summarize
        loaders: List of data loaders, where the first loader is used for getting a sample batch
        
    Returns:
        str: A string containing the model summary
    """
    batch = next(iter(loaders[0]))
    batch.split = 'train'
    if cfg.gnn.head == 'hetero_edge_missing_rev':
        batch = add_missing_rev_edges(batch, loaders[0].loader.data)
    
    batch.to(torch.device(cfg.device))
    return summary(model, batch)
    # return None
