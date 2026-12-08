import glob
import os
import os.path as osp
import random
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch

from MegaGNN.graphgym.config import cfg

MODEL_STATE = 'model_state'
OPTIMIZER_STATE = 'optimizer_state'
SCHEDULER_STATE = 'scheduler_state'
EXTRA_STATE = 'extra_state'


def load_ckpt(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: int = -1,
    extra: Optional[Dict[str, Any]] = None,
) -> int:
    r"""Loads the model checkpoint at a given epoch.

    The extra state saved with the checkpoint, if any, is added to `extra`.
    """
    epoch = get_ckpt_epoch(epoch)
    path = get_ckpt_path(epoch)

    if not osp.exists(path):
        return 0

    # Load on CPU so RNG byte tensors stay on CPU. load_state_dict moves
    # weights and optimizer tensors to their corresponding parameters.
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt[MODEL_STATE])
    if optimizer is not None and OPTIMIZER_STATE in ckpt:
        optimizer.load_state_dict(ckpt[OPTIMIZER_STATE])
    if scheduler is not None and SCHEDULER_STATE in ckpt:
        scheduler.load_state_dict(ckpt[SCHEDULER_STATE])
    if extra is not None and EXTRA_STATE in ckpt:
        extra.update(ckpt[EXTRA_STATE])

    return epoch + 1


def save_ckpt(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: int = 0,
    extra: Optional[Dict[str, Any]] = None,
):
    r"""Saves the model checkpoint at a given epoch."""
    ckpt: Dict[str, Any] = {}
    ckpt[MODEL_STATE] = model.state_dict()
    if optimizer is not None:
        ckpt[OPTIMIZER_STATE] = optimizer.state_dict()
    if scheduler is not None:
        ckpt[SCHEDULER_STATE] = scheduler.state_dict()
    if extra is not None:
        ckpt[EXTRA_STATE] = extra

    os.makedirs(get_ckpt_dir(), exist_ok=True)
    path = get_ckpt_path(get_ckpt_epoch(epoch))
    # Write aside and rename, so a session killed mid-write cannot leave a
    # truncated checkpoint as the latest one.
    torch.save(ckpt, path + '.tmp')
    os.replace(path + '.tmp', path)


def rng_state():
    state = {'python': random.getstate(), 'numpy': np.random.get_state(),
             'torch': torch.get_rng_state()}
    if torch.device(cfg.device).type == 'cuda':
        state['cuda'] = torch.cuda.get_rng_state(cfg.device)
    return state


def restore_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if 'cuda' in state and torch.device(cfg.device).type == 'cuda':
        torch.cuda.set_rng_state(state['cuda'], cfg.device)


def remove_ckpt(epoch: int = -1):
    r"""Removes the model checkpoint at a given epoch."""
    os.remove(get_ckpt_path(get_ckpt_epoch(epoch)))


def clean_ckpt(keep_epoch: Optional[int] = None):
    r"""Keep the last model checkpoint and optionally one more epoch."""
    for epoch in get_ckpt_epochs()[:-1]:
        if epoch != keep_epoch:
            os.remove(get_ckpt_path(epoch))


###############################################################################


def get_ckpt_dir() -> str:
    return osp.join(cfg.run_dir, 'ckpt')


def get_ckpt_path(epoch: Union[int, str]) -> str:
    return osp.join(get_ckpt_dir(), f'{epoch}.ckpt')


def get_ckpt_epochs() -> List[int]:
    paths = glob.glob(get_ckpt_path('*'))
    return sorted([int(osp.basename(path).split('.')[0]) for path in paths])


def get_ckpt_epoch(epoch: int) -> int:
    if epoch < 0:
        epochs = get_ckpt_epochs()
        epoch = epochs[epoch] if len(epochs) > 0 else 0
    return epoch
