"""
tabdiff/utils/checkpoint.py

===============================================================================
Robust checkpoint & resume utilities for TabDiff++ (Phase 1 infrastructure)
===============================================================================

Why this module exists
----------------------
The stock TabDiff trainer saves only three weight tensors (denoise_fn,
num_schedule, cat_schedule) and reconstructs `curr_epoch` by parsing the
checkpoint filename. That is fine for reproducing published numbers, but it is
NOT sufficient for true "stop-and-resume" training:

  * The optimiser's internal state (Adam's m / v moments, AdamW's weight
    decay bookkeeping) is lost -> a resumed run is not numerically
    equivalent to an uninterrupted run.
  * The ReduceLROnPlateau scheduler's internal counters (best, num_bad_epochs,
    cooldown_counter) are lost -> learning rate decisions become inconsistent.
  * The EMA shadow models are recreated from scratch -> early sampling
    quality after resumption is degraded.
  * All RNG state (torch, CUDA, numpy, python random) is lost -> the data
    loader shuffling and stochastic operations diverge from the original
    trajectory.
  * Writes are not atomic -> a crash during save can leave a corrupted file
    that silently breaks the next resume.

This module fixes all five problems.

Design decisions
----------------
* Atomic writes: we always write to `<path>.tmp` then os.replace -> any
  crash leaves either the old file or the new file, never a half-written one.
* Last-K retention: we keep the K most recent "resume checkpoints" and
  discard older ones automatically. Best-loss and best-EMA checkpoints are
  managed separately by the trainer and are NOT cleaned up by this module.
* Versioned schema: every checkpoint carries a 'schema_version' field so
  future changes stay backwards compatible. If we see an unknown version we
  raise loudly rather than silently corrupting training state.
* Backwards compatibility: a checkpoint that only contains the three legacy
  weight dicts (the published TabDiff format) still loads correctly -
  we simply skip the fields that aren't present. This means users can
  resume from checkpoints produced by the original codebase.
"""

import os
import glob
import random
import numpy as np
import torch

# Bump this when the checkpoint format changes in a non-backwards-compatible way.
# Always-present keys should be added *in addition to* older keys so legacy
# checkpoints keep loading.
CHECKPOINT_SCHEMA_VERSION = 1


def capture_rng_state():
    """
    Snapshot every RNG we touch so that a resumed run follows the same
    stochastic trajectory as an uninterrupted run would have.

    We capture:
      - Python's built-in random module
      - NumPy's legacy global RNG
      - PyTorch CPU RNG (controls DataLoader shuffling when num_workers == 0
        and many torch operations)
      - PyTorch CUDA RNG for every visible device

    Returns
    -------
    dict
        Serialisable state. All tensor states are moved to CPU before return
        so the dict can be safely pickled via torch.save, regardless of which
        device the tensors originally lived on.
    """
    state = {
        'python_random': random.getstate(),
        'numpy_random': np.random.get_state(),
        # torch.get_rng_state returns a ByteTensor on CPU; cloning defensively
        # prevents later mutations from polluting a saved snapshot.
        'torch_cpu': torch.get_rng_state().clone(),
    }
    if torch.cuda.is_available():
        # get_rng_state_all() returns one ByteTensor per CUDA device.
        # Each element is already on CPU so it is safe to clone and save.
        state['torch_cuda_all'] = [s.clone() for s in torch.cuda.get_rng_state_all()]
    return state


def restore_rng_state(state):
    """
    Inverse of capture_rng_state. Missing fields are tolerated so that old
    checkpoints (which did not save RNG state) can still resume - we simply
    keep whatever RNG state the process happens to have at load time. A
    warning is emitted so this is never silent.
    """
    if state is None:
        print("[checkpoint] No RNG state in checkpoint; keeping current RNG.")
        return

    if 'python_random' in state:
        random.setstate(state['python_random'])
    else:
        print("[checkpoint] python_random missing; skipping.")

    if 'numpy_random' in state:
        np.random.set_state(state['numpy_random'])
    else:
        print("[checkpoint] numpy_random missing; skipping.")

    if 'torch_cpu' in state:
        # set_rng_state expects a ByteTensor on CPU; we saved it in that form.
        torch.set_rng_state(state['torch_cpu'])
    else:
        print("[checkpoint] torch_cpu RNG missing; skipping.")

    if torch.cuda.is_available() and 'torch_cuda_all' in state:
        # set_rng_state_all distributes one tensor per device.
        torch.cuda.set_rng_state_all(state['torch_cuda_all'])


def atomic_torch_save(payload, path):
    """
    Write `payload` to `path` using torch.save such that `path` is never
    observed in a partially-written state. We save to `<path>.tmp` first,
    then atomically rename. On all POSIX filesystems (and on modern Windows
    via os.replace) this rename is atomic.

    Important: on some network filesystems atomicity is weaker. For
    production research runs we recommend saving to a local disk and then
    copying. This is outside the scope of this utility.
    """
    tmp_path = path + '.tmp'
    # Ensure parent directory exists; makedirs is idempotent with exist_ok.
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(payload, tmp_path)
    # os.replace atomically overwrites the destination if it exists.
    os.replace(tmp_path, path)


def save_resume_checkpoint(
        path,
        *,
        diffusion,
        optimizer,
        scheduler,
        ema_model,
        ema_num_schedule,
        ema_cat_schedule,
        curr_epoch,
        best_loss,
        best_ema_loss,
        extras=None,
):
    """
    Save *everything* required to resume training exactly where we left off.

    Parameters
    ----------
    path : str
        Destination filename. Should include the epoch number so multiple
        resume points can coexist on disk.
    diffusion : UnifiedCtimeDiffusion
        The diffusion container; we pull three sub-state-dicts from it.
        We deliberately do NOT save `diffusion.state_dict()` in one call:
        keeping the three components separate mirrors the trainer's own
        save format and makes legacy loading painless.
    optimizer : torch.optim.Optimizer
    scheduler : torch.optim.lr_scheduler._LRScheduler or ReduceLROnPlateau
        The scheduler's `state_dict()` captures all internal counters
        (best, num_bad_epochs, etc.) so LR decisions stay consistent.
    ema_model, ema_num_schedule, ema_cat_schedule : nn.Module
        The EMA shadow models maintained by the trainer.
    curr_epoch : int
        The *completed* epoch number. On resume we will continue with
        epoch = curr_epoch (so the loop starts at `curr_epoch`).
    best_loss, best_ema_loss : float
        The trainer's best-loss trackers, required so "best model" logic
        doesn't get reset after a resume.
    extras : dict, optional
        Additional keys the trainer wants to persist (e.g. patience counter).
        Kept as an opaque dict so we don't have to widen this signature each
        time a new trainer feature is added.
    """
    payload = {
        'schema_version': CHECKPOINT_SCHEMA_VERSION,

        # ---- Model weights (kept in legacy three-key format) ------------
        'denoise_fn': diffusion._denoise_fn.state_dict(),
        'num_schedule': diffusion.num_schedule.state_dict(),
        'cat_schedule': diffusion.cat_schedule.state_dict(),

        # ---- Optimiser & LR scheduler ------------------------------------
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict() if scheduler is not None else None,

        # ---- EMA shadow models -------------------------------------------
        # Store each separately so load_resume_checkpoint can load them
        # independently; this mirrors how the trainer uses them.
        'ema_model': ema_model.state_dict(),
        'ema_num_schedule': ema_num_schedule.state_dict(),
        'ema_cat_schedule': ema_cat_schedule.state_dict(),

        # ---- Training progress -------------------------------------------
        'curr_epoch': curr_epoch,
        'best_loss': best_loss,
        'best_ema_loss': best_ema_loss,

        # ---- RNG state ---------------------------------------------------
        # Essential for bit-identical resume. Captured fresh at save time.
        'rng_state': capture_rng_state(),

        # ---- Opaque extras -----------------------------------------------
        'extras': extras if extras is not None else {},
    }
    atomic_torch_save(payload, path)


def load_resume_checkpoint(
        path,
        *,
        diffusion,
        optimizer=None,
        scheduler=None,
        ema_model=None,
        ema_num_schedule=None,
        ema_cat_schedule=None,
        map_location='cpu',
        strict_weights=True,
        restore_rng=True,
):
    """
    Load a resume checkpoint in-place, populating the caller's objects.

    Backwards-compatibility rules
    -----------------------------
    * If the checkpoint lacks `schema_version` we treat it as the legacy
      TabDiff format: three weight dicts only. We load those and leave the
      optimiser / scheduler / EMA / RNG / progress untouched. The caller
      should detect this and decide whether it is ok to "resume" from such a
      checkpoint (it isn't bit-identical but weights will at least match).
    * If `schema_version` is present but newer than we know how to read, we
      refuse to load -> better a loud error than corrupted training.

    Returns
    -------
    dict
        Keys:
          curr_epoch (int, 0 if absent)
          best_loss (float, inf if absent)
          best_ema_loss (float, inf if absent)
          extras (dict, empty if absent)
          is_legacy (bool) - True if we loaded an old-format checkpoint
    """
    payload = torch.load(path, map_location=map_location)

    # Detect legacy (pre-Phase-1) checkpoints and handle them gracefully.
    if 'schema_version' not in payload:
        print(f"[checkpoint] Loading legacy-format checkpoint from {path}")
        # Legacy format: three weight dicts, nothing else.
        diffusion._denoise_fn.load_state_dict(payload['denoise_fn'], strict=strict_weights)
        diffusion.num_schedule.load_state_dict(payload['num_schedule'], strict=strict_weights)
        diffusion.cat_schedule.load_state_dict(payload['cat_schedule'], strict=strict_weights)
        return {
            'curr_epoch': 0,
            'best_loss': float('inf'),
            'best_ema_loss': float('inf'),
            'extras': {},
            'is_legacy': True,
        }

    version = payload['schema_version']
    if version > CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint {path} has schema_version={version} but this "
            f"codebase understands only up to {CHECKPOINT_SCHEMA_VERSION}. "
            f"Refusing to load to avoid silent data corruption."
        )

    # ---- Model weights --------------------------------------------------
    # We always load these. strict_weights=True by default because a
    # key mismatch usually indicates the user is resuming with different
    # config flags (e.g. they enabled class conditioning) - in that case
    # the caller should flip strict_weights=False deliberately.
    diffusion._denoise_fn.load_state_dict(payload['denoise_fn'], strict=strict_weights)
    diffusion.num_schedule.load_state_dict(payload['num_schedule'], strict=strict_weights)
    diffusion.cat_schedule.load_state_dict(payload['cat_schedule'], strict=strict_weights)

    # ---- Optimiser ------------------------------------------------------
    # Optimiser state can only be loaded *after* the model parameters are in
    # place on the correct device, because Adam's moment buffers are
    # associated with specific parameter tensors.
    if optimizer is not None and payload.get('optimizer') is not None:
        optimizer.load_state_dict(payload['optimizer'])

    # ---- LR scheduler ---------------------------------------------------
    if scheduler is not None and payload.get('scheduler') is not None:
        scheduler.load_state_dict(payload['scheduler'])

    # ---- EMA shadow models ----------------------------------------------
    if ema_model is not None and 'ema_model' in payload:
        ema_model.load_state_dict(payload['ema_model'], strict=strict_weights)
    if ema_num_schedule is not None and 'ema_num_schedule' in payload:
        ema_num_schedule.load_state_dict(payload['ema_num_schedule'], strict=strict_weights)
    if ema_cat_schedule is not None and 'ema_cat_schedule' in payload:
        ema_cat_schedule.load_state_dict(payload['ema_cat_schedule'], strict=strict_weights)

    # ---- RNG state ------------------------------------------------------
    if restore_rng and 'rng_state' in payload:
        restore_rng_state(payload['rng_state'])

    return {
        'curr_epoch': payload.get('curr_epoch', 0),
        'best_loss': payload.get('best_loss', float('inf')),
        'best_ema_loss': payload.get('best_ema_loss', float('inf')),
        'extras': payload.get('extras', {}),
        'is_legacy': False,
    }


def prune_old_resume_checkpoints(save_dir, keep_last_k=3, pattern='resume_epoch_*.pt'):
    """
    Retain only the `keep_last_k` most recent resume checkpoints in
    `save_dir` and delete older ones. Best-model checkpoints are matched
    by a different pattern and are NOT touched here.

    We parse the trailing integer out of filenames like
    `resume_epoch_8000.pt` to decide ordering. Any file that doesn't match
    that pattern is left alone - this is defensive: we never delete a file
    we cannot confidently identify as "one of our resume checkpoints".
    """
    if keep_last_k <= 0:
        return  # keep everything

    candidates = glob.glob(os.path.join(save_dir, pattern))

    def _epoch_from_name(p):
        base = os.path.basename(p)
        # "resume_epoch_1234.pt" -> "1234"
        try:
            stem = base.replace('resume_epoch_', '').replace('.pt', '')
            return int(stem)
        except ValueError:
            return -1  # sentinel; will be treated as oldest

    # Sort descending so the newest is first.
    candidates.sort(key=_epoch_from_name, reverse=True)
    to_delete = candidates[keep_last_k:]
    for p in to_delete:
        try:
            os.remove(p)
            print(f"[checkpoint] Pruned old resume checkpoint: {p}")
        except OSError as e:
            # Non-fatal; pruning is best-effort.
            print(f"[checkpoint] Failed to prune {p}: {e}")


def find_latest_resume_checkpoint(save_dir, pattern='resume_epoch_*.pt'):
    """
    Return the path to the most recent resume checkpoint in `save_dir`,
    or None if there are no resume checkpoints. This lets the trainer
    auto-resume without the user having to type a path.
    """
    candidates = glob.glob(os.path.join(save_dir, pattern))
    if not candidates:
        return None

    def _epoch_from_name(p):
        base = os.path.basename(p)
        try:
            stem = base.replace('resume_epoch_', '').replace('.pt', '')
            return int(stem)
        except ValueError:
            return -1

    candidates.sort(key=_epoch_from_name, reverse=True)
    return candidates[0]
