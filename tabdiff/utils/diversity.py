"""
tabdiff/utils/diversity.py

===============================================================================
Phase 4 - Diversity-aware sampling helpers
===============================================================================

Two inference-only modifications to TabDiff's reverse process:

  1. sigma-annealed stochastic churn
     The original sampler uses constant S_churn = 1 at every reverse
     step. The "churn" controls how much extra noise is injected into
     the numerical state before each denoising step (a small forward
     perturbation that lets the model self-correct). Constant churn
     means the sampler has the same exploration/exploitation balance
     throughout reverse, which is sub-optimal: we want MORE exploration
     at high sigma (early reverse, when the state is far from data) and
     LESS at low sigma (late reverse, when we want to lock in the answer).

  2. temperature annealing on the categorical MDLM unmask step
     The MDLM update samples categorical values via Gumbel-max over the
     predicted distribution q_xs. With temperature 1 this is roughly
     argmax (deterministic mode-seeking). Raising temperature > 1 early
     in the reverse chain flattens the distribution so rare class
     predictions get a fair chance; lowering toward 1 by the final step
     commits to the model's best guess.

Both helpers return scalars (or per-step tensors) that the caller in
unified_ctime_diffusion multiplies into the existing churn / Gumbel
logic. Nothing here imports torch directly other than for type hints,
so the module is cheap to import.

Defaults
--------
churn_min, churn_max:   0.0, 2.0  -> at high sigma, S_churn = 2.0 (more
                                     exploration); at low sigma, S_churn
                                     = 0.0 (deterministic).
temperature_min, max:   1.0, 2.0  -> early reverse temperature 2.0 (flat),
                                     final step 1.0 (sharp).

These are linear in the normalised step index. We picked simple linear
schedules over more elaborate options because:
  * Linear is the cheapest to reason about.
  * On Default's 50 reverse steps, exponential / cosine schedules
    introduce extra hyperparameters without a clear empirical reason.
  * If linear works, we can revisit; if it doesn't, fancier schedules
    are unlikely to help.
"""


def sigma_annealed_churn(step_idx, total_steps, churn_min=0.0, churn_max=2.0):
    """
    Returns a scalar S_churn for the given reverse step.

    step_idx     : int in [0, total_steps - 1].  Larger means later in
                   the reverse process (closer to clean data, lower sigma).
    total_steps  : the number of reverse steps (TabDiff default = 50).

    We use a LINEAR schedule between churn_max (at step 0, the noisiest
    step) and churn_min (at step total_steps - 1, the cleanest step).

    Why linear by default:
      * Simplest to reason about.
      * Aligns with EDM literature's "stochasticity should decrease as
        we approach the data" intuition.
      * If linear isn't enough, we can revisit with exponential /
        cosine. Premature optimisation is not the right move here.

    Returns
    -------
    float
    """
    if total_steps <= 1:
        return churn_max
    # progress goes 0 -> 1 as step_idx goes 0 -> total_steps - 1.
    # We want churn_max at progress 0 and churn_min at progress 1.
    progress = float(step_idx) / float(total_steps - 1)
    return churn_max + (churn_min - churn_max) * progress


def annealed_temperature(step_idx, total_steps, temp_min=1.0, temp_max=2.0):
    """
    Returns a scalar temperature for the categorical sampling at this
    reverse step. Same schedule shape as churn but for the MDLM update.

    step_idx = 0           -> temp_max (flat distribution, rare classes
                              get a fair chance early)
    step_idx = total_steps-1 -> temp_min (argmax-like, commit to answer)
    """
    if total_steps <= 1:
        return temp_max
    progress = float(step_idx) / float(total_steps - 1)
    return temp_max + (temp_min - temp_max) * progress


class DiversitySamplerConfig:
    """
    Convenience holder for diversity-sampling config, populated from the
    [diversity_sampling] section of the TOML. Lets the caller in
    unified_ctime_diffusion query a single object instead of dragging
    six kwargs around.
    """
    def __init__(self, cfg):
        cfg = cfg or {}
        self.enabled = bool(cfg.get('enabled', False))
        self.use_sigma_churn = bool(cfg.get('sigma_annealed_churn', False))
        self.churn_min = float(cfg.get('churn_min', 0.0))
        self.churn_max = float(cfg.get('churn_max', 2.0))
        self.use_temperature = bool(cfg.get('categorical_temperature_enabled', False))
        self.temperature_min = float(cfg.get('temperature_min', 1.0))
        self.temperature_max = float(cfg.get('temperature_max', 2.0))

    def churn_for_step(self, step_idx, total_steps):
        """Returns a scalar S_churn for this step. If sigma-annealed
        churn is disabled, returns 1.0 (the original constant)."""
        if not self.enabled or not self.use_sigma_churn:
            return 1.0
        return sigma_annealed_churn(step_idx, total_steps,
                                    churn_min=self.churn_min,
                                    churn_max=self.churn_max)

    def temperature_for_step(self, step_idx, total_steps):
        """Returns a scalar temperature for this step. If temperature
        annealing is disabled, returns 1.0 (no change)."""
        if not self.enabled or not self.use_temperature:
            return 1.0
        return annealed_temperature(step_idx, total_steps,
                                    temp_min=self.temperature_min,
                                    temp_max=self.temperature_max)
