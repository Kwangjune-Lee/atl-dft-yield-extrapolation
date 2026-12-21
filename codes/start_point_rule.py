"""Start-point rule shared by the training wrappers (train_public.py, train_mono_lolo.py, train_cn_coupling.py).

For every split a concerted model is trained on, lambda_qm* is set before training from that split alone:

    lambda_qm* = largest power of ten with lambda_qm * L_qm <= L_yield

L_yield (yield/100 scale) and L_qm (sum over the descriptor corpora, the quantity lambda_qm multiplies) are the mean
training losses of the first epoch of a one-epoch pilot run on the training set of that split: the concerted model
with matched targets and the paper descriptor sets, seed 40, lambda_qm = 1e-6 so that the descriptor term does not move
the yield loss. Every concerted model on that split (matched, shuffled, one corpus only, other Mono-LOLO descriptor
sets) is trained with this lambda_qm*; an explicit --lambda-qm override (e.g. fixed-weight sensitivity controls) uses the given value instead.

The pilot runs as a separate process and writes nothing (--save 0), so the run that follows starts from exactly the
state it would have without the pilot. Each split prints one line

    start-point rule | <split> | L_yield <..> | L_qm <..> | L_yield/L_qm <..> | lambda_qm* <..>
"""
from __future__ import annotations

import math
import os
import subprocess

PILOT_SEED = 40
PILOT_LAMBDA = 1e-6
PILOT_EPOCHS = 1


def lambda_star(l_yield: float, l_qm: float) -> float:
    """Largest power of ten whose weighted descriptor loss does not exceed the yield loss (lambda_qm <= L_yield / L_qm)."""
    bound = l_yield / l_qm
    if not (bound > 0 and math.isfinite(bound)):
        raise SystemExit(f"start-point rule: L_yield/L_qm = {bound!r} is not a positive number")
    k = math.floor(math.log10(bound))
    if float(f"1e{k + 1}") <= bound: k += 1      # guard against rounding in log10 at exact powers of ten
    if float(f"1e{k}") > bound: k -= 1
    return float(f"1e{k}")                      # parsed from its decimal form, so 1e-2 is the same float as 0.01


def run_pilot(cmd: list[str], env_update: dict[str, str] | None = None) -> str:
    """Run one pilot process and return its stdout + stderr; stop on failure."""
    env = dict(os.environ)
    env.update(env_update or {})
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    text = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise SystemExit(f"start-point pilot failed (exit {proc.returncode}): {' '.join(cmd)}\n{text[-3000:]}")
    return text


def report(split: str, l_yield: float, l_qm: float) -> float:
    """Print the rule line of one split and return its lambda_qm*."""
    lam = lambda_star(l_yield, l_qm)
    print(f"start-point rule | {split} | L_yield {l_yield:.6g} | L_qm {l_qm:.6g} | L_yield/L_qm {l_yield / l_qm:.6g} "
          f"| lambda_qm* {lam:g}", flush=True)
    return lam


def header(splits: list[str]) -> None:
    print(f"start-point rule: one-epoch pilot (concerted matched, seed {PILOT_SEED}, lambda_qm {PILOT_LAMBDA:g}) on "
          f"{', '.join(splits)}; lambda_qm* = largest power of ten with lambda_qm * L_qm <= L_yield, set per split",
          flush=True)
