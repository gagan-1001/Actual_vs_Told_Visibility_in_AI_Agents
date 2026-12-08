"""Prospective toy network-level sensitivity; no graph topology or empirical data.

Run without --out to print the plan only. See docs/NETWORK_SENSITIVITY.md.
"""
import argparse
import csv
from dataclasses import asdict, dataclass, replace
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm, t

WEIGHTS = np.array([-.5, .5, -.5, .5])  # A0B0, A0B1, A1B0, A1B1
THRESHOLDS = np.array([-1., -.25, .25, 1.])


@dataclass(frozen=True)
class Scenario:
    networks: int = 16
    per_cell: int = 12
    beta: float = .2
    actual_effect: float = .1
    interaction: float = 0.
    icc: float = .2
    cell_sd: float = .2
    spillover: float = 0.
    commonworld_sd: float = 0.
    ordinal: bool = False
    scorer_sd: float = 0.
    scorer_error: float = 0.

    def validate(self):
        for value in asdict(self).values():
            if not np.isfinite(value):
                raise ValueError('All parameters must be finite')
        if (not isinstance(self.networks, int) or self.networks < 4 or
                not isinstance(self.per_cell, int) or self.per_cell < 1):
            raise ValueError('Need >=4 networks and a positive integer per_cell')
        if not 0 <= self.icc <= 1 or not 0 <= self.scorer_error <= 1:
            raise ValueError('ICC and scorer_error must be in [0,1]')
        if min(self.cell_sd, self.commonworld_sd, self.scorer_sd) < 0:
            raise ValueError('Standard deviations must be nonnegative')
        if not self.ordinal and self.scorer_error:
            raise ValueError('Category replacement requires ordinal=True')


def cell_means(s):
    # Center interaction so beta is the marginal B contrast on the latent scale.
    return np.array([0., s.beta+s.spillover-s.interaction/2,
                     s.actual_effect,
                     s.actual_effect+s.beta+s.spillover+s.interaction/2])


def target(s):
    """Population marginal observed B contrast, integrating all zero-mean shocks."""
    s.validate()
    means = cell_means(s)
    if s.ordinal:
        sd = np.sqrt(1 + s.cell_sd**2 + s.commonworld_sd**2 + s.scorer_sd**2)
        means = norm.cdf((means[:, None]-THRESHOLDS)/sd).sum(axis=1)
        means = (1-s.scorer_error)*means + 2*s.scorer_error
    return float(means @ WEIGHTS)


def draw_contrasts(s, repetitions, seed):
    """One row per experiment, one column per network realization."""
    s.validate()
    if not isinstance(repetitions, int) or repetitions < 2:
        raise ValueError('repetitions must be an integer >=2')
    rng = np.random.default_rng(seed)
    shape = (repetitions, s.networks, 4, s.per_cell)
    network = rng.normal(size=(repetitions, s.networks, 1, 1))*np.sqrt(s.icc)
    cell = rng.normal(size=(repetitions, s.networks, 4, 1))*s.cell_sd
    world = rng.normal(size=(repetitions, 1, 4, 1))*s.commonworld_sd
    latent = (cell_means(s)[None, None, :, None] + network + cell + world +
              rng.normal(size=shape)*np.sqrt(1-s.icc) +
              rng.normal(size=shape)*s.scorer_sd)
    if s.ordinal:
        latent = np.searchsorted(THRESHOLDS, latent).astype(float)
        if s.scorer_error:
            mask = rng.random(shape) < s.scorer_error
            latent = np.where(mask, rng.integers(0, 5, size=shape), latent)
    return latent.mean(axis=-1) @ WEIGHTS


def simulate(s=Scenario(), repetitions=200, seed=20261025):
    contrasts = draw_contrasts(s, repetitions, seed)
    estimates = contrasts.mean(axis=1)
    se = contrasts.std(axis=1, ddof=1)/np.sqrt(s.networks)
    halfwidth = t.ppf(.975, s.networks-1)*se
    dgp_target = target(s)
    direct_target = target(replace(s, spillover=0.))
    result = dict(asdict(s), repetitions=repetitions, seed=seed,
                  data_kind='SYNTHETIC_PROSPECTIVE_PLANNING_NO_GRAPH',
                  dgp_target=dgp_target, direct_target=direct_target,
                  mean_beta_hat=float(estimates.mean()),
                  beta_bias=float(estimates.mean()-direct_target),
                  dgp_bias=float(estimates.mean()-dgp_target),
                  bias_mcse=float(estimates.std(ddof=1)/np.sqrt(repetitions)),
                  empirical_sd=float(estimates.std(ddof=1)),
                  mean_naive_se=float(se.mean()),
                  mean_ci_width=float(2*halfwidth.mean()),
                  independent_networks_assumed=s.commonworld_sd == 0.)
    for name, events in (
        ('coverage', np.abs(estimates-direct_target) <= halfwidth),
        ('dgp_coverage', np.abs(estimates-dgp_target) <= halfwidth),
        ('rejection', np.abs(estimates) > halfwidth),
    ):
        probability = float(events.mean())
        result[name] = probability
        result[name+'_mcse'] = float(np.sqrt(probability*(1-probability)/repetitions))
    return result


def planning_grid():
    return [Scenario(networks=n, beta=b, icc=i, spillover=p,
                     commonworld_sd=w, ordinal=o,
                     scorer_sd=.25 if o else 0., scorer_error=.1 if o else 0.)
            for n, b, i, p, w, o in itertools.product(
                (8, 16, 32), (0., .2), (0., .4), (0., .15), (0., .2), (False, True))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='New output directory; omission prints plan only')
    parser.add_argument('--repetitions', type=int, default=200)
    parser.add_argument('--seed', type=int, default=20261025)
    args = parser.parse_args(argv)
    if args.repetitions < 2:
        parser.error('--repetitions must be >=2')
    grid = planning_grid()
    plan = dict(data_kind='SYNTHETIC_PROSPECTIVE_PLANNING_NO_GRAPH',
                empirical_data_used=False, scenarios=len(grid),
                repetitions=args.repetitions, seed=args.seed,
                assignment='Fictional uniform balanced 2x2 within each network; not current greedy assignment',
                inference='Network t intervals assume independent realizations; commonworld violates this',
                limitation='No graph topology, actual experiment, empirical effect, or sufficient-power claim',
                grid=[asdict(s) for s in grid])
    if args.out is None:
        print(json.dumps(plan, indent=2))
        return
    args.out.mkdir(parents=True, exist_ok=False)
    rows = [simulate(s, args.repetitions, args.seed) for s in grid]
    with (args.out/'sensitivity.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out/'assumptions.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    print(args.out)


if __name__ == '__main__':
    main()
