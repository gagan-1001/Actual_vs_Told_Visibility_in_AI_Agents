"""Compute per-round contrasts and matched outcome comparisons from responses.sqlite."""
import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests


def analyze(database):
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True) as connection:
        frame = pd.read_sql_query('SELECT * FROM responses', connection)
    paired, contrasts = [], []
    rng = np.random.default_rng(151106)
    for round_num, group in frame.groupby('round_number', sort=True):
        if round_num == 0:
            continue
        for actual, cell in group.groupby('actual_visibility'):
            for outcome in ('extremity', 'signed stance'):
                value = cell.outgoing_stance
                if outcome == 'extremity':
                    value = value.abs()
                wide = cell.assign(value=value).pivot(
                    index='pair_id', columns='told_visibility', values='value')
                if not {'HIGH', 'LOW'} <= set(wide.columns):
                    continue
                diff = (wide.HIGH - wide.LOW).dropna().to_numpy()
                if len(diff) < 2:
                    continue
                radius = stats.t.ppf(.975, len(diff)-1)*stats.sem(diff)
                draws = (rng.choice([-1,1], size=(9999,len(diff)))*diff).mean(axis=1)
                p = (1+np.count_nonzero(abs(draws) >= abs(diff.mean())-1e-12))/10000
                paired.append(dict(round_number=round_num, actual=actual, outcome=outcome,
                    pairs=len(diff), difference=diff.mean(), ci_low=diff.mean()-radius,
                    ci_high=diff.mean()+radius, p_signflip=p))
        valid = group.dropna(subset=['previous_incoming_stance', 'outgoing_stance']).copy()
        valid['A'] = (valid.actual_visibility == 'HIGH').astype(int)
        valid['T'] = (valid.told_visibility == 'HIGH').astype(int)
        if len(valid) <= 8 or valid.pair_id.nunique() <= 8:
            continue
        model = smf.ols('outgoing_stance ~ previous_incoming_stance*A*T', valid)
        if np.linalg.matrix_rank(model.exog) != 8:
            continue
        fit = model.fit(cov_type='cluster', cov_kwds={'groups':valid.pair_id}, use_t=True)
        for label, terms in [('Told contrast at actual LOW',['T']),
                             ('Told contrast at actual HIGH',['T','A:T']),
                             ('Slope interaction',['A:T'])]:
            vector = [int(name in ['previous_incoming_stance:'+term for term in terms])
                      for name in fit.params.index]
            test = fit.t_test(vector)
            low, high = test.conf_int()[0]
            contrasts.append(dict(round_number=round_num, contrast=label, n=len(valid),
                pairs=valid.pair_id.nunique(), estimate=test.effect.item(), se=test.sd.item(),
                ci_low=low, ci_high=high, t=np.asarray(test.tvalue).item(),
                p=np.asarray(test.pvalue).item(), r2=fit.rsquared, adjusted_r2=fit.rsquared_adj))
    pairs = pd.DataFrame(paired)
    if not pairs.empty:
        pairs['p_holm_within_round'] = pairs.groupby('round_number').p_signflip.transform(
            lambda values: multipletests(values,method='holm')[1])
    return pairs, pd.DataFrame(contrasts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database',type=Path,required=True)
    args = parser.parse_args()
    paired, contrasts = analyze(args.database)
    for name, table in [('paired_by_round.csv',paired),('slope_contrasts_by_round.csv',contrasts)]:
        with (args.database.parent/name).open('x',encoding='utf-8',newline='') as stream:
            table.to_csv(stream,index=False)
