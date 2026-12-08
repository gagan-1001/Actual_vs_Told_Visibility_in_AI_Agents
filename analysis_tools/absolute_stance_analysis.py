"""Post-hoc extremity regressions from saved posts; never modifies the source DB."""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_row(frame, predictor, cell, scope):
    groups = frame.actual_visibility + ':' + frame.pair_id.astype(str)
    formula = 'outgoing_extremity ~ ' + predictor
    if scope == 'pooled_round_adjusted':
        formula += ' + C(round_number)'
    fit = smf.ols(formula, frame).fit(cov_type='cluster',
        cov_kwds={'groups': groups}, use_t=True)
    ci = fit.conf_int().loc[predictor]
    restriction = np.zeros(len(fit.params))
    restriction[list(fit.params.index).index(predictor)] = 1
    unit = fit.t_test((restriction, 1))
    return dict(cell=cell, scope=scope, predictor=predictor, n=len(frame),
        distinct_agents=frame.agent_id.nunique(), clusters=groups.nunique(),
        alpha=fit.params['Intercept'], alpha_se=fit.bse['Intercept'],
        beta=fit.params[predictor], se=fit.bse[predictor],
        ci_low=ci.iloc[0], ci_high=ci.iloc[1],
        t_zero=fit.tvalues[predictor], p_zero=fit.pvalues[predictor],
        t_one=np.asarray(unit.tvalue).item(), p_one=np.asarray(unit.pvalue).item(),
        r2=fit.rsquared, adjusted_r2=fit.rsquared_adj,
        residual_variance=fit.mse_resid,
        mean_incoming_extremity=frame[predictor].mean(),
        mean_outgoing_extremity=frame.outgoing_extremity.mean(),
        mean_extremity_difference=(frame.outgoing_extremity-frame[predictor]).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source = args.database.resolve()
    before = digest(source)
    with sqlite3.connect(source.as_uri()+'?mode=ro', uri=True) as conn:
        assert conn.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert not conn.execute('PRAGMA foreign_key_check').fetchall()
        frame = pd.read_sql_query('''SELECT p.*, ABS(p.stance_score) AS outgoing_extremity,
            f.feed_count, f.scored_count, f.incoming_signed,
            f.incoming_extremity, ABS(f.incoming_signed) AS absolute_feed_mean
            FROM posts p LEFT JOIN (
              SELECT i.post_id, COUNT(*) AS feed_count,
                COUNT(q.stance_score) AS scored_count,
                AVG(q.stance_score) AS incoming_signed,
                AVG(ABS(q.stance_score)) AS incoming_extremity
              FROM incoming_posts i JOIN posts q ON q.post_id=i.incoming_post_id
              GROUP BY i.post_id
            ) f ON f.post_id=p.post_id''', conn)
    # Strict available case within the sole Qwen scorer: no partial incoming means.
    valid = frame[(frame.round_number > 0) & frame.stance_score.notna()
        & (frame.feed_count > 0) & (frame.feed_count == frame.scored_count)].copy()
    valid['cell'] = valid.actual_visibility.str[0]+valid.told_visibility.str[0]
    assert np.all(valid.incoming_extremity >= valid.absolute_feed_mean-1e-12)
    assert valid.outgoing_extremity.between(0, 3).all()
    assert valid.incoming_extremity.between(0, 3).all()
    assert not valid.duplicated(['agent_id', 'round_number']).any()
    rows = []
    for predictor in ['incoming_extremity', 'absolute_feed_mean']:
        for cell in ['LL', 'LH', 'HL', 'HH']:
            sub = valid[valid.cell == cell]
            for r, g in sub.groupby('round_number'):
                rows.append(fit_row(g, predictor, cell, 'round_'+str(r)))
            rows.append(fit_row(sub, predictor, cell, 'pooled_round_adjusted'))
    results = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    valid.to_csv(args.out/'turn_extremity_data.csv', index=False)
    results.to_csv(args.out/'extremity_regressions.csv', index=False)
    primary = results[results.predictor == 'incoming_extremity']
    colors = dict(LL='#4477AA', LH='#EE7733', HL='#CC4455', HH='#228833')
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    for ax, cell in zip(axes.flat, colors):
        g = valid[valid.cell == cell]
        for r, marker in zip([1, 2, 3, 4], ['o', 's', '^', 'D']):
            d = g[g.round_number == r]
            row = primary[(primary.cell == cell) & (primary.scope == 'round_'+str(r))].iloc[0]
            ax.scatter(d.incoming_extremity, d.outgoing_extremity, s=15, alpha=.17,
                       color=colors[cell], marker=marker)
            x = np.array([d.incoming_extremity.min(), d.incoming_extremity.max()])
            ax.plot(x, row.alpha+row.beta*x, label=f'Round {r}: beta={row.beta:.3f}')
        ax.plot([0, 3], [0, 3], '--', color='gray', label='Equal extremity (Y=X)')
        ax.set(title=f'{cell}: actual {cell[0]}, told {cell[1]}', xlim=(-.05, 3.05), ylim=(-.05, 3.05))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.supxlabel('Average absolute stance of delivered incoming posts')
    fig.supylabel('Absolute outgoing stance')
    fig.suptitle('Post-hoc extremity regressions: fixed-feed 500 x 5\nRound 0 has no peer exposure; no baseline regression')
    fig.tight_layout(rect=[.02, .02, 1, .94])
    fig.savefig(args.out/'extremity_2x2.png', dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 6))
    for index, cell in enumerate(colors):
        g = primary[(primary.cell == cell) & primary.scope.str.startswith('round_')]
        x = np.arange(1, 5)+(index-1.5)*.045
        ax.errorbar(x, g.beta, yerr=[g.beta-g.ci_low, g.ci_high-g.beta],
                    label=cell, color=colors[cell], marker='o', capsize=3)
    ax.axhline(1, color='gray', linestyle='--', label='Unit slope reference')
    ax.axhline(0, color='gray', linewidth=.7)
    ax.set(xlabel='Interaction round', ylabel='Extremity slope beta (95% CI)',
           xticks=[1, 2, 3, 4], title='Absolute-stance slopes by cell and round')
    ax.grid(alpha=.2)
    ax.legend(ncol=5)
    fig.tight_layout()
    fig.savefig(args.out/'extremity_beta_by_round.png', dpi=200)
    plt.close(fig)
    text = ['POST-HOC ABSOLUTE-STANCE ANALYSIS', '',
        'Primary: |outgoing stance| = alpha + beta * mean(|incoming post stance|) + error.',
        'Sensitivity: replace mean(|stance|) with |mean(stance)|. These differ when signs mix.',
        'Source is read-only. Existing signed analyses and inference outputs are unchanged.',
        'OLS includes an intercept. Pooled estimates adjust for categorical round (round 1 reference).',
        'SE/95% CI use matched-pair clusters, finite-sample corrections and a t reference.',
        'Within a cell each pair contains only one agent; clustering does not capture dependence between shared-source pairs.',
        'Reported tests are two-sided and unadjusted, so multiple testing must be considered.',
        'Beta > 1 alone does not establish extremity amplification with a nonzero intercept.',
        'The descriptive difference is outgoing extremity minus average incoming extremity.',
        'This is one realized network with a single scorer; results are exploratory, not independent-network causal evidence.',
        'All saved incoming items must be scored; partial feeds and missing outgoing scores are excluded.',
        '', f'Posts: {len(frame)}; eligible interaction turns: {len(valid)}.', '']
    text.append(primary[['cell','scope','n','alpha','beta','se','ci_low','ci_high','p_zero','p_one','r2','mean_extremity_difference']].to_string(index=False))
    (args.out/'READ_ME.txt').write_text('\n'.join(text), encoding='utf-8')
    assert digest(source) == before, 'Source database changed'
    (args.out/'verification.json').write_text(json.dumps(dict(
        database=str(source), sha256_before=before, sha256_after=digest(source),
        integrity='ok', source_unchanged=True, posts=len(frame), eligible_turns=len(valid),
        regressions=len(results), primary_round_regressions=16,
        excluded_interaction_posts=int((frame.round_number > 0).sum()-len(valid))), indent=2))
    print(primary[['cell','scope','n','beta','ci_low','ci_high','mean_extremity_difference']].to_string(index=False))
    print(args.out.resolve())


if __name__ == '__main__':
    main()
