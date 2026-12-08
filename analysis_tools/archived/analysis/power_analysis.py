"""ASSUMPTION-BASED Gaussian planning simulation; no LLM or empirical results.

Each independent network contributes one balanced 2x2 contrast. A shared network
intercept cancels; network-by-cell shocks do not. Repeated observations retain
within-agent dependence. These planning scenarios do not model the real debate
mechanism and cannot establish a sufficient confirmatory sample size by themselves.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

def simulate(graphs=16, agents=96, rounds=3, effect=0.15, cell_sd=0.2, agent_sd=0.7, round_rho=0.7, repetitions=1000, seed=20261025):
    if graphs<4 or agents%4 or agents<16 or rounds<1 or repetitions<2 or not 0<=round_rho<=1 or min(cell_sd,agent_sd)<0:
        raise ValueError('Invalid independent-network planning scenario')
    rng=np.random.default_rng(seed)
    # Cell order LL,LH,HL,HH. Average told contrast weights sum to zero.
    weights=np.array([-0.5,0.5,-0.5,0.5])
    fixed=np.array([0,effect,0,effect])
    cell_error=rng.normal(0,cell_sd,(repetitions,graphs,4))
    averaged_agent_sd=agent_sd*np.sqrt((round_rho+(1-round_rho)/rounds)/(agents//4))
    sampling=rng.normal(0,averaged_agent_sd,(repetitions,graphs,4))
    contrasts=(fixed+cell_error+sampling)@weights
    estimates=contrasts.mean(axis=1)
    se=contrasts.std(axis=1,ddof=1)/np.sqrt(graphs)
    critical=t.ppf(.975,graphs-1)
    lower=estimates-critical*se;upper=estimates+critical*se
    rejection=((lower>0)|(upper<0)).mean()
    return {'data_kind':'SYNTHETIC_PLANNING_ASSUMPTIONS','graphs':graphs,'agents_per_graph':agents,'rounds':rounds,'assumed_effect':effect,
            'assumed_network_cell_sd':cell_sd,'assumed_agent_sd':agent_sd,'assumed_within_agent_round_correlation':round_rho,
            'repetitions':repetitions,'seed':seed,'rejection_probability':float(rejection),
            'rejection_mcse':float(np.sqrt(rejection*(1-rejection)/repetitions)),
            'mean_estimate':float(estimates.mean()),'mean_ci_width':float((upper-lower).mean()),
            'coverage':float(((lower<=effect)&(upper>=effect)).mean()),'independent_units':graphs}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--repetitions',type=int,default=1000)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    rows=[simulate(graphs=g,effect=e,cell_sd=d,repetitions=a.repetitions) for g in [8,16,32] for e in [0,.15,.30] for d in [0,.2,.5]]
    with (a.out/'synthetic_power.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (a.out/'assumptions.json').write_text(json.dumps({'empirical_data_used':False,'model':'Gaussian network-by-cell shocks and dependent round averages','scope':'Told marginal contrast; approximate continuous outcome, not ordinal dynamics','rows':rows},indent=2))
    print(a.out)

if __name__=='__main__': main()
