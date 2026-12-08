"""Inference over independently replicated network contrasts, never agent rows."""
import argparse
import csv
import json
import math
import numpy as np
from scipy.stats import t

def holm(pvalues):
    if any(not 0<=p<=1 for p in pvalues):raise ValueError('Invalid p-value')
    order=sorted(range(len(pvalues)),key=pvalues.__getitem__);out=[0.]*len(order);last=0.
    for rank,i in enumerate(order):
        last=max(last,min(1.,(len(order)-rank)*pvalues[i]));out[i]=last
    return out

def summarize(rows):
    ids=[r['network_id'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('Expected one prespecified contrast per independent network')
    if len(rows)<4:raise ValueError('At least four independent networks required; more are usually necessary')
    effects=np.array([float(r['effect']) for r in rows])
    if not np.isfinite(effects).all():raise ValueError('Non-finite contrast')
    mean=float(effects.mean());se=float(effects.std(ddof=1)/math.sqrt(len(effects)))
    if se==0:raise ValueError('No between-network variation; cannot estimate uncertainty')
    c=float(t.ppf(.975,len(effects)-1));p=float(2*t.sf(abs(mean/se),len(effects)-1))
    loo=[float(np.delete(effects,i).mean()) for i in range(len(effects))]
    return {'independent_networks':len(effects),'mean_effect':mean,'standard_error':se,'ci95':[mean-c*se,mean+c*se],'p_two_sided':p,'leave_one_network_out_range':[min(loo),max(loo)],'assumption':'Networks are independently generated and contrast definition was fixed prospectively'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv');a=p.parse_args()
    with open(a.csv,newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    print(json.dumps(summarize(rows),indent=2))

if __name__=='__main__':main()
