"""Explicit reviewed model lineage registry; unknown tags fail closed."""
CATALOG={
 'gemma3:12b':{'family':'gemma','gib_download_estimate':8.2},
 'llama3.1:8b':{'family':'llama','gib_download_estimate':4.9},
 'mistral-small3.2:24b':{'family':'mistral','gib_download_estimate':14.3},
 'phi4-mini-reasoning:3.8b':{'family':'phi','gib_download_estimate':3.0},
 'qwen3:4b':{'family':'qwen','gib_download_estimate':2.4},
 'deepseek-r1:7b':{'family':'qwen','gib_download_estimate':4.4},
 'qwen2.5:14b':{'family':'qwen','gib_download_estimate':8.4},
 'gpt-oss:20b':{'family':'gpt-oss','gib_download_estimate':12.2},
}

def family(tag):
    if tag not in CATALOG:raise ValueError('Unreviewed model tag/lineage: '+str(tag))
    return CATALOG[tag]['family']

def validate_roles(writers,scorers):
    if len(set(writers))!=len(writers) or len(set(scorers))!=len(scorers):raise ValueError('Duplicate model roles')
    if len(scorers)<1:raise ValueError('At least one separate scorer required')
    wf={family(t) for t in writers};sf={family(t) for t in scorers}
    if set(writers)&set(scorers) or wf&sf:raise ValueError('Writer/scorer tags or base-model families overlap')
    return {'writer_families':sorted(wf),'scorer_families':sorted(sf),
            'shared_scorer_lineage':len(sf)<len(scorers),'note':'Separate judgments are repeated measurements, not independent experiments'}
