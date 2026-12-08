"""Scorer-specific descriptive OLS for one verified interacting network."""
import math
from collections import Counter
from evaluation.frozen import FrozenRun
from evaluation.runner import results as evaluation_results
from research.model_roles import family as registered_family

COLUMNS = ('intercept', 'actual_high', 'told_high', 'interaction')
CELLS = ((0, 0), (1, 0), (0, 1), (1, 1))


def _fit(design, values, selected):
    """Exact saturated binary-design OLS via cell means (no matrix inversion)."""
    groups = {cell: [] for cell in CELLS}
    for agent in sorted(selected, key=str):
        groups[design[agent]].append(values[agent])
    counts = {f'{a}:{t}': len(groups[a, t]) for a, t in CELLS}
    rank = sum(bool(group) for group in groups.values())
    beta = None
    if rank == 4:
        m00, m10, m01, m11 = [math.fsum(groups[c]) / len(groups[c]) for c in CELLS]
        beta = dict(zip(COLUMNS, (m00, m10-m00, m01-m00, m11-m10-m01+m00)))
    return {'n': len(selected), 'agent_ids': sorted(selected, key=str),
            'cell_counts': counts, 'rank': rank, 'beta': beta,
            'status': 'estimable' if rank == 4 else 'rank_deficient',
            'standard_errors': None, 'p_values': None, 'confidence_intervals': None}


def analyze(run, scorers, *, model_families=None):
    """Return a JSON-compatible report; scorers maps labels to evaluation folders.

    Production tags resolve through config.models and research.model_roles.
    model_families is only a fallback for minimal mocks without config.models.
    This function only reads completed artifacts and never runs model inference.
    """
    if not scorers:
        raise ValueError('At least one scorer is required')
    raw = FrozenRun(run)
    config = raw.manifest['config']
    minimal_mock = 'models' not in config

    def family(tag):
        # Production lineage is reviewed centrally, never overridden by callers.
        if not minimal_mock:
            return registered_family(tag).strip().casefold()
        value = (model_families or {}).get(tag)
        if not isinstance(value, str) or not value.strip():
            raise ValueError('Explicit model family required for ' + str(tag))
        return value.strip().casefold()

    roles = {a['llm_model'] for a in raw.agents.values()}
    if minimal_mock:
        writers = roles
    else:
        models = config['models']
        if not isinstance(models, list) or not models:
            raise ValueError('Invalid writer model configuration')
        mapping = {}
        for model in models:
            if (not isinstance(model, dict) or not isinstance(model.get('key'), str)
                    or not isinstance(model.get('tag'), str) or not model['tag'].strip()
                    or model['key'] in mapping):
                raise ValueError('Invalid or duplicate writer model role')
            mapping[model['key']] = model['tag']
        if roles - mapping.keys():
            raise ValueError('Unresolved writer model role')
        writers = {mapping[role] for role in roles}
    writer_families = {family(tag) for tag in writers}
    final = raw.manifest['config']['rounds'] - 1
    design = {}
    posts = {}
    for aid, agent in raw.agents.items():
        actual, told = (agent[k] for k in ('condition_actual_visibility', 'condition_told_visibility'))
        if actual not in {'LOW', 'HIGH'} or told not in {'LOW', 'HIGH'}:
            raise ValueError('Unknown treatment assignment')
        design[aid] = (int(actual == 'HIGH'), int(told == 'HIGH'))
    for pid, post in raw.posts.items():
        if post['round_num'] != final:
            continue
        aid = post['author_id']
        if aid not in design or aid in posts:
            raise ValueError('Expected at most one final-round post per assigned agent')
        posts[aid] = pid
    measurements, metadata, missing = {}, {}, {}
    seen_tags, seen_digests = set(), set()
    panel_rubric = None
    for label, folder in scorers.items():
        manifest, verified_raw, rows = evaluation_results(folder)
        for source in (manifest,):
            if (source['task'] != 'stance' or source['raw_content_hash'] != raw.content_hash
                    or source['source_run_id'] != raw.manifest['run_id']):
                raise ValueError('Panel evaluation task/source mismatch')
        if (verified_raw.content_hash != raw.content_hash
                or verified_raw.manifest['run_id'] != raw.manifest['run_id']):
            raise ValueError('Panel frozen source mismatch')
        rubric = manifest.get('rubric', {})
        version = rubric.get('version')
        if not isinstance(version, str) or not version.strip():
            raise ValueError('Evaluation rubric version required')
        rubric_key = (version, manifest.get('rubric_sha256'), rubric)
        if panel_rubric is not None and rubric_key != panel_rubric:
            raise ValueError('Panel rubric-version/content mismatch')
        panel_rubric = rubric_key
        tag = manifest['evaluator_identity']['model_tag']
        digest = manifest['evaluator_identity'].get('digest')
        if tag in seen_tags or (digest and digest in seen_digests):
            raise ValueError('Duplicate scorer model tag/digest')
        seen_tags.add(tag)
        if digest:
            seen_digests.add(digest)
        identity = manifest['evaluator_identity']
        # Fake panel fixtures declare the reviewed target explicitly. A tag
        # prefix alone never permits bypassing the central lineage registry.
        family_tag = tag
        if identity.get('backend') == 'fake':
            family_tag = identity.get('target_model_tag')
            if not isinstance(family_tag, str) or not family_tag.strip():
                raise ValueError('Fake scorer target_model_tag required')
            scorer_family = registered_family(family_tag).strip().casefold()
        else:
            scorer_family = family(tag)
        if tag in writers or scorer_family in writer_families:
            raise ValueError('Writer and scorer models/families must be disjoint')
        indexed = {}
        for row in rows:
            pid = row['item_key']
            if pid not in raw.posts or pid in indexed:
                raise ValueError('Unknown or duplicate evaluation item')
            indexed[pid] = row
        values, reasons = {}, Counter()
        for aid in design:
            if aid not in posts:
                reasons['no_final_post'] += 1
                continue
            row = indexed.get(posts[aid])
            if row is None:
                reasons['no_judgment'] += 1
            elif row['valid'] != 1:
                reasons['invalid_judgment'] += 1
            elif (type(row['value']) is not int
                  or not math.isfinite(row['value']) or not -3 <= row['value'] <= 3):
                reasons['invalid_value'] += 1
            else:
                values[aid] = abs(row['value'])
        measurements[label] = values
        metadata[label] = {'evaluation_id': manifest['evaluation_id'],
                           'identity': manifest['evaluator_identity'], 'family': scorer_family,
                           'family_model_tag': family_tag,
                           'rubric_version': version, 'rubric_sha256': manifest.get('rubric_sha256')}
        missing[label] = {'assigned': len(design), 'available': len(values),
                          'missing': len(design)-len(values), 'reasons': dict(reasons)}
        verified_raw.reverify()
    common = set(design).intersection(*(set(v) for v in measurements.values()))
    output = {}
    for label, values in measurements.items():
        output[label] = {**metadata[label], 'missingness': missing[label],
                         'excluded_from_common_among_available': len(set(values)-common),
                         'common_valid': _fit(design, values, common),
                         'available_case': _fit(design, values, set(values))}
    raw.reverify()
    return {'schema_version': 1, 'source_run_id': raw.manifest['run_id'],
            'raw_content_hash': raw.content_hash, 'source_classification': raw.manifest['classification'],
            'final_round': final, 'outcome': 'absolute expressed stance (0..3)',
            'design_columns': list(COLUMNS), 'interacting_networks': 1,
            'inference_status': 'DESCRIPTIVE ONLY; scorer measurements are not independent replications',
            'scorers': output}
