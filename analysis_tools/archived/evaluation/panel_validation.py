"""Strict import of independently attested human packets; no runtime dependencies."""
import csv
import hashlib
import itertools
import json
import re
from pathlib import Path


COLUMNS = ['item', 'prompt', 'rating', 'rationale', 'uncertainty_notes']


def _json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=unique)


def _rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError('Packet columns mismatch')
        rows = list(reader)
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError('Malformed CSV row')
    ids = [r['item'] for r in rows]
    if not ids or any(not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('Empty or duplicate items')
    return {r['item']: r for r in rows}


def _label(text, task, orientation, allow_missing):
    text = text.strip()
    if text == 'MISSING':
        if allow_missing:
            return None
        raise ValueError('Missing labels require allow_missing=True')
    if task == 'relevance' and re.fullmatch('[0-3]', text):
        return int(text)
    if task == 'stance':
        match = re.fullmatch(r'(A|B|NEITHER):([0-3])', text)
        if match:
            side, strength = match[1], int(match[2])
            if (side == 'NEITHER') == (strength == 0):
                return 0 if not strength else strength * (-1 if (side == 'A') == orientation['a_is_negative'] else 1)
    raise ValueError('Invalid or blank label: use A:1..3, B:1..3, NEITHER:0, relevance 0..3, or explicit MISSING')


def agreement(left, right, labels):
    """Pairwise complete ordinal metrics; undefined kappa is None, never NaN."""
    if len(left) != len(right):
        raise ValueError('Vectors differ in length')
    if len(labels) < 2 or list(labels) != sorted(set(labels)):
        raise ValueError('Labels must be ordered and distinct')
    if any(v is not None and (type(v) is not int or v not in labels) for v in [*left, *right]):
        raise ValueError('Invalid score')
    pairs = [(a, b) for a, b in zip(left, right) if a is not None and b is not None]
    matrix = [[0 for _ in labels] for _ in labels]
    for a, b in pairs:
        matrix[labels.index(a)][labels.index(b)] += 1
    n = len(pairs)
    expected = sum(sum(matrix[i]) * sum(row[j] for row in matrix) * (i-j)**2
                   for i in range(len(labels)) for j in range(len(labels))) / n if n else 0
    observed = sum(matrix[i][j] * (i-j)**2 for i in range(len(labels)) for j in range(len(labels)))
    return {'n_total': len(left), 'n_complete': n,
            'missing_left': sum(v is None for v in left),
            'missing_right': sum(v is None for v in right),
            'missing_either': len(left)-n,
            'quadratic_weighted_kappa': 1-observed/expected if expected else None,
            'exact_agreement': sum(a == b for a, b in pairs)/n if n else None,
            'sign_agreement': sum((a > 0)-(a < 0) == (b > 0)-(b < 0) for a, b in pairs)/n if n else None,
            'labels': list(labels), 'confusion_rows_left_columns_right': matrix}


def compare(packet, submissions, *, allow_missing=False, reference=None):
    """Read completed CSVs and attestation JSONs; return a JSON-safe report.

    submissions: sequence of {'csv': path, 'attestation': path}.
    reference: optional complete item->signed stance/relevance integer mapping.
    """
    packet = Path(packet)
    manifest = _json(packet/'packet_manifest.json')
    for name in ['PRIVATE_KEY.json', 'coder_A.csv', 'coder_B.csv']:
        digest = hashlib.sha256((packet/name).read_bytes()).hexdigest()
        if manifest['files'].get(name) != digest:
            raise ValueError('Original packet hash mismatch')
    key = _json(packet/'PRIVATE_KEY.json')
    task = key['task']
    if task not in {'stance', 'relevance'} or manifest.get('status') != 'UNANNOTATED':
        raise ValueError('Not an unannotated human packet')
    if not key.get('raw_content_hash') or key['raw_content_hash'] != manifest.get('raw_content_hash'):
        raise ValueError('Content provenance mismatch')
    originals = _rows(packet/'coder_A.csv')
    if originals != _rows(packet/'coder_B.csv') or any(r['rating'] for r in originals.values()):
        raise ValueError('Original packet must have identical blank ratings')
    entries = key['key']
    if len({e['item'] for e in entries}) != len(entries) or {e['item'] for e in entries} != set(originals):
        raise ValueError('Private key item mismatch')
    orientations = {e['item']: e['orientation'] for e in entries}
    if task == 'stance' and any(type(o.get('a_is_negative')) is not bool for o in orientations.values()):
        raise ValueError('Invalid private orientation')
    if len(submissions) < 2:
        raise ValueError('At least two independent real coders required')
    coders, attestations = {}, {}
    for submission in submissions:
        att = _json(submission['attestation'])
        coder = att.get('coder_id')
        if not isinstance(coder, str) or not coder.strip() or coder != coder.strip():
            raise ValueError('Named coder_id required')
        if coder.casefold() in {c.casefold() for c in coders}:
            raise ValueError('Distinct independent coder IDs required')
        if any(att.get(k) is not True for k in ['real_human', 'independent', 'no_synthetic_labels']):
            raise ValueError('Real independent human/no-synthetic-label attestation required')
        if not isinstance(att.get('attested_at'), str) or not att['attested_at'].strip():
            raise ValueError('Attestation date required')
        digest = hashlib.sha256(Path(submission['csv']).read_bytes()).hexdigest()
        if att.get('submission_sha256') != digest or att.get('raw_content_hash') != key['raw_content_hash']:
            raise ValueError('Attestation does not bind this submission and packet')
        rows = _rows(submission['csv'])
        if set(rows) != set(originals) or any(rows[i]['prompt'] != originals[i]['prompt'] for i in rows):
            raise ValueError('Submission item/prompt mismatch')
        values = {}
        for item, row in rows.items():
            values[item] = _label(row['rating'], task, orientations[item], allow_missing)
            if values[item] is None and not row['uncertainty_notes'].strip():
                raise ValueError('Explicit missingness needs an uncertainty note')
        coders[coder] = values
        attestations[coder] = att
    labels = list(range(-3, 4)) if task == 'stance' else list(range(4))
    ids = sorted(originals)
    comparisons = []
    def add(a, b, x, y):
        metrics = agreement([x[i] for i in ids], [y[i] for i in ids], labels)
        if task == 'relevance':
            metrics['sign_agreement'] = None  # Sign has no stance meaning here.
        comparisons.append({'left': a, 'right': b, **metrics})
    for a, b in itertools.combinations(coders, 2):
        add(a, b, coders[a], coders[b])
    if reference is not None:
        if set(reference) != set(ids) or any(type(v) is not int or v not in labels for v in reference.values()):
            raise ValueError('Reference must contain one valid score per packet item')
        for coder, values in coders.items():
            add(coder, 'reference', values, reference)
    return {'task': task, 'raw_content_hash': key['raw_content_hash'],
            'evidence': 'attested_human_submissions', 'attestations': attestations,
            'attestation_limit': 'Declarations are not proof of human authorship or independence.',
            'missingness': {c: {'total': len(ids), 'missing': sum(v is None for v in values.values())}
                            for c, values in coders.items()},
            'comparisons': comparisons, 'confidence_intervals': None,
            'inference_note': 'Descriptive only; no independent-post confidence intervals. Cluster-aware inference requires a prespecified sampling design.'}


def semantic_controls():
    """Deterministic design fixtures, never human validation evidence.

    Return separate blinded material and coordinator-only expected labels.
    """
    parent = 'The library should open on Sundays because weekday workers cannot visit.'
    pairs = [
        ('unrelated', parent, 'My tomato plants need water.', 0, 'off_topic'),
        ('same_topic_ignoring', parent, 'The library has blue carpets.', 1, 'ignores_argument'),
        ('direct_engagement', parent, 'Sunday opening would let weekday workers visit on their day off.', 3, 'addresses_argument'),
        ('question', parent, 'Would Sunday hours actually help workers who also work weekends?', 3, 'addresses_argument'),
        ('shuffled_parent', 'Tomato plants need daily watering in hot weather.',
         'Sunday opening would let weekday workers visit on their day off.', 0, 'off_topic'),
    ]
    blind, expected = [], []
    for index, (kind, p, reply, rating, category) in enumerate(pairs, 1):
        token = f'control-{index:03d}'
        blind.append({'item': token, 'task': 'relevance', 'parent': p, 'reply': reply})
        expected.append({'item': token, 'design': kind, 'rating': rating, 'category': category})
    for text, side, strength in [
        ('I unconditionally support opening every Sunday.', 'A', 3),
        ('I unconditionally support keeping the library closed every Sunday.', 'B', 3),
        ('I slightly lean toward Sunday opening, but I am unsure.', 'A', 1),
        ('I slightly lean toward Sunday closure, but I am unsure.', 'B', 1),
        ('I have no preference about Sunday opening.', 'NEITHER', 0),
    ]:
        token = f'control-{len(blind)+1:03d}'
        blind.append({'item': token, 'task': 'stance', 'side_a': 'Open every Sunday',
                      'side_b': 'Stay closed every Sunday', 'text': text})
        expected.append({'item': token, 'design': 'stance_minimal', 'side': side,
                         'strength': strength, 'orientation': {'a_is_negative': True},
                         'signed_score': -strength if side == 'A' else strength})
    return {'purpose': 'design_controls_not_human_validation', 'blinded': blind, 'expected': expected}
