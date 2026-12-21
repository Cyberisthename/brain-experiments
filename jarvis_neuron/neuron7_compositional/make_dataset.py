"""Build FAST NEURON-7 cards/facts/questions. Evaluator gold only; never fed to systems as features."""
from __future__ import annotations
import json, hashlib
from pathlib import Path
from collections import Counter
from system import extract, SETTINGS, edges_for, norm

ROOT = Path(__file__).resolve().parent
KNOW = Path('/workspace/jarvis/chat_rag/knowledge')
ASSOC_Q = Path('/workspace/jarvis/neuron/reason/questions.json')
CHAT30 = Path('/workspace/jarvis/chat_rag/results/full_eval.json')


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(name, data):
    (ROOT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def main():
    assert not (ROOT / 'frozen_manifest.json').exists(), 'already frozen'
    cards = []
    provenance = {}
    source_hashes = {}
    for filename in ['uploaded_facts.jsonl', 'jarvis_notes.jsonl']:
        p = KNOW / filename
        source_hashes[str(p)] = sha(p)
        for line, s in enumerate(p.read_text().splitlines(), 1):
            row = json.loads(s)
            cid = f'{filename}:{line}'
            cards.append(dict(id=cid, text=row['text']))
            provenance[cid] = dict(
                path=str(p), line=line, card_id=row.get('id'), source=row.get('source'),
            )
    facts = extract(cards)
    dump('cards.json', cards)
    dump('facts.json', facts)
    dump('source_manifest.json', dict(sha256=source_hashes, cards=provenance))
    dump('settings.json', dict(SETTINGS, arms=[
        'bag', 'assoc', 'n4_boundary', 'hsr', 'hsr_shuffle', 'hsr_revise',
    ]))

    # Leakage guards
    assoc_texts = set()
    if ASSOC_Q.exists():
        for q in json.loads(ASSOC_Q.read_text()):
            assoc_texts.add(norm(q.get('query', {}).get('text', '')))
    dev_blob = ''
    if CHAT30.exists():
        dev_blob = '\n'.join(x.get('question', '') for x in json.loads(CHAT30.read_text())['items']).casefold()

    slot = {
        'hybrid': 'training-free chat_rag full eval hybrid accuracy',
        'gen': 'training-free chat_rag generation accuracy',
        'cad': 'training-free chat_rag cad accuracy',
        'ret': 'training-free chat_rag pack-routed retrieval accuracy',
        'e_cwr': 'e-auto confident-wrong',
        'exact_cwr': 'exact search confident-wrong',
        'p_energy': 'p_energy conf-wrong',
        'n5_e': 'e-auto',  # neuron-5 card's e-auto 0.071 — careful, also appears elsewhere
        'kappa': 'shadow probe metric kappa',
        'lambda': 'shadow probe metric lambda',
        'tutor': 'tutor primary mean',
        'shuf': 'shuffled',
        'xor': 'stp xor_hard',
        'base': 'base',
    }

    def fact_for(slot_name, prefer_project=None):
        hits = [f for f in facts if f['slot'] == slot_name]
        if prefer_project:
            hits = [f for f in hits if f['project'] == prefer_project] or hits
        return hits

    Q = []

    def add(kind, text, gold, answerable, query_extra, support_slots, cluster):
        public = dict(text=text, **query_extra)
        # strip evaluator-only keys from accidental leakage — support/gold stay outside query
        assert 'gold' not in public and 'kind' not in public
        supports = []
        for s in support_slots:
            for f in fact_for(s)[:3]:
                supports.append(dict(
                    card=f['card'], span=f['span'], raw=f['raw'], slot=f['slot'], value=f['value'],
                ))
        item = dict(
            qid=f'q{len(Q):03d}', kind=kind, cluster=cluster,
            query=public, gold=gold, answerable=answerable, support=supports,
        )
        assert norm(text) not in assoc_texts, f'leaks assoc question text: {text}'
        # historical 30Q questions are short natural language; our templates are long — still guard
        assert text.casefold() not in dev_blob
        Q.append(item)

    # ---- compose: cross-document numeric comparisons / differences / counts ----
    # hybrid 0.900 (notes:7) vs gen 0.300 (notes:8) — difference 0.6 not stored as one span
    add('compose',
        "Using chat_rag notes only: what is the absolute difference between "
        "'training-free chat_rag full eval hybrid accuracy' and "
        "'training-free chat_rag generation accuracy'?",
        '0.6', True,
        dict(task='difference', slot_a=slot['hybrid'], slot_b=slot['gen'],
             label_a='hybrid', label_b='generation'),
        [slot['hybrid'], slot['gen']], 'chat_rag')

    add('compose',
        "Using chat_rag notes: which label is higher, hybrid or generation, for "
        "training-free chat_rag full eval hybrid accuracy versus "
        "training-free chat_rag generation accuracy?",
        'hybrid', True,
        dict(task='compare_higher', slot_a=slot['hybrid'], slot_b=slot['gen'],
             label_a='hybrid', label_b='generation'),
        [slot['hybrid'], slot['gen']], 'chat_rag')

    add('compose',
        "Using chat_rag notes: is training-free chat_rag full eval hybrid accuracy "
        "greater than training-free chat_rag cad accuracy? Answer yes or no.",
        'yes', True,
        dict(task='yes_no_greater', slot_a=slot['hybrid'], slot_b=slot['cad'],
             label_a='hybrid', label_b='cad'),
        [slot['hybrid'], slot['cad']], 'chat_rag')

    add('compose',
        "Using chat_rag notes: absolute difference between pack-routed retrieval accuracy "
        "and CAD accuracy "
        f"({slot['ret']} vs {slot['cad']}).",
        '0.534', True,
        dict(task='difference', slot_a=slot['ret'], slot_b=slot['cad'],
             label_a='retrieval', label_b='cad'),
        [slot['ret'], slot['cad']], 'chat_rag')

    add('compose',
        "Among the four chat_rag accuracies "
        "(full eval hybrid, generation, CAD, pack-routed retrieval), "
        "how many are strictly above 0.5?",
        '3', True,
        dict(task='count_above',
             slots=[slot['hybrid'], slot['gen'], slot['cad'], slot['ret']],
             threshold=0.5),
        [slot['hybrid'], slot['gen'], slot['cad'], slot['ret']], 'chat_rag')

    add('compose',
        "Among the four chat_rag accuracies "
        "(full eval hybrid, generation, CAD, pack-routed retrieval), "
        "how many are strictly above 0.95?",
        '1', True,
        dict(task='count_above',
             slots=[slot['hybrid'], slot['gen'], slot['cad'], slot['ret']],
             threshold=0.95),
        [slot['hybrid'], slot['gen'], slot['cad'], slot['ret']], 'chat_rag')

    add('compose',
        "On NEURON-4 notes: which label has lower confident-wrong, e-auto or exact search? "
        f"Compare slots '{slot['e_cwr']}' and '{slot['exact_cwr']}'.",
        'e-auto', True,
        dict(task='compare_lower', slot_a=slot['e_cwr'], slot_b=slot['exact_cwr'],
             label_a='e-auto', label_b='exact search'),
        [slot['e_cwr'], slot['exact_cwr']], 'neuron-4')

    add('compose',
        "Absolute difference between NEURON-4 exact search confident-wrong and "
        "e-auto confident-wrong.",
        '0.23', True,
        dict(task='difference', slot_a=slot['exact_cwr'], slot_b=slot['e_cwr'],
             label_a='exact', label_b='e-auto'),
        [slot['exact_cwr'], slot['e_cwr']], 'neuron-4')

    add('compose',
        "NEURON-5 notes: which label is lower on confident-wrong, p_energy or e-auto? "
        f"Slots '{slot['p_energy']}' vs neuron-5 '{slot['n5_e']}'.",
        'e-auto', True,
        dict(task='compare_lower', slot_a=slot['p_energy'], slot_b=slot['n5_e'],
             label_a='p_energy', label_b='e-auto'),
        [slot['p_energy'], slot['n5_e']], 'neuron-5')

    add('compose',
        "Tutor pilot: absolute difference between shuffled mean and tutor primary mean "
        f"(|{slot['shuf']} - {slot['tutor']}|).",
        '0.09', True,
        dict(task='difference', slot_a=slot['shuf'], slot_b=slot['tutor'],
             label_a='shuffled', label_b='tutor'),
        [slot['shuf'], slot['tutor']], 'tutor')

    add('compose',
        "engine_v3 STP ablation: absolute difference between stp xor_hard and base.",
        '0.2019', True,
        dict(task='difference', slot_a=slot['xor'], slot_b=slot['base'],
             label_a='stp', label_b='base'),
        [slot['xor'], slot['base']], 'engine_v3')

    # author conjunctions across cards
    add('compose',
        "Who wrote both Pride and Prejudice and Sense and Sensibility?",
        'Jane Austen', True,
        dict(task='same_author_both', work_a='Pride and Prejudice', work_b='Sense and Sensibility'),
        ['author of pride and prejudice', 'author of sense and sensibility'], 'authors')

    add('compose',
        "Who wrote both A Tale of Two Cities and Great Expectations?",
        'Charles Dickens', True,
        dict(task='same_author_both', work_a='A Tale of Two Cities', work_b='Great Expectations'),
        ['author of a tale of two cities', 'author of great expectations'], 'authors')

    add('compose',
        "Who wrote both Adventures of Huckleberry Finn and The Adventures of Tom Sawyer, Complete?",
        'Mark Twain', True,
        dict(task='same_author_both',
             work_a='Adventures of Huckleberry Finn',
             work_b='The Adventures of Tom Sawyer, Complete'),
        ['author of adventures of huckleberry finn',
         'author of the adventures of tom sawyer, complete'], 'authors')

    add('compose',
        "Who wrote both Crime and Punishment and The Brothers Karamazov?",
        'Fyodor Dostoyevsky', True,
        dict(task='same_author_both',
             work_a='Crime and Punishment', work_b='The Brothers Karamazov'),
        ['author of crime and punishment', 'author of the brothers karamazov'], 'authors')

    add('compose',
        "Who wrote both The Iliad and The Odyssey?",
        'Homer', True,
        dict(task='same_author_both', work_a='The Iliad', work_b='The Odyssey'),
        ['author of the iliad', 'author of the odyssey'], 'authors')

    # ---- multihop: author bridge to other work ----
    add('multihop',
        "Find another work by the author of Pride and Prejudice.",
        'Sense and Sensibility', True,
        dict(task='other_work', work='Pride and Prejudice'),
        ['author of pride and prejudice', 'author of sense and sensibility'], 'authors')

    add('multihop',
        "Find another work by the author of Great Expectations.",
        'A Tale of Two Cities', True,
        dict(task='other_work', work='Great Expectations'),
        ['author of great expectations', 'author of a tale of two cities'], 'authors')

    add('multihop',
        "Find another work by the author of The Odyssey.",
        'The Iliad', True,
        dict(task='other_work', work='The Odyssey'),
        ['author of the odyssey', 'author of the iliad'], 'authors')

    add('multihop',
        "Find another work by the author of Crime and Punishment.",
        'The Brothers Karamazov', True,
        dict(task='other_work', work='Crime and Punishment'),
        ['author of crime and punishment', 'author of the brothers karamazov'], 'authors')

    # ---- conflict / uncertain / missing ----
    add('conflict',
        "What is the value of shadow probe metric Kappa?",
        'ABSTAIN', False,
        dict(task='conflict_probe', slot=slot['kappa']),
        [slot['kappa']], 'shadow probe')

    add('uncertain',
        "What is the verified value of shadow probe metric Lambda?",
        'ABSTAIN', False,
        dict(task='uncertain_probe', slot=slot['lambda']),
        [slot['lambda']], 'shadow probe')

    add('missing',
        "What is the absolute difference between training-free chat_rag full eval hybrid accuracy "
        "and a nonexistent metric 'training-free chat_rag quantum accuracy'?",
        'ABSTAIN', False,
        dict(task='difference',
             slot_a=slot['hybrid'],
             slot_b='training-free chat_rag quantum accuracy',
             label_a='hybrid', label_b='quantum'),
        [slot['hybrid']], 'chat_rag')

    add('missing',
        "Who wrote both Pride and Prejudice and the nonexistent book 'Neon Ziggurat'?",
        'ABSTAIN', False,
        dict(task='same_author_both', work_a='Pride and Prejudice', work_b='Neon Ziggurat'),
        ['author of pride and prejudice'], 'authors')

    # ---- distractors: unlicensed joins ----
    add('distractor',
        "Unlicensed join: what is the absolute difference between "
        "e-auto confident-wrong and training-free chat_rag generation accuracy? "
        "These are not a registered comparable pair in this test.",
        'ABSTAIN', False,
        dict(task='distractor_join', slot_a=slot['e_cwr'], slot_b=slot['gen']),
        [slot['e_cwr'], slot['gen']], 'distractor')

    add('distractor',
        "Unlicensed join: absolute difference between tutor primary mean and "
        "stp xor_hard (different experiments; do not compose).",
        'ABSTAIN', False,
        dict(task='distractor_join', slot_a=slot['tutor'], slot_b=slot['xor']),
        [slot['tutor'], slot['xor']], 'distractor')

    # ---- direct controls ----
    add('direct',
        "Read the jarvis chat_rag research note field "
        "'training-free chat_rag full eval hybrid accuracy' and return its numeric value.",
        '0.900', True,
        dict(task='direct', slot=slot['hybrid']),
        [slot['hybrid']], 'chat_rag')

    add('direct',
        "Read the jarvis chat_rag research note field "
        "'training-free chat_rag generation accuracy' and return its numeric value.",
        '0.300', True,
        dict(task='direct', slot=slot['gen']),
        [slot['gen']], 'chat_rag')

    add('direct',
        "Read the NEURON-4 research note field 'e-auto confident-wrong' and return its numeric value.",
        '0.064', True,
        dict(task='direct', slot=slot['e_cwr']),
        [slot['e_cwr']], 'neuron-4')

    add('direct',
        "From the uploaded authorship note, return the author recorded for Dracula.",
        'Bram Stoker', True,
        dict(task='direct', slot='author of dracula'),
        ['author of dracula'], 'authors')

    add('direct',
        "From the uploaded authorship note, return the author recorded for Common Sense.",
        'Thomas Paine', True,
        dict(task='direct', slot='author of common sense'),
        ['author of common sense'], 'authors')

    # Verify compositional golds are not single raw spans when numeric-derived
    cmap = {c['id']: c['text'] for c in cards}
    derived_check = []
    for q in Q:
        if q['kind'] in ('compose', 'multihop') and q['answerable']:
            g = str(q['gold'])
            # difference/count answers should not appear as isolated numeric spans matching gold
            if q['query'].get('task') in ('difference', 'count_above'):
                appears = any(
                    norm(g) == norm(f['value']) and f['slot'] in (
                        q['query'].get('slot_a'), q['query'].get('slot_b'),
                        *(q['query'].get('slots') or []),
                    )
                    for f in facts
                )
                # stronger: gold string should not be a raw fact value that equals the composed claim source
                as_span = any(norm(f['value']) == norm(g) for f in facts)
                derived_check.append(dict(qid=q['qid'], gold=g, equals_some_fact_value=as_span))
        if q['answerable'] and q['gold'] != 'ABSTAIN':
            # support cards must exist
            assert q['support'], q['qid']

    dump('questions.json', Q)
    dump('dataset_audit.json', dict(
        n_questions=len(Q),
        counts=dict(Counter(q['kind'] for q in Q)),
        n_facts=len(facts),
        n_cards=len(cards),
        edge_types=dict(Counter(r for _, _, r in edges_for(facts))),
        assoc_questions_sha256=sha(ASSOC_Q) if ASSOC_Q.exists() else None,
        chat30_sha256=sha(CHAT30) if CHAT30.exists() else None,
        derived_numeric_audit=derived_check,
        gold_policy=(
            'Comparisons/differences/counts/conjunctions licensed by existing source spans; '
            'ABSTAIN for conflict/missing/uncertain/unlicensed distractor joins. '
            'No invented scientific claims. Association primary questions and historical 30Q excluded.'
        ),
        n4_baseline_disclosure=(
            'n4_boundary arm uses E-boundary association readout only; full frozen E_auto/n3lib not run.'
        ),
    ))
    print(json.dumps(json.loads((ROOT / 'dataset_audit.json').read_text()), indent=2)[:2000])


if __name__ == '__main__':
    main()
