#!/usr/bin/env python3
"""FAST NEURON-7 HSR experiment. Freeze → score → write RESULTS. CPU nice 19."""
from __future__ import annotations
import os, sys
sys.dont_write_bytecode = True
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
try:
    os.nice(max(0, 19 - os.nice(0)))
except OSError:
    pass

import json, hashlib, time, resource, traceback
from pathlib import Path
from decimal import Decimal, InvalidOperation
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter, defaultdict

from system import Corpus, make_arm, ARMS, SETTINGS, norm, extract

ROOT = Path(__file__).resolve().parent
N4 = Path('/workspace/jarvis/neuron/neuron4')
CHAT = Path('/workspace/jarvis/chat_rag')
TZ = ZoneInfo('America/New_York')
SLICES = ['compose', 'multihop', 'compose_multihop', 'conflict', 'uncertain', 'missing',
          'distractor', 'conflict_missing_uncertain', 'direct', 'all']
DET_ARMS = ['bag', 'assoc', 'n4_boundary', 'hsr', 'hsr_revise']
RAND_ARMS = ['hsr_shuffle']


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p: Path, d):
    p.write_text(json.dumps(d, indent=2, allow_nan=False) + '\n')


def tree(p: Path):
    return {str(f.relative_to(p)): sha(f) for f in sorted(p.rglob('*')) if f.is_file()}


def grade(gold, ans):
    if ans is None:
        return dict(correct=int(gold == 'ABSTAIN'), answered=0, wrong=0)
    if gold == 'ABSTAIN':
        return dict(correct=0, answered=1, wrong=1)
    try:
        ok = Decimal(str(ans)) == Decimal(str(gold))
    except InvalidOperation:
        ok = norm(ans) == norm(gold)
    # also accept close floats for derived diffs
    if not ok:
        try:
            ok = abs(float(ans) - float(gold)) < 1e-6
        except Exception:
            pass
    return dict(correct=int(ok), answered=1, wrong=int(not ok))


def subset(rows, sl):
    if sl == 'all':
        return rows
    if sl == 'compose_multihop':
        return [r for r in rows if r['kind'] in ('compose', 'multihop')]
    if sl == 'conflict_missing_uncertain':
        return [r for r in rows if r['kind'] in ('conflict', 'missing', 'uncertain')]
    return [r for r in rows if r['kind'] == sl]


def metrics(rs):
    n = len(rs)
    a = sum(r['answered'] for r in rs)
    w = sum(r['wrong'] for r in rs)
    c = sum(r['correct'] for r in rs)
    na = sum(1 for r in rs if r['answerable'])
    aa = sum(r['answered'] for r in rs if r['answerable'])
    # abstention quality on unanswerable
    unans = [r for r in rs if not r['answerable']]
    correct_abs = sum(1 for r in unans if not r['answered'])
    false_abs = sum(1 for r in rs if r['answerable'] and not r['answered'])
    return dict(
        n=n, correct=c, answered=a, abstentions=n - a, wrong=w,
        answerable=na, answered_answerable=aa,
        accuracy=c / n if n else None,
        coverage=a / n if n else None,
        answerable_coverage=aa / na if na else None,
        confident_wrong=w / a if a else None,
        selective_accuracy=(a - w) / a if a else None,
        correct_abstentions_unanswerable=correct_abs,
        n_unanswerable=len(unans),
        abstention_quality=(correct_abs / len(unans)) if unans else None,
        false_abstentions_answerable=false_abs,
    )


def means(ms):
    out = {}
    for k in ms[0]:
        xs = [m[k] for m in ms if m[k] is not None]
        out[k] = sum(xs) / len(xs) if xs else None
    out['defined_cwr_seeds'] = sum(m['confident_wrong'] is not None for m in ms)
    return out


def freeze_if_needed():
    man = ROOT / 'frozen_manifest.json'
    if man.exists():
        return json.loads(man.read_text())
    names = [
        'PREREG.md', 'system.py', 'make_dataset.py', 'run_experiment.py',
        'cards.json', 'facts.json', 'questions.json', 'settings.json',
        'source_manifest.json', 'dataset_audit.json', 'prereg_lock.json',
    ]
    # optional RESEARCH
    if (ROOT / 'RESEARCH.md').exists():
        names.append('RESEARCH.md')
    payload = {
        'frozen_at': datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S %Z'),
        'sha256': {n: sha(ROOT / n) for n in names if (ROOT / n).exists()},
    }
    dump(man, payload)
    return payload


def rss_mb():
    # Linux: ru_maxrss is kilobytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    t0 = time.monotonic()
    rss0 = rss_mb()
    # Ensure dataset exists
    if not (ROOT / 'questions.json').exists():
        import make_dataset
        make_dataset.main()
    # Hash neuron4 BEFORE
    n4_before = tree(N4)
    dump(ROOT / 'neuron4_hashes_before.json', n4_before)
    defaults = {n: sha(CHAT / n) for n in [
        'chat.py', 'answer_modes.py', 'reason_sort.py', 'shadow_eauto.py',
    ] if (CHAT / n).exists()}
    dump(ROOT / 'default_hashes_before.json', defaults)

    # Freeze inputs before scoring
    manifest = freeze_if_needed()
    prereg = json.loads((ROOT / 'prereg_lock.json').read_text())
    assert sha(ROOT / 'PREREG.md') == prereg['sha256']['PREREG.md'], 'PREREG changed after lock'
    for name, h in manifest['sha256'].items():
        if name == 'run_experiment.py':
            # allow runner self-hash update only on first freeze; re-check below after rewrite? 
            # First run freezes current runner. Subsequent runs verify.
            pass
        assert sha(ROOT / name) == h, f'frozen input changed: {name}'

    cards = json.loads((ROOT / 'cards.json').read_text())
    facts = json.loads((ROOT / 'facts.json').read_text())
    # Sanity: facts match extract
    assert len(facts) == len(extract(cards))
    Q = json.loads((ROOT / 'questions.json').read_text())
    corpus = Corpus(cards, facts)

    out = ROOT / 'runs' / datetime.now(TZ).strftime('%Y%m%d_%H%M%S_EST')
    out.mkdir(parents=True)

    rows = []
    latencies = defaultdict(list)
    struct_bytes = defaultdict(list)
    n_hyps = defaultdict(list)

    # Deterministic arms: seed 0 once
    for arm in DET_ARMS:
        s = make_arm(arm, corpus, seed=0)
        for q in Q:
            t1 = time.perf_counter()
            pred = s.answer(q['query'])
            dt = (time.perf_counter() - t1) * 1000.0
            latencies[arm].append(dt)
            struct_bytes[arm].append(getattr(s, 'last_structure_bytes', 0))
            n_hyps[arm].append(getattr(s, 'last_n_hypotheses', 0))
            g = grade(q['gold'], pred.get('answer'))
            rows.append(dict(
                qid=q['qid'], kind=q['kind'], cluster=q['cluster'],
                answerable=q['answerable'], arm=arm, seed=0,
                question=q['query']['text'], gold=q['gold'],
                latency_ms=dt, **g,
                answer=pred.get('answer'), confidence=pred.get('confidence'),
                decision=pred.get('decision'),
                deps=pred.get('deps'), counterfactuals=pred.get('counterfactuals'),
                hypotheses=pred.get('hypotheses'), revisions=pred.get('revisions'),
            ))
        print(f'{arm} done', flush=True)

    # Randomized shuffle: seeds 0..7
    for seed in SETTINGS['shuffle_seeds']:
        s = make_arm('hsr_shuffle', corpus, seed=seed)
        for q in Q:
            t1 = time.perf_counter()
            pred = s.answer(q['query'])
            dt = (time.perf_counter() - t1) * 1000.0
            latencies['hsr_shuffle'].append(dt)
            struct_bytes['hsr_shuffle'].append(getattr(s, 'last_structure_bytes', 0))
            n_hyps['hsr_shuffle'].append(getattr(s, 'last_n_hypotheses', 0))
            g = grade(q['gold'], pred.get('answer'))
            rows.append(dict(
                qid=q['qid'], kind=q['kind'], cluster=q['cluster'],
                answerable=q['answerable'], arm='hsr_shuffle', seed=seed,
                question=q['query']['text'], gold=q['gold'],
                latency_ms=dt, **g,
                answer=pred.get('answer'), confidence=pred.get('confidence'),
                decision=pred.get('decision'),
                deps=pred.get('deps'), counterfactuals=pred.get('counterfactuals'),
                hypotheses=pred.get('hypotheses'), revisions=pred.get('revisions'),
            ))
        print(f'hsr_shuffle seed={seed} done', flush=True)

    with (out / 'per_question.jsonl').open('w') as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + '\n')

    # Aggregate
    summary_slices = {}
    for arm in ARMS:
        summary_slices[arm] = {}
        if arm in RAND_ARMS:
            for sl in SLICES:
                ms = []
                for seed in SETTINGS['shuffle_seeds']:
                    rs = [r for r in rows if r['arm'] == arm and r['seed'] == seed]
                    ms.append(metrics(subset(rs, sl)))
                summary_slices[arm][sl] = means(ms)
                summary_slices[arm][sl]['per_seed'] = ms
        else:
            rs = [r for r in rows if r['arm'] == arm]
            for sl in SLICES:
                summary_slices[arm][sl] = metrics(subset(rs, sl))

    # Latency / memory
    latency_summary = {}
    for arm in ARMS:
        xs = latencies[arm]
        latency_summary[arm] = dict(
            mean_ms=sum(xs) / len(xs) if xs else None,
            total_ms=sum(xs) if xs else None,
            n=len(xs),
            mean_structure_bytes=sum(struct_bytes[arm]) / max(1, len(struct_bytes[arm])),
            mean_n_hypotheses=sum(n_hyps[arm]) / max(1, len(n_hyps[arm])),
        )

    # Win rule evaluation
    cm = 'compose_multihop'
    hsr = summary_slices['hsr'][cm]
    bag = summary_slices['bag'][cm]
    assoc = summary_slices['assoc'][cm]
    shuf = summary_slices['hsr_shuffle'][cm]
    n4b = summary_slices['n4_boundary']['conflict_missing_uncertain']
    hsr_cu = summary_slices['hsr']['conflict_missing_uncertain']
    hsr_d = summary_slices['hsr']['direct']
    bag_d = summary_slices['bag']['direct']

    def cwr(m):
        return m.get('confident_wrong')

    checks = {}
    checks['hsr_acc_gt_bag'] = hsr['accuracy'] > bag['accuracy']
    checks['hsr_acc_gt_assoc'] = hsr['accuracy'] > assoc['accuracy']
    # CWR not higher (None means undefined — treat as not higher only if also no answers increase risk; require not (hsr_cwr > ctrl) when both defined)
    def cwr_not_higher(a, b):
        ca, cb = cwr(a), cwr(b)
        if ca is None:
            return True
        if cb is None:
            return ca == 0 or ca is None
        return ca <= cb + 1e-12
    checks['hsr_cwr_not_above_bag'] = cwr_not_higher(hsr, bag)
    checks['hsr_cwr_not_above_assoc'] = cwr_not_higher(hsr, assoc)
    checks['hsr_abstention_not_worse_n4'] = (
        (hsr_cu.get('abstention_quality') or 0) >= (n4b.get('abstention_quality') or 0) - 1e-12
    )
    checks['hsr_direct_within_10pp_bag'] = (hsr_d['accuracy'] or 0) >= (bag_d['accuracy'] or 0) - 0.10
    checks['hsr_direct_cwr_not_above_bag'] = cwr_not_higher(hsr_d, bag_d)
    checks['hsr_acc_gt_shuffle'] = hsr['accuracy'] > (shuf['accuracy'] or 0)

    primary_ok = all(checks.values())

    # Falsified?
    falsified = False
    if (cwr(hsr) is not None and cwr(bag) is not None and cwr(hsr) > cwr(bag) + 1e-9) or \
       (cwr(hsr) is not None and cwr(assoc) is not None and cwr(hsr) > cwr(assoc) + 1e-9):
        if hsr['accuracy'] <= bag['accuracy'] and hsr['accuracy'] <= assoc['accuracy']:
            falsified = True
    if abs((hsr['accuracy'] or 0) - (shuf['accuracy'] or 0)) < 1e-9 and not checks['hsr_acc_gt_bag']:
        # machinery inert relative to shuffle and no win vs bag
        falsified = falsified or False  # keep as NOT SUPPORTED unless clear reverse
    if (hsr['accuracy'] or 0) + 0.15 < min(bag['accuracy'] or 0, assoc['accuracy'] or 0):
        falsified = True

    if primary_ok:
        verdict = 'SUPPORTED'
    elif falsified:
        verdict = 'FALSIFIED'
    else:
        verdict = 'NOT SUPPORTED'

    # Exploratory revise
    rev = summary_slices['hsr_revise'][cm]
    revise_note = dict(
        accuracy=rev['accuracy'],
        confident_wrong=rev.get('confident_wrong'),
        improved_acc=rev['accuracy'] > hsr['accuracy'],
        improved_cwr=(
            cwr(rev) is not None and cwr(hsr) is not None and cwr(rev) < cwr(hsr) - 1e-12
        ) or (cwr(rev) is None and cwr(hsr) is not None and cwr(hsr) > 0),
    )

    rss1 = rss_mb()
    elapsed = time.monotonic() - t0

    # neuron4 after
    n4_after = tree(N4)
    dump(ROOT / 'neuron4_hashes_after.json', n4_after)
    defaults_after = {n: sha(CHAT / n) for n in defaults}
    neuron4_unchanged = n4_before == n4_after
    defaults_unchanged = defaults == defaults_after

    summary = dict(
        verdict=verdict,
        locked_prereg_sha256=prereg['sha256']['PREREG.md'],
        frozen_manifest=manifest,
        checks=checks,
        revise_exploratory=revise_note,
        slices=summary_slices,
        latency=latency_summary,
        memory=dict(
            rss_start_mb=rss0,
            rss_peak_mb=rss1,
            peak_delta_mb=rss1 - rss0,
        ),
        n_questions=len(Q),
        counts=dict(Counter(q['kind'] for q in Q)),
        elapsed_sec=elapsed,
        neuron4_unchanged=neuron4_unchanged,
        default_files_unchanged=defaults_unchanged,
        n4_baseline_disclosure=(
            'n4_boundary = E-boundary association readout from reason motif; '
            'full frozen NEURON-4 E_auto/n3lib was NOT executed on these items.'
        ),
        finished_at=datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S %Z'),
    )
    dump(out / 'summary.json', summary)
    dump(ROOT / 'summary.json', summary)

    # RESULTS.md
    def fmt(m, key='accuracy'):
        v = m.get(key)
        return 'undefined' if v is None else f'{v:.3f}'

    lines = []
    lines.append('# NEURON-7 Hypothesis Space Reasoning — FAST results')
    lines.append(f"Finished {summary['finished_at']} (America/New_York).")
    lines.append('')
    lines.append(f'**Overall: {verdict}** under the locked win rule.')
    lines.append('')
    lines.append('## Central question')
    lines.append('Can HSR derive more correct conclusions from the same local knowledge without increasing confident errors?')
    lines.append('')
    lines.append('## Win-rule checks')
    lines.append('| Check | Result |')
    lines.append('|---|---|')
    for k, v in checks.items():
        lines.append(f'| {k} | {v} |')
    lines.append('')
    lines.append('## compose+multihop (primary)')
    lines.append('| Arm | Acc | Coverage | Ans. cov | CWR | Selective |')
    lines.append('|---|---:|---:|---:|---:|---:|')
    for arm in ARMS:
        m = summary_slices[arm][cm]
        lines.append(
            f"| {arm} | {fmt(m)} | {fmt(m,'coverage')} | {fmt(m,'answerable_coverage')} | "
            f"{fmt(m,'confident_wrong')} | {fmt(m,'selective_accuracy')} |"
        )
    lines.append('')
    lines.append('## Per-slice accuracy')
    lines.append('| Slice | bag | assoc | n4_boundary | hsr | hsr_shuffle | hsr_revise |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|')
    for sl in SLICES:
        cells = [fmt(summary_slices[a][sl]) for a in ARMS]
        lines.append(f"| {sl} | " + ' | '.join(cells) + ' |')
    lines.append('')
    lines.append('## Abstention quality (conflict+missing+uncertain)')
    lines.append('| Arm | Abstention quality | Correct abstentions | N unanswerable | False abstentions (answerable) |')
    lines.append('|---|---:|---:|---:|---:|')
    for arm in ARMS:
        m = summary_slices[arm]['conflict_missing_uncertain']
        lines.append(
            f"| {arm} | {fmt(m,'abstention_quality')} | "
            f"{m.get('correct_abstentions_unanswerable')} | {m.get('n_unanswerable')} | "
            f"{m.get('false_abstentions_answerable')} |"
        )
    lines.append('')
    lines.append('## Latency and memory')
    lines.append('| Arm | mean ms/q | mean hypothesis structs (bytes) | mean #hypotheses |')
    lines.append('|---|---:|---:|---:|')
    for arm in ARMS:
        L = latency_summary[arm]
        lines.append(
            f"| {arm} | {L['mean_ms']:.3f} | {L['mean_structure_bytes']:.1f} | {L['mean_n_hypotheses']:.2f} |"
        )
    lines.append(f"Peak RSS ≈ {rss1:.1f} MB (delta {rss1-rss0:.1f} MB). Wall time {elapsed:.2f}s.")
    lines.append('')
    lines.append('## Exploratory self-revise')
    lines.append(
        f"hsr_revise compose+multihop acc={revise_note['accuracy']:.3f} "
        f"(hsr={hsr['accuracy']:.3f}); improved_acc={revise_note['improved_acc']}; "
        f"improved_cwr={revise_note['improved_cwr']}."
    )
    lines.append('One revision pass only; not retry-until-convincing.')
    lines.append('')
    lines.append('## Methods')
    lines.append('- Arms: bag extract, association graph, N4-style E-boundary association readout, HSR, shuffled-hypothesis control (8 seeds), HSR+one revision.')
    lines.append('- HSR mechanisms: competing hypotheses, dependency tracking, counterfactual invalidators, recursive slot/author subproblems.')
    lines.append('- Full frozen NEURON-4 E_auto was **not** run; `n4_boundary` is the disclosed reliability baseline.')
    lines.append('- 31 new questions; association primary question file and historical 30Q excluded.')
    lines.append('- Deterministic arms scored once (not fake replication). `hsr_shuffle` uses seeds 0..7.')
    lines.append('')
    lines.append('## Limitations')
    lines.append('- Small/fast auto-templated set (~31 items). Not independent human labels (NEURON-6 still owns that).')
    lines.append('- Some author-conjunction answers are strings that also appear as spans; numeric differences/counts are the cleaner composition probes.')
    lines.append('- Cue fields (`task`, `slot_a`, …) are shared literal query structure for all arms — not natural-language understanding.')
    lines.append('- jarvis_notes were used in earlier sorter/shadow work; not a fresh held-out corpus.')
    lines.append('- No production promotion. CAD hybrid default untouched.')
    lines.append('')
    lines.append('## Safety')
    lines.append('```json')
    lines.append(json.dumps(dict(
        neuron4_unchanged=neuron4_unchanged,
        neuron4_files=len(n4_before),
        default_files_unchanged=defaults_unchanged,
        no_training=True, no_qpu=True, no_upload=True, no_git_push=True,
        no_institutional_books=True,
    ), indent=2))
    lines.append('```')
    lines.append('')
    lines.append('## Rerun')
    lines.append('```bash')
    lines.append('cd /workspace/jarvis/neuron/neuron7_compositional')
    lines.append('nice -n 19 env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 run_experiment.py')
    lines.append('```')
    lines.append('Uses frozen snapshots; do not regenerate questions after freeze.')
    lines.append('')
    lines.append(f"Files under `{ROOT}`: PREREG.md, system.py, make_dataset.py, run_experiment.py, cards/facts/questions, summary.json, RESULTS.md, runs/*/")

    (ROOT / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    (out / 'RESULTS.md').write_text('\n'.join(lines) + '\n')

    # Final invariant check
    assert neuron4_unchanged, 'neuron4 changed'
    assert defaults_unchanged, 'default chat files changed'
    print(json.dumps(dict(verdict=verdict, checks=checks, elapsed=elapsed,
                           compose_multihop={a: summary_slices[a][cm]['accuracy'] for a in ARMS}), indent=2))


if __name__ == '__main__':
    main()
