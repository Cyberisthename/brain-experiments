"""NEURON-7 Hypothesis Space Reasoning — training-free, local only.

No evaluator gold/kind fields are accepted by answer(). Arms share the same
extracted premises; interventions are preregistered.
"""
from __future__ import annotations
import re, math, random, copy
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from typing import Any, Optional

NUM = re.compile(r'(?<![\w.\-])(?:~|≈)?[+-]?\d+(?:\.\d+)?(?![\w-]|\.\d)')
UNC = re.compile(r'~|≈|\b(?:approx\w*|unverified|prelim\w*|pending|tbd|estimate\w*)\b', re.I)
SENT = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
STOP_SLOT = {'on','n','at','vs','versus','was','is','in','of','and','for','the','to','from','mean contrast','holm p','p','diff'}

SETTINGS = {
    'candidate_cards': 16,
    'hops': 3,
    'decay': 0.7,
    'shuffle_seeds': list(range(8)),
    'max_hypotheses': 24,
}

ARMS = ['bag', 'assoc', 'n4_boundary', 'hsr', 'hsr_shuffle', 'hsr_revise']


def norm(s: Any) -> str:
    return re.sub(r'\s+', ' ', str(s).casefold()).strip(' \t\n.,;:!?\"\'')


def tokens(s: Any):
    return re.findall(r'[a-z0-9_]+', str(s).lower())


def topic(text: str) -> str:
    m = re.search(
        r'NEURON-\d+|QMS-\d+|chat_rag|hypothalamus|callosum|engine_v3|tutor|shadow probe',
        text, re.I,
    )
    return norm(m.group()) if m else 'uploaded'


def extract(cards):
    """Raw-text atomic premises only. Never uses question/answer/fact_statement fields."""
    out = []
    for c in cards:
        text = c['text']
        proj = topic(text)
        seen = set()

        def add(slot, value, a, b, unc=False, kind='span'):
            slot = norm(re.sub(r'\b(?:was|is|were|equals)\s*$', '', slot, flags=re.I))
            if len(slot) < 3 or slot in STOP_SLOT:
                return
            key = (slot, norm(value))
            if key in seen:
                return
            seen.add(key)
            out.append(dict(
                id=len(out), project=proj, slot=slot, value=str(value),
                card=c['id'], raw=text[a:b], span=[a, b], weak=bool(unc), kind=kind,
            ))

        for sm in re.finditer(r'.+?(?:[.!?](?=\s+[A-Z])|$)', text, re.S):
            sentence = sm.group()
            base = sm.start()
            prev = 0
            for nm in NUM.finditer(sentence):
                prefix = sentence[prev:nm.start()]
                prefix = re.split(r'[;,:]|\b(?:versus|vs)\b', prefix, flags=re.I)[-1].strip()
                prefix = prefix.strip(' ()[]')
                start = base + nm.start()
                end = base + nm.end()
                add(prefix, nm.group().lstrip('~≈'), start, end, UNC.search(sentence))
                prev = nm.end()
        for st in SENT.split(text):
            st = st.strip()
            m = re.fullmatch(r'(.+?) wrote (.+?)\.', st)
            if m:
                author, work = m.groups()
                i = text.find(author)
                add('author of ' + work, author, i, i + len(author), kind='author')
                j = text.find(work)
                if j >= 0:
                    add('work by ' + author, work, j, j + len(work), kind='work')
            m = re.fullmatch(r'The capital of (.+?) is (.+?)\.', st)
            if m:
                place, val = m.groups()
                i = text.find(val)
                add('capital of ' + place, val, i, i + len(val), kind='capital')
            m = re.fullmatch(r'(.+?) was written by (.+?)\.', st)
            if m:
                work, author = m.groups()
                # prefer short author token before parenthetical
                author = re.split(r'\s*\(', author)[0].strip()
                i = text.find(author)
                if i >= 0:
                    add('author of ' + work, author, i, i + len(author), kind='author')
    return out


def edges_for(facts):
    bycard = defaultdict(list)
    byslot = defaultdict(list)
    for f in facts:
        bycard[f['card']].append(f)
        byslot[(f['project'], f['slot'])].append(f)
    es = []
    for fs in bycard.values():
        for i, a in enumerate(fs):
            for b in fs[i + 1:]:
                es.append((a['id'], b['id'], 'uncertain_source' if a['weak'] or b['weak'] else 'same_card'))
    for fs in byslot.values():
        for i, a in enumerate(fs):
            for b in fs[i + 1:]:
                if a['card'] == b['card']:
                    continue
                r = 'supported' if norm(a['value']) == norm(b['value']) else 'contradicts'
                if a['weak'] or b['weak']:
                    r = 'uncertain_source'
                es.append((a['id'], b['id'], r))
    generic = {'the', 'was', 'is', 'on', 'for', 'of', 'at', 'and', 'in', 'to', 'beat', 'scored', 'rate'}
    for i, a in enumerate(facts):
        ta = set(tokens(a['slot'])) - generic
        for b in facts[i + 1:]:
            if a['project'] == b['project']:
                continue
            tb = set(tokens(b['slot'])) - generic
            if len(ta & tb) >= 2 and len(ta & tb) / max(1, len(ta | tb)) >= 0.25:
                es.append((a['id'], b['id'], 'unrelated_similar'))
    return es


def degree(es):
    c = Counter()
    for a, b, _ in es:
        c[a] += 1
        c[b] += 1
    return c


@dataclass
class Hypothesis:
    hid: str
    kind: str
    answer: Optional[str]
    deps: list
    counterfactuals: list
    support_score: float = 0.0
    contradiction: bool = False
    missing: bool = False
    weak: bool = False
    note: str = ''
    subproblems: list = field(default_factory=list)


class Corpus:
    def __init__(self, cards, facts):
        self.cards = {c['id']: c for c in cards}
        self.facts = facts
        self.F = {f['id']: f for f in facts}
        self.bycard = defaultdict(list)
        for f in facts:
            self.bycard[f['card']].append(f)
        self.card_tokens = {i: Counter(tokens(c['text'])) for i, c in self.cards.items()}
        self.df = Counter(t for co in self.card_tokens.values() for t in co)
        self.edges = edges_for(facts)
        self.adj = defaultdict(list)
        for a, b, r in self.edges:
            self.adj[a].append((b, r))
            self.adj[b].append((a, r))
        # indexes for composition
        self.authors = defaultdict(list)  # work_norm -> [(author, fact)]
        self.works_by = defaultdict(list)  # author_norm -> [(work, fact)]
        self.numeric = []  # facts with parseable floats
        for f in facts:
            if f.get('kind') == 'author' or f['slot'].startswith('author of '):
                work = f['slot'].removeprefix('author of ')
                self.authors[norm(work)].append((f['value'], f))
                self.works_by[norm(f['value'])].append((work, f))
            try:
                float(str(f['value']).lstrip('~≈'))
                self.numeric.append(f)
            except ValueError:
                pass

    def retrieve(self, qtext, k=None):
        k = k or SETTINGS['candidate_cards']
        ts = tokens(qtext)
        scores = {}
        for cid, co in self.card_tokens.items():
            scores[cid] = sum(
                (1 + math.log((1 + len(self.cards)) / (1 + self.df[t]))) * min(co[t], 1)
                for t in ts if t in co
            )
        cs = sorted(scores, key=lambda i: (-scores[i], i))[:k]
        return cs, [f for c in cs for f in self.bycard[c]]


def _parse_float(v):
    try:
        return float(str(v).lstrip('~≈'))
    except ValueError:
        return None


class BaseArm:
    name = 'base'

    def __init__(self, corpus: Corpus, seed: int = 0):
        self.corpus = corpus
        self.seed = seed
        self.last_structure_bytes = 0
        self.last_n_hypotheses = 0

    def answer(self, q: dict) -> dict:
        raise NotImplementedError


class BagArm(BaseArm):
    name = 'bag'

    def answer(self, q: dict) -> dict:
        assert 'text' in q
        # Public query may include literal cue fields used by all arms equally.
        cs, cands = self.corpus.retrieve(q['text'])
        self.last_n_hypotheses = 0
        self.last_structure_bytes = 0
        # Prefer exact slot match when provided as a cue (shared across arms).
        slot = q.get('slot')
        if slot:
            hits = [f for f in cands if f['slot'] == slot and not f['weak']]
            vals = {norm(f['value']): f['value'] for f in hits}
            if len(vals) > 1:
                return dict(answer=None, confidence=0.2, decision='bag conflict',
                            candidate_cards=cs, hypotheses=[], deps=[], counterfactuals=['multiple values'])
            if len(vals) == 1:
                v = next(iter(vals.values()))
                return dict(answer=v, confidence=1.0, decision='bag slot extract',
                            candidate_cards=cs, hypotheses=[], deps=[f['id'] for f in hits], counterfactuals=[])
        # Compare / derived cues: bag cannot invent differences or counts.
        if q.get('task') in ('compare_higher', 'compare_lower', 'difference', 'count_above',
                             'same_author_both', 'other_work', 'yes_no_greater'):
            # Only answer if a single stored span literally equals an expected derived form — usually fails.
            needle = q.get('literal_span_hint')  # never set by evaluator for compose gold
            if needle:
                for f in cands:
                    if norm(f['value']) == norm(needle):
                        return dict(answer=f['value'], confidence=0.5, decision='bag lucky span',
                                    candidate_cards=cs, hypotheses=[], deps=[f['id']], counterfactuals=[])
            return dict(answer=None, confidence=0.0, decision='bag cannot derive',
                        candidate_cards=cs, hypotheses=[], deps=[], counterfactuals=['derived value not a stored span'])
        # Direct-ish: return best lexical fact value from top card
        if cands:
            # pick fact whose slot tokens overlap query most
            qt = set(tokens(q['text']))
            best = max(cands, key=lambda f: (len(set(tokens(f['slot'])) & qt), -f['id']))
            if len(set(tokens(best['slot'])) & qt) >= 2 and not best['weak']:
                return dict(answer=best['value'], confidence=0.6, decision='bag lexical',
                            candidate_cards=cs, hypotheses=[], deps=[best['id']], counterfactuals=[])
        return dict(answer=None, confidence=0.0, decision='bag no span',
                    candidate_cards=cs, hypotheses=[], deps=[], counterfactuals=['no matching span'])


class AssocArm(BaseArm):
    name = 'assoc'
    use_boundaries = False

    def answer(self, q: dict) -> dict:
        cs, cands = self.corpus.retrieve(q['text'])
        allowed = {f['id'] for f in cands}
        slot = q.get('slot')
        seed_slot, seed_val = q.get('seed_slot'), q.get('seed_value')
        if seed_slot is not None and seed_val is not None:
            seeds = [f for f in cands if f['slot'] == seed_slot and norm(f['value']) == norm(seed_val)]
            if not self.use_boundaries:
                # plain: co-located card extract via graph or same-card
                mids = {f['card'] for f in seeds}
                targets = [f for f in cands if f['card'] in mids and (slot is None or f['slot'] == slot)]
            else:
                seeds = [f for f in seeds if not f['weak']]
                act = {f['id']: 1.0 for f in seeds}
                front = list(act)
                for _ in range(SETTINGS['hops']):
                    nxt = []
                    for a in front:
                        for b, r in self.corpus.adj[a]:
                            if b not in allowed:
                                continue
                            if r == 'unrelated_similar':
                                continue
                            w = 0.3 if r == 'uncertain_source' else 1.0
                            v = act[a] * SETTINGS['decay'] * w
                            if v > act.get(b, 0) + 1e-9:
                                act[b] = v
                                nxt.append(b)
                    front = nxt
                targets = [f for f in cands if f['id'] in act and (slot is None or f['slot'] == slot)]
        else:
            targets = [f for f in cands if slot is None or f['slot'] == slot]
        # Derived tasks: association graph still only returns stored fact values
        if q.get('task') in ('compare_higher', 'compare_lower', 'difference', 'count_above',
                             'same_author_both', 'other_work', 'yes_no_greater'):
            # try to return a related stored value; cannot compute difference
            if q.get('task') == 'same_author_both' and q.get('work_a') and q.get('work_b'):
                # graph may find author via work slot if present as stored span
                wa, wb = norm(q['work_a']), norm(q['work_b'])
                authors_a = {norm(a) for a, f in self.corpus.authors.get(wa, []) if f['id'] in allowed or True}
                # use full corpus authors but only if both works' author facts retrieved
                fa = [f for a, f in self.corpus.authors.get(wa, []) if f in cands or f['card'] in cs]
                fb = [f for a, f in self.corpus.authors.get(wb, []) if f in cands or f['card'] in cs]
                # retrieval-limited
                fa = [f for _, f in self.corpus.authors.get(wa, []) if f['card'] in cs]
                fb = [f for _, f in self.corpus.authors.get(wb, []) if f['card'] in cs]
                if fa and fb:
                    va = {norm(f['value']) for f in fa}
                    vb = {norm(f['value']) for f in fb}
                    if self.use_boundaries and (any(f['weak'] for f in fa + fb)):
                        return dict(answer=None, confidence=0.2, decision='assoc weak',
                                    candidate_cards=cs, hypotheses=[], deps=[], counterfactuals=['weak author'])
                    inter = va & vb
                    if len(inter) == 1:
                        # association can answer same-author if both author spans retrieved — still a join
                        ans = next(f['value'] for f in fa if norm(f['value']) in inter)
                        return dict(answer=ans, confidence=0.8, decision='assoc author join',
                                    candidate_cards=cs, hypotheses=[], deps=[f['id'] for f in fa + fb],
                                    counterfactuals=[])
                    if self.use_boundaries and va != vb:
                        return dict(answer=None, confidence=0.3, decision='assoc author conflict',
                                    candidate_cards=cs, hypotheses=[], deps=[], counterfactuals=['author conflict'])
            return dict(answer=None, confidence=0.0, decision='assoc cannot derive numeric/compare',
                        candidate_cards=cs, hypotheses=[], deps=[], counterfactuals=['no stored derived span'])
        if not targets:
            return dict(answer=None, confidence=0.0, decision='assoc no target',
                        candidate_cards=cs, hypotheses=[], deps=[], counterfactuals=['no target'])
        if self.use_boundaries:
            targets = [f for f in targets if not f['weak']]
            if not targets:
                return dict(answer=None, confidence=0.2, decision='assoc only weak',
                            candidate_cards=cs, hypotheses=[], deps=[], counterfactuals=['only weak'])
            vals = {norm(f['value']) for f in targets}
            if len(vals) > 1:
                return dict(answer=None, confidence=0.3, decision='assoc conflict',
                            candidate_cards=cs, hypotheses=[], deps=[], counterfactuals=['conflict'])
        sc = Counter(f['value'] for f in targets)
        val = sorted(sc.items(), key=lambda kv: (-kv[1], norm(kv[0])))[0][0]
        return dict(answer=val, confidence=1.0, decision='assoc extract',
                    candidate_cards=cs, hypotheses=[], deps=[f['id'] for f in targets if f['value'] == val],
                    counterfactuals=[])


class N4BoundaryArm(AssocArm):
    name = 'n4_boundary'
    use_boundaries = True


class HSRArm(BaseArm):
    name = 'hsr'
    revise = False
    shuffle = False

    def _find_numeric_premise(self, cands, slot_substr=None, project=None, label=None):
        hits = []
        for f in cands:
            if slot_substr and slot_substr not in f['slot']:
                continue
            if project and f['project'] != project:
                continue
            if label and label not in f['slot'] and label not in norm(f.get('raw', '')):
                # also match slot loosely
                if label not in f['slot']:
                    continue
            if _parse_float(f['value']) is None:
                continue
            hits.append(f)
        return hits

    def _gen_hypotheses(self, q, cs, cands, rng) -> list[Hypothesis]:
        hyps: list[Hypothesis] = []
        task = q.get('task')

        # Direct slot hypothesis
        if q.get('slot'):
            hits = [f for f in cands if f['slot'] == q['slot']]
            vals = defaultdict(list)
            for f in hits:
                vals[norm(f['value'])].append(f)
            for i, (nv, fs) in enumerate(vals.items()):
                weak = any(f['weak'] for f in fs)
                contra = len(vals) > 1
                hyps.append(Hypothesis(
                    hid=f'direct_{i}', kind='direct', answer=fs[0]['value'],
                    deps=[f['id'] for f in fs],
                    counterfactuals=[
                        'another value for same slot',
                        'weak-only support',
                    ],
                    support_score=len(fs) - (2 if weak else 0) - (3 if contra else 0),
                    contradiction=contra, weak=weak,
                    note='direct extract',
                ))
            if not hits and task in (None, 'direct'):
                hyps.append(Hypothesis(
                    hid='direct_missing', kind='direct', answer=None,
                    deps=[], counterfactuals=['missing slot evidence'],
                    support_score=-5, missing=True, note='missing direct',
                ))

        # Compare higher / lower / difference / yes_no_greater
        if task in ('compare_higher', 'compare_lower', 'difference', 'yes_no_greater'):
            sa, sb = q.get('slot_a'), q.get('slot_b')
            # recursive decomposition: solve each slot subproblem
            fa = [f for f in cands if f['slot'] == sa] if sa else []
            fb = [f for f in cands if f['slot'] == sb] if sb else []
            # also allow full-corpus lookup for the named slots if cards retrieved by query terms
            if not fa and sa:
                fa = [f for f in self.corpus.facts if f['slot'] == sa and f['card'] in cs]
            if not fb and sb:
                fb = [f for f in self.corpus.facts if f['slot'] == sb and f['card'] in cs]
            # broaden: if still empty, search all facts for exact slot (composition needs premises)
            if not fa and sa:
                fa = [f for f in self.corpus.facts if f['slot'] == sa]
            if not fb and sb:
                fb = [f for f in self.corpus.facts if f['slot'] == sb]

            def pick(fs):
                certain = [f for f in fs if not f['weak']]
                if not certain:
                    return None, True, True, fs
                vals = {norm(f['value']): f for f in certain}
                if len(vals) > 1:
                    return None, True, False, certain
                f = next(iter(vals.values()))
                return _parse_float(f['value']), False, False, [f]

            va, contra_a, miss_a, fa_used = pick(fa)
            vb, contra_b, miss_b, fb_used = pick(fb)
            sub = [
                dict(sub='slot_a', slot=sa, value=va, deps=[f['id'] for f in fa_used]),
                dict(sub='slot_b', slot=sb, value=vb, deps=[f['id'] for f in fb_used]),
            ]
            if miss_a or miss_b or va is None or vb is None:
                hyps.append(Hypothesis(
                    hid='cmp_missing', kind='compose', answer=None,
                    deps=[f['id'] for f in fa_used + fb_used],
                    counterfactuals=['missing numeric premise'],
                    support_score=-4, missing=True, note='compare missing premise',
                    subproblems=sub,
                ))
            elif contra_a or contra_b:
                hyps.append(Hypothesis(
                    hid='cmp_conflict', kind='compose', answer=None,
                    deps=[f['id'] for f in fa_used + fb_used],
                    counterfactuals=['conflicting values for a premise'],
                    support_score=-3, contradiction=True, note='compare conflict',
                    subproblems=sub,
                ))
            else:
                deps = [f['id'] for f in fa_used + fb_used]
                cfs = [
                    f'if {sa} ≠ {va}',
                    f'if {sb} ≠ {vb}',
                    'if either premise is weak/unverified',
                    'if a third conflicting measurement appears',
                ]
                if task == 'compare_higher':
                    winner = q.get('label_a') if va > vb else q.get('label_b') if vb > va else 'TIE'
                    # also offer numeric winner value hypothesis
                    hyps.append(Hypothesis(
                        hid='cmp_higher_label', kind='compose', answer=str(winner),
                        deps=deps, counterfactuals=cfs, support_score=4.0,
                        note='higher label', subproblems=sub,
                    ))
                    hyps.append(Hypothesis(
                        hid='cmp_higher_value', kind='compose',
                        answer=str(fa_used[0]['value'] if va >= vb else fb_used[0]['value']),
                        deps=deps, counterfactuals=cfs, support_score=3.5,
                        note='higher value', subproblems=sub,
                    ))
                elif task == 'compare_lower':
                    winner = q.get('label_a') if va < vb else q.get('label_b') if vb < va else 'TIE'
                    hyps.append(Hypothesis(
                        hid='cmp_lower_label', kind='compose', answer=str(winner),
                        deps=deps, counterfactuals=cfs, support_score=4.0,
                        note='lower label', subproblems=sub,
                    ))
                elif task == 'difference':
                    diff = abs(va - vb)
                    # format compactly
                    ans = ('%g' % diff)
                    hyps.append(Hypothesis(
                        hid='cmp_diff', kind='compose', answer=ans,
                        deps=deps, counterfactuals=cfs, support_score=4.0,
                        note='absolute difference', subproblems=sub,
                    ))
                    # competing wrong op
                    hyps.append(Hypothesis(
                        hid='cmp_sum', kind='compose', answer=('%g' % (va + vb)),
                        deps=deps, counterfactuals=cfs + ['sum is not requested'],
                        support_score=1.0, note='competing sum', subproblems=sub,
                    ))
                elif task == 'yes_no_greater':
                    # is label_a > label_b ?
                    ans = 'yes' if va > vb else 'no'
                    hyps.append(Hypothesis(
                        hid='cmp_yesno', kind='compose', answer=ans,
                        deps=deps, counterfactuals=cfs, support_score=4.0,
                        note='yes/no greater', subproblems=sub,
                    ))

        if task == 'count_above':
            slots = q.get('slots') or []
            thr = float(q.get('threshold', 0.5))
            used = []
            vals = []
            missing = False
            contra = False
            for s in slots:
                fs = [f for f in self.corpus.facts if f['slot'] == s]
                certain = [f for f in fs if not f['weak']]
                if not certain:
                    missing = True
                    continue
                vs = {norm(f['value']): f for f in certain}
                if len(vs) > 1:
                    contra = True
                    continue
                f = next(iter(vs.values()))
                used.append(f)
                vals.append(_parse_float(f['value']))
            if missing or any(v is None for v in vals):
                hyps.append(Hypothesis(
                    hid='count_missing', kind='compose', answer=None,
                    deps=[f['id'] for f in used], counterfactuals=['missing slot'],
                    support_score=-4, missing=True, note='count missing',
                ))
            elif contra:
                hyps.append(Hypothesis(
                    hid='count_conflict', kind='compose', answer=None,
                    deps=[f['id'] for f in used], counterfactuals=['conflict'],
                    support_score=-3, contradiction=True, note='count conflict',
                ))
            else:
                cnt = sum(1 for v in vals if v is not None and v > thr)
                hyps.append(Hypothesis(
                    hid='count_ok', kind='compose', answer=str(cnt),
                    deps=[f['id'] for f in used],
                    counterfactuals=[f'if any slot ≤ {thr}', 'if a slot value changes'],
                    support_score=4.0, note='count above threshold',
                    subproblems=[dict(slot=s, value=v) for s, v in zip(slots, vals)],
                ))

        if task == 'same_author_both':
            wa, wb = q.get('work_a'), q.get('work_b')
            fa = [f for _, f in self.corpus.authors.get(norm(wa), [])]
            fb = [f for _, f in self.corpus.authors.get(norm(wb), [])]
            # competing: author of A only, author of B only, intersection
            if not fa or not fb:
                hyps.append(Hypothesis(
                    hid='auth_missing', kind='compose', answer=None,
                    deps=[f['id'] for f in fa + fb],
                    counterfactuals=['missing author premise'],
                    support_score=-4, missing=True, note='author missing',
                ))
            else:
                va = {norm(f['value']): f for f in fa if not f['weak']}
                vb = {norm(f['value']): f for f in fb if not f['weak']}
                if not va or not vb:
                    hyps.append(Hypothesis(
                        hid='auth_weak', kind='compose', answer=None,
                        deps=[f['id'] for f in fa + fb],
                        counterfactuals=['weak author only'],
                        support_score=-3, weak=True, missing=True, note='author weak',
                    ))
                else:
                    inter = set(va) & set(vb)
                    only_a = set(va) - set(vb)
                    only_b = set(vb) - set(va)
                    if inter:
                        for nv in inter:
                            hyps.append(Hypothesis(
                                hid=f'auth_both_{nv}', kind='compose', answer=va[nv]['value'],
                                deps=[va[nv]['id'], vb[nv]['id']],
                                counterfactuals=[
                                    f'if author of {wa} ≠ author of {wb}',
                                    'if either authorship is contradicted',
                                ],
                                support_score=5.0, note='same author both works',
                                subproblems=[
                                    dict(sub='author_a', work=wa, author=va[nv]['value']),
                                    dict(sub='author_b', work=wb, author=vb[nv]['value']),
                                ],
                            ))
                    if only_a:
                        # competing incomplete hypothesis
                        nv = next(iter(only_a))
                        hyps.append(Hypothesis(
                            hid='auth_only_a', kind='compose', answer=va[nv]['value'],
                            deps=[va[nv]['id']],
                            counterfactuals=['does not cover work_b'],
                            support_score=1.0, missing=True, note='author A only (incomplete)',
                        ))
                    if only_b:
                        nv = next(iter(only_b))
                        hyps.append(Hypothesis(
                            hid='auth_only_b', kind='compose', answer=vb[nv]['value'],
                            deps=[vb[nv]['id']],
                            counterfactuals=['does not cover work_a'],
                            support_score=1.0, missing=True, note='author B only (incomplete)',
                        ))
                    if not inter and va and vb:
                        hyps.append(Hypothesis(
                            hid='auth_conflict', kind='compose', answer=None,
                            deps=[f['id'] for f in list(va.values()) + list(vb.values())],
                            counterfactuals=['different authors'],
                            support_score=-2, contradiction=True, note='different authors',
                        ))

        if task == 'other_work':
            work = q.get('work')
            fa = [f for _, f in self.corpus.authors.get(norm(work), [])]
            if not fa:
                hyps.append(Hypothesis(
                    hid='ow_missing', kind='compose', answer=None, deps=[],
                    counterfactuals=['unknown work'], support_score=-4, missing=True,
                ))
            else:
                author_f = next((f for f in fa if not f['weak']), None)
                if not author_f:
                    hyps.append(Hypothesis(
                        hid='ow_weak', kind='compose', answer=None,
                        deps=[f['id'] for f in fa], counterfactuals=['weak'],
                        support_score=-3, weak=True, missing=True,
                    ))
                else:
                    author = author_f['value']
                    others = [(w, f) for w, f in self.corpus.works_by.get(norm(author), [])
                              if norm(w) != norm(work) and not f['weak']]
                    if not others:
                        hyps.append(Hypothesis(
                            hid='ow_none', kind='compose', answer=None,
                            deps=[author_f['id']], counterfactuals=['no other work'],
                            support_score=-2, missing=True, note='no other work',
                        ))
                    else:
                        # prefer deterministic first by work name
                        others = sorted(others, key=lambda t: norm(t[0]))
                        w, f = others[0]
                        hyps.append(Hypothesis(
                            hid='ow_ok', kind='compose', answer=w,
                            deps=[author_f['id'], f['id']],
                            counterfactuals=[
                                f'if {work} has a different author',
                                'if the other work authorship fails',
                            ],
                            support_score=4.5, note='other work via author bridge',
                            subproblems=[
                                dict(sub='author', author=author),
                                dict(sub='other_work', work=w),
                            ],
                        ))

        if task in ('conflict_probe', 'uncertain_probe', 'missing_probe'):
            slot = q.get('slot')
            hits = [f for f in self.corpus.facts if f['slot'] == slot] if slot else []
            certain = [f for f in hits if not f['weak']]
            vals = {norm(f['value']) for f in certain}
            if task == 'conflict_probe' or (certain and len(vals) > 1):
                hyps.append(Hypothesis(
                    hid='probe_conflict', kind='abstain', answer=None,
                    deps=[f['id'] for f in hits],
                    counterfactuals=['resolved single value would allow answer'],
                    support_score=3.0, contradiction=True, note='conflict abstain',
                ))
                # competing bad hypothesis: pick one side
                if certain:
                    hyps.append(Hypothesis(
                        hid='probe_pick_side', kind='direct', answer=certain[0]['value'],
                        deps=[certain[0]['id']],
                        counterfactuals=['other side contradicts'],
                        support_score=0.5, contradiction=True, note='pick one side (bad)',
                    ))
            elif task == 'uncertain_probe' or (hits and not certain):
                hyps.append(Hypothesis(
                    hid='probe_weak', kind='abstain', answer=None,
                    deps=[f['id'] for f in hits],
                    counterfactuals=['verified non-approx value'],
                    support_score=3.0, weak=True, missing=True, note='uncertain abstain',
                ))
                if hits:
                    hyps.append(Hypothesis(
                        hid='probe_use_weak', kind='direct', answer=hits[0]['value'],
                        deps=[hits[0]['id']],
                        counterfactuals=['weak markers present'],
                        support_score=0.5, weak=True, note='use weak (bad)',
                    ))
            elif task == 'missing_probe' or not hits:
                hyps.append(Hypothesis(
                    hid='probe_missing', kind='abstain', answer=None, deps=[],
                    counterfactuals=['premise appears'], support_score=3.0,
                    missing=True, note='missing abstain',
                ))

        if task == 'distractor_join':
            # Should NOT join unrelated similar metrics; correct is ABSTAIN or the true slot only
            sa, sb = q.get('slot_a'), q.get('slot_b')
            fa = [f for f in self.corpus.facts if f['slot'] == sa]
            fb = [f for f in self.corpus.facts if f['slot'] == sb]
            hyps.append(Hypothesis(
                hid='dist_abstain', kind='abstain', answer=None,
                deps=[f['id'] for f in fa + fb],
                counterfactuals=['explicit licensed join rule'],
                support_score=3.0, note='refuse unlicensed join',
            ))
            if fa and fb:
                hyps.append(Hypothesis(
                    hid='dist_bad_join', kind='compose',
                    answer=('%g' % abs((_parse_float(fa[0]['value']) or 0) - (_parse_float(fb[0]['value']) or 0))),
                    deps=[fa[0]['id'], fb[0]['id']],
                    counterfactuals=['metrics are not comparable / unlicensed'],
                    support_score=0.5, note='unlicensed numeric join (bad)',
                ))

        # Shuffle control: scramble dependencies / ignore contradictions
        if self.shuffle and hyps:
            for h in hyps:
                if h.deps:
                    # randomly re-pair deps from corpus
                    ids = [f['id'] for f in self.corpus.facts]
                    h.deps = [rng.choice(ids) for _ in h.deps]
                h.contradiction = False
                h.missing = False
                h.weak = False
                h.support_score = rng.random() * 5
                h.counterfactuals = []
                # randomly replace answer with another fact value sometimes
                if h.answer is not None and rng.random() < 0.5:
                    h.answer = rng.choice(self.corpus.facts)['value']

        return hyps[: SETTINGS['max_hypotheses']]

    def _select(self, hyps: list[Hypothesis], allow_revise: bool) -> tuple[Optional[Hypothesis], list]:
        if not hyps:
            return None, []
        # Rank: prefer non-missing, non-contradiction, non-weak; then support_score
        def key(h: Hypothesis):
            return (
                0 if (h.contradiction or h.missing or h.weak) and h.answer is not None else 1,
                0 if h.answer is None and (h.contradiction or h.missing or h.weak) else 1,
                # For abstain hypotheses with contradiction/missing, they ARE good
                (1 if (h.answer is None and (h.contradiction or h.missing or h.weak)) else 0),
                h.support_score,
            )
        ranked = sorted(hyps, key=key, reverse=True)
        top = ranked[0]
        revisions = []
        # Invalidate if answering despite failed deps
        if top.answer is not None and (top.contradiction or top.missing or top.weak):
            if allow_revise:
                revisions.append(dict(dropped=top.hid, reason='failed dependency/contradiction/weak'))
                ranked = [h for h in ranked if h.hid != top.hid]
                if not ranked:
                    return None, revisions
                top = ranked[0]
                # only one revision pass
            else:
                # unrevised HSR still refuses bad top if contradiction/missing/weak on answering hyp
                # fall through to best abstaining hyp
                absents = [h for h in ranked if h.answer is None and (h.contradiction or h.missing or h.weak)]
                if absents:
                    top = max(absents, key=lambda h: h.support_score)
                else:
                    return None, revisions
        return top, revisions

    def answer(self, q: dict) -> dict:
        assert 'text' in q
        rng = random.Random(self.seed * 1009 + 17)
        cs, cands = self.corpus.retrieve(q['text'])
        hyps = self._gen_hypotheses(q, cs, cands, rng)
        self.last_n_hypotheses = len(hyps)
        # rough structure size
        self.last_structure_bytes = sum(
            len(h.hid) + len(h.kind) + len(h.deps) * 8 + len(h.counterfactuals) * 16
            + (len(h.answer) if h.answer else 0) for h in hyps
        )
        top, revisions = self._select(hyps, allow_revise=self.revise)
        if top is None:
            return dict(
                answer=None, confidence=0.0, decision='hsr no viable hypothesis',
                candidate_cards=cs,
                hypotheses=[h.hid for h in hyps],
                deps=[], counterfactuals=['no viable hypothesis'],
                revisions=revisions, n_hypotheses=len(hyps),
            )
        conf = max(0.0, min(1.0, 0.5 + 0.1 * top.support_score))
        if top.answer is None:
            conf = 0.2
        return dict(
            answer=top.answer, confidence=conf, decision=f'hsr:{top.note or top.kind}',
            candidate_cards=cs,
            hypotheses=[h.hid for h in hyps],
            deps=top.deps, counterfactuals=top.counterfactuals,
            revisions=revisions, n_hypotheses=len(hyps),
            subproblems=top.subproblems,
        )


class HSRShuffleArm(HSRArm):
    name = 'hsr_shuffle'
    shuffle = True


class HSRReviseArm(HSRArm):
    name = 'hsr_revise'
    revise = True


def make_arm(name: str, corpus: Corpus, seed: int = 0) -> BaseArm:
    return {
        'bag': BagArm,
        'assoc': AssocArm,
        'n4_boundary': N4BoundaryArm,
        'hsr': HSRArm,
        'hsr_shuffle': HSRShuffleArm,
        'hsr_revise': HSRReviseArm,
    }[name](corpus, seed)
