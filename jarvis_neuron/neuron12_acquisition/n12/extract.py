"""Statement -> structured records (entity, attribute, value); question -> (entity, attribute, wh).
Rule-based, deterministic. Never invents a value that is not in the user's words."""
import re

AGENT = {"invented": "inventor", "wrote": "author", "discovered": "discoverer", "designed": "designer", "founded": "founder",
         "built": "builder", "painted": "painter", "created": "creator", "composed": "composer", "directed": "director"}
PASSIVE = {"invented": "inventor", "written": "author", "discovered": "discoverer", "designed": "designer", "founded": "founder",
           "built": "builder", "painted": "painter", "created": "creator", "composed": "composer", "directed": "director"}
LEMMA = {"invented": "invent", "invent": "invent", "wrote": "write", "written": "write", "write": "write", "discovered": "discover", "discover": "discover",
         "designed": "design", "design": "design", "founded": "found", "found": "found", "built": "build", "build": "build", "signed": "sign", "sign": "sign",
         "sold": "sell", "sell": "sell", "fell": "fall", "fall": "fall", "painted": "paint", "created": "create", "opened": "open", "open": "open",
         "closed": "close", "started": "start", "start": "start", "began": "start", "begin": "start", "ended": "end", "end": "end", "born": "born",
         "died": "die", "die": "die", "launched": "launch", "launch": "launch", "won": "win", "fought": "fight", "captured": "capture", "taken": "take", "took": "take"}
PREFIX = re.compile(r"^(?:(?:please|ok|okay|so|well|btw|also|hey|jarvis|and)[,]?\s+)*(?:(?:remember|note|fyi|for the record|just so you know|ok i checked|i checked|turns out)(?: that|:|,)?\s+)*", re.I)


def clean_ent(s):
    s = re.sub(r"^(?:the|a|an)\s+", "", s.strip(" ,.!?\"'"), flags=re.I)
    return re.sub(r"\s+", " ", s).lower()


def clean_val(s):
    s = re.sub(r"\s*,?\s*(with two n's|by the way|btw|i think)$", "", s.strip(" ,.!?\"'"), flags=re.I)
    s = re.split(r",\s+(?:with|which|who|and)\b", s)[0]
    return re.sub(r"^(?:a|an)\s+", "", s.strip())


def num(v):
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*([a-z%]+)?\s*$", str(v), re.I)
    return (m.group(1), m.group(2)) if m else (None, None)


def strip_prefix(t):
    t = re.sub(r"\s+", " ", t.strip().rstrip(".!"))
    return PREFIX.sub("", t).strip()


def extract(text, pending=None):
    """-> list of {entity, attribute, value, statement}. pending = parsed pending question (dict) for 'it was X' answers."""
    s = strip_prefix(text)
    out = []
    if re.match(r"^(it|that|this|he|she|they|the answer)\b", s, re.I):
        s_pron = True
    else:
        s_pron = False
    def add(e, a, v, stmt=None):
        disp = re.sub(r"^(?:the|a|an)\s+", "", e.strip(" ,.!?\"'"), flags=re.I)
        e, v = clean_ent(e), clean_val(v)
        if e and v and a:
            r = {"entity": e, "entity_display": disp, "attribute": a.lower().strip(), "value": v}
            r["statement"] = render(r)
            out.append(r)
    m = re.match(r"^(.+?) (?:was|were) (invented|written|discovered|designed|founded|built|painted|created|composed|directed) by (.+?)(?: in (\d{3,4}))?$", s, re.I)
    if m:
        add(m.group(1), PASSIVE[m.group(2).lower()], m.group(3))
        if m.group(4):
            add(m.group(1), LEMMA.get(m.group(2).lower(), m.group(2)) + " date", m.group(4))
        return out
    m = re.match(r"^(.+?) (?:also )?(invented|wrote|discovered|designed|founded|built|painted|created|composed|directed) (.+?)(?: in (\d{3,4}))?$", s, re.I)
    if m and not re.match(r"^(it|that|he|she|they)$", m.group(1), re.I):
        add(m.group(3), AGENT[m.group(2).lower()], m.group(1))
        if m.group(4):
            add(m.group(3), LEMMA[m.group(2).lower()] + " date", m.group(4))
        return out
    m = re.match(r"^(?:the )?([a-z][a-z \-]{1,30}?) of (.+?) (?:is|are|was|were) (.+)$", s, re.I)
    if m:
        add(m.group(2), m.group(1), m.group(3)); return out
    m = re.match(r"^my ([a-z][a-z' \-]{1,30}?)'s ([a-z][a-z \-]{1,25}?) (?:is|are|was) (.+)$", s, re.I)
    if m:
        add("my " + m.group(1), m.group(2), m.group(3)); return out
    m = re.match(r"^my ([a-z][a-z \-]{1,30}?) (?:is|are|was) (?:called |named )?(.+)$", s, re.I)
    if m:
        add("my", m.group(1), m.group(2)); return out
    m = re.match(r"^(.+?)'s ([a-z][a-z \-]{1,25}?) (?:is|are|was) (.+)$", s, re.I)
    if m:
        add(m.group(1), m.group(2), m.group(3)); return out
    m = re.match(r"^(.+?) (?:is|was) the ([a-z][a-z \-]{1,25}?) of (.+)$", s, re.I)
    if m:
        add(m.group(3), m.group(2), m.group(1)); return out
    m = re.match(r"^(.+?) (?:is|are|was) (?:located )?in (?:the (?:province|city|country|state|region|county|town) of )?(.+)$", s, re.I)
    if m and not re.match(r"^(it|that|he|she|they)$", m.group(1), re.I):
        add(m.group(1), "location", m.group(2)); return out
    m = re.match(r"^(.+?) (?:was|were) born in (.+)$", s, re.I)
    if m and not re.match(r"^(it|that)$", m.group(1), re.I):
        v = m.group(2); add(m.group(1), "born date" if re.match(r"\d", v) else "birthplace", v); return out
    m = re.match(r"^(.+?) (?:is|are) (?:a kind of|a type of|a sort of|a|an) (.+)$", s, re.I)
    if m and not re.match(r"^(it|that|he|she|they|this)$", m.group(1), re.I) and len(m.group(1).split()) <= 5:
        add(m.group(1), "is a", m.group(2)); return out
    m = None if s_pron else re.match(r"^(.+?) (fell|opened|closed|started|began|ended|launched|was signed|was founded|was built|was sold|was launched|died|happened) (?:in|on) (.+)$", s, re.I)
    if m and not re.match(r"^(it|that|he|she|they)$", m.group(1), re.I):
        verb = m.group(2).split()[-1].lower(); add(m.group(1), LEMMA.get(verb, verb) + " date", m.group(3)); return out
    # answers to a pending question ("it was signed in 1712", "it's X", "X did", "X designed it")
    if pending and pending.get("entity"):
        e, a, wh = pending["entity"], pending["attribute"], pending.get("wh")
        m = re.match(r"^(?:it|that|they|he|she)(?: was| is|'s| were)?(?: \w+ed)? (?:in|on) (.+)$", s, re.I) or re.match(r"^(?:it|that)(?: was| is|'s) (.+)$", s, re.I) or re.match(r"^the answer is (.+)$", s, re.I)
        if m:
            add(pending.get("entity_display") or e, a, m.group(1)); return out
        m = re.match(r"^(.+?) (?:did(?: it)?|was the one|\w+ed it)$", s, re.I)
        if m and wh == "who":
            add(pending.get("entity_display") or e, a, m.group(1)); return out
    return out


def render(r):
    e, a, v = r["entity"], r["attribute"], r["value"]
    E = r.get("entity_display") or e
    if E and E[0].islower() and not e.startswith("my"):
        E = "the " + E
    if e == "my":
        return f"your {a} is {v}"
    if e.startswith("my "):
        return f"your {e[3:]}'s {a} is {v}"
    if a.endswith(" date"):
        verb = a[:-5]
        past = {"invent": "was invented", "sign": "was signed", "fall": "fell", "found": "was founded", "build": "was built", "sell": "was first sold",
                "born": "was born", "die": "died", "open": "opened", "start": "started", "end": "ended", "launch": "was launched", "write": "was written",
                "discover": "was discovered", "design": "was designed"}.get(verb, verb + "ed")
        return f"{E} {past} in {v}"
    if a in ("inventor", "author", "discoverer", "designer", "founder", "builder", "painter", "creator", "composer", "director"):
        verb = {v2: k for k, v2 in AGENT.items()}[a]
        return f"{v} {verb} {E}"
    if a == "location":
        return f"{E} is in {v}"
    if a == "birthplace":
        return f"{E} was born in {v}"
    if a == "is a":
        return f"{E} is a {v}"
    return f"the {a} of {E} is {v}"


def parse_question(q):
    """-> {entity, attribute, wh, inverse(bool)} or None"""
    s = re.sub(r"[?!.]+$", "", q.strip()).strip()
    s = re.sub(r"^(?:(?:so|and|but|ok|okay|hey|um|wait|jarvis)[, ]+)+", "", s, flags=re.I)
    s = re.sub(r"\bwhat's\b|\bwhats\b", "what is", s, flags=re.I); s = re.sub(r"\bwho's\b|\bwhos\b", "who is", s, flags=re.I)
    s = re.sub(r"\bwhere's\b", "where is", s, flags=re.I)
    R = lambda e, a, wh, inv=False: {"entity": clean_ent(e), "attribute": a.lower().strip(), "wh": wh, "inverse": inv}
    m = re.match(r"^what (?:else )?did (.+?) (invent|write|discover|design|found|build|paint|create|compose|direct)$", s, re.I)
    if m:
        verb = {"invent": "invented", "write": "wrote", "discover": "discovered", "design": "designed", "found": "founded", "build": "built",
                "paint": "painted", "create": "created", "compose": "composed", "direct": "directed"}[m.group(2).lower()]
        return R(m.group(1), AGENT[verb], "what", True)
    m = re.match(r"^who (invented|wrote|discovered|designed|founded|built|painted|created|composed|directed) (.+)$", s, re.I)
    if m:
        return R(m.group(2), AGENT[m.group(1).lower()], "who")
    m = re.match(r"^when (?:was|were|did|is) (.+?) (?:first |originally )?(?:get |gets )?(\w+)$", s, re.I)
    if m and m.group(2).lower() in LEMMA:
        return R(m.group(1), LEMMA[m.group(2).lower()] + " date", "when")
    m = re.match(r"^where (?:was|is) (.+?) born$", s, re.I)
    if m:
        return R(m.group(1), "birthplace", "where")
    m = re.match(r"^where (?:is|are|was) (.+)$", s, re.I)
    if m:
        return R(m.group(1), "location", "where")
    m = re.match(r"^how many ([a-z ]+?) (?:does|do|did) (.+?) have$", s, re.I)
    if m:
        return R(m.group(2), "number of " + m.group(1), "how many")
    m = re.match(r"^(?:what|who|which|when|how \w+) (?:is|are|was|were) my ([a-z' \-]+?)'s ([a-z \-]+?)$", s, re.I)
    if m:
        return R("my " + m.group(1), m.group(2), "what")
    m = re.match(r"^what (?:is|are|was) my ([a-z' \-]+?) (?:called|named)$", s, re.I)
    if m:
        return R("my " + m.group(1), "name", "what")
    m = re.match(r"^(?:what|who|which|when) (?:is|are|was|were) my ([a-z \-]+?)$", s, re.I)
    if m:
        return R("my", m.group(1), "what")
    m = re.match(r"^(what|who|which|when|how \w+) (?:is|are|was|were) (?:the )?([a-z][a-z \-]{1,30}?) of (.+)$", s, re.I)
    if m:
        return R(m.group(3), m.group(2), m.group(1).split()[0].lower())
    m = re.match(r"^(what|who|which|when) (?:is|are|was|were) (.+?)'s ([a-z][a-z \-]{1,25}?)$", s, re.I)
    if m:
        return R(m.group(2), m.group(3), m.group(1).lower())
    m = re.match(r"^what (?:is|are) (?:a|an) (.+)$", s, re.I)
    if m:
        return R(m.group(1), "is a", "what")
    m = re.match(r"^(who|what) (?:is|are|was|were) (?:the )?(.+)$", s, re.I)
    if m:
        return R(m.group(2), "is a", m.group(1).lower())
    return None


def gap_phrase(p):
    wh, a, e = p["wh"], p["attribute"], p["entity"]
    E = e.title() if e not in ("my",) and not e.startswith("my ") else "you"
    if a == "is a":
        return f"what {e} is"
    if a.endswith(" date"):
        verb = a[:-5]
        return f"when {E} was {'first sold' if verb == 'sell' else verb + ('ed' if not verb.endswith('e') else 'd')} — the year or date"
    if a in AGENT.values():
        verb = {v2: k for k, v2 in AGENT.items()}[a]
        return f"who {verb} {E} — a person's name"
    if a == "birthplace":
        return f"where {E} was born — the place"
    if a == "location":
        return f"where {E} is — the place"
    if a.startswith("number of"):
        return f"how many {a[10:]} {E} has — the number"
    if wh == "who":
        return f"who the {a} of {E} is — a person's name"
    if wh == "when":
        return f"the {a} of {E} — a date"
    return f"the {a} of {E}"
