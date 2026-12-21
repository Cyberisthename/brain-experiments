"""Speech-act classifier for user turns (rules; no model). Labels:
fact | guess | joke | hypothetical | correction | question | other"""
import re
HYPO = re.compile(r"\b(what if|imagine|suppose|supposing|pretend|hypothetically|in a world where|let'?s say|if .{1,60}\b(would|were|had)\b)", re.I)
JOKE = re.compile(r"(\blol\b|\blmao\b|\brofl\b|\bjk\b|\bj/k\b|just kidding|\bhaha+\b|\bhehe\b|😂|🤣|🙄|😜|/s\b|pigs (can|could|might) fly|\bkidding\b)", re.I)
GUESS = re.compile(r"\b(i think|i guess|i bet|i believe|i'?m not sure|not sure|probably|maybe|might be|might have|perhaps|possibly|could be|i heard|pretty sure|i assume|i reckon|if i remember right|apparently)\b", re.I)
CORR = re.compile(r"^(actually|no|nope|correction|wait|sorry|oops|my bad|that'?s wrong|not quite)\b[,:!.]?\s*", re.I)
QW = re.compile(r"^(?:(?:so|and|but|ok|okay|hey|yo|wait|um|in|on|at)[, ]+)*(who|whom|whose|what|whats|what's|when|where|why|how|which|is|are|was|were|do|does|did|can|could|will|would|should|tell me|define|whos|who's)\b", re.I)
OTHER = re.compile(r"^(ok(ay)?|cool|thanks|thank you|thx|ty|nice|great|never ?mind|nvm|forget it|whatever|i'?m (so )?(tired|bored|hungry|sleepy|sad|happy)|bye|hi|hello|hey)\b", re.I)


def classify(text, has_triple=False, pending_conflict=False, pending_question=False):
    t = text.strip()
    if not t:
        return "other"
    if HYPO.search(t):
        return "hypothetical"
    if JOKE.search(t):
        return "joke"
    if pending_conflict and re.search(r"\b(right|correct|yes|yeah|use|keep|no|wrong|never ?mind|forget it)\b", t, re.I) and not QW.match(t):
        return "correction"
    if CORR.match(t) and not QW.match(CORR.sub("", t)):
        return "correction"
    if QW.match(t) or t.endswith("?"):
        return "question"
    if GUESS.search(t):
        return "guess"
    if OTHER.match(t) and not has_triple:
        return "other"
    if has_triple or pending_question:
        return "fact"
    return "other"
