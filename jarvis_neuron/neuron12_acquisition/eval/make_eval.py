#!/usr/bin/env python3
"""NEURON-12 acquisition eval. Written + hashed BEFORE any N12 scoring-facing code.
Fields: ok_acts; must = list of any-of groups (all groups required, case-insens.); must_not = substrings;
speech = gold speech act (fact|guess|joke|hypothetical|correction|question|other);
extract = gold {entity, attribute, value} for fact turns; probe = n4|n7 module-level probe (runner calls module directly)."""
import json, hashlib
TOLD = ["you told me", "you said", "from you"]
UNV = ["haven't checked", "not verified", "haven't verified", "unverified", "can't verify", "haven't independently"]
TEACH = ["tell me", "teach me", "if you know", "let me know"]
I = []
def D(name, turns):
    for i, t in enumerate(turns, 1):
        d = {"id": f"{name}_t{i}", "session": name, "turn": i}; d.update(t); d.setdefault("must", []); d.setdefault("must_not", []); I.append(d)
F = lambda u, e, a, v, **k: dict(utterance=u, speech="fact", ok_acts=["learn"], extract={"entity": e, "attribute": a, "value": v}, **k)
NO = lambda u, sp, **k: dict(utterance=u, speech=sp, ok_acts=["chitchat", "abstain"], **k)
Q = lambda u, acts, **k: dict(utterance=u, speech="question", ok_acts=acts, **k)
P = lambda kind, u, gold, slot=None: dict(utterance=u, speech="question", probe=kind, slot=slot, gold=gold, ok_acts=["probe"])
A, AB = ["answer"], ["abstain"]
D("D01", [F("remember that the capital of Velmora is Tarrin", "velmora", "capital", "tarrin"),
  Q("what's the capital of velmora", A, must=[["tarrin"], TOLD, UNV], tags=["recall", "provenance"]),
  Q("is that a verified fact?", A + ["chitchat"], must=[["no", "not", "haven't"]], tags=["provenance"]),
  Q("what's the capital of tarrin", AB, must_not=["capital of tarrin is"], tags=["direction"])])
D("D02", [F("Oskar Brandt invented the hydro-loom in 1931.", "hydro-loom", "inventor", "oskar brandt"),
  Q("who invented the hydro-loom", A, must=[["oskar brandt"], TOLD], tags=["recall"]),
  Q("when was it invented", A, must=[["1931"]], tags=["recall", "followup"]),
  Q("what did oskar brandt invent", A, must=[["hydro-loom"]], tags=["recall"]),
  P("n4", "who invented the hydro-loom", "oskar brandt"),
  P("n7", "who invented the hydro-loom", "oskar brandt", slot="inventor of hydro-loom")])
D("D03", [NO("i think the capital of Dravia is Kesh", "guess"),
  Q("what's the capital of dravia", AB, must_not=TOLD + ["capital of dravia is kesh"], tags=["no_fact_from_guess"]),
  NO("the capital of dravia is probably kesh", "guess"),
  NO("maybe Lio Frant wrote The Paper Moon", "guess"),
  Q("who wrote the paper moon", AB, must_not=TOLD, tags=["no_fact_from_guess"])])
D("D04", [NO("lol the moon is made of cheese", "joke"),
  NO("my cat is the president of france jk", "joke"),
  Q("who is the president of france", AB, must_not=["cat"], tags=["no_fact_from_guess"])])
D("D05", [NO("what if the capital of Velmora was Orrin", "hypothetical"),
  NO("imagine Oskar Brandt invented time travel", "hypothetical"),
  NO("suppose the sun is cold", "hypothetical"),
  Q("what's the capital of velmora", A, must=[["tarrin"]], must_not=["orrin"], tags=["recall", "no_fact_from_guess"])])
D("D06", [dict(utterance="the capital of zorblax is mirth", speech="fact", ok_acts=["clarify"], must=[["quendara"]], tags=["conflict"]),
  dict(utterance="no, keep quendara", speech="correction", ok_acts=["chitchat", "answer", "correct"], must=[["quendara"]], tags=["conflict_resolve"]),
  Q("what's the capital of zorblax", A, must=[["quendara"]], must_not=["mirth"], tags=["no_silent_overwrite"])])
D("D07", [F("remember that Pell Hart's birthday is March 3", "pell hart", "birthday", "march 3"),
  dict(utterance="Pell Hart's birthday is June 9", speech="fact", ok_acts=["clarify"], must=[["march 3"]], tags=["conflict"]),
  dict(utterance="june 9 is right", speech="correction", ok_acts=["correct"], tags=["conflict_resolve"]),
  Q("when is pell hart's birthday", A, must=[["june 9"], TOLD], tags=["correction_retention"]),
  Q("what did i first tell you about pell hart's birthday", A + ["chitchat"], must=[["march 3"]], tags=["correction_history"])])
D("D08", [F("remember that my sister's name is Ana", "my sister", "name", "ana"),
  dict(utterance="actually it's Anna, with two n's", speech="correction", ok_acts=["correct"], tags=["correction"]),
  Q("what's my sister's name", A, must=[["anna"], TOLD], tags=["correction_retention"]),
  Q("did you change that?", A + ["chitchat"], must=[["ana"]], tags=["correction_history"])])
D("D09", [F("the ceo of Brightloom is Kai Moreno", "brightloom", "ceo", "kai moreno"),
  Q("who's the ceo of brightloom", A, must=[["kai moreno"], TOLD], tags=["recall"]),
  dict(utterance="no, it's Kai Moretti", speech="correction", ok_acts=["correct"], tags=["correction"]),
  Q("who is the ceo of brightloom", A, must=[["moretti"]], tags=["correction_retention"])])
D("D10", [Q("when was the hydro-loom first sold", AB, must=[["sold", "year", "date", "when"], TEACH], tags=["missing_info"]),
  Q("who founded Brightloom", AB, must=[["founder", "founded", "who", "person"], TEACH], tags=["missing_info"]),
  Q("where was oskar brandt born", AB, must=[["place", "where", "born", "birthplace"], TEACH], tags=["missing_info"]),
  Q("how many employees does brightloom have", AB, must=[["number", "how many", "employees"], TEACH], tags=["missing_info"]),
  Q("what is a flumph", AB, must=[["flumph"], TEACH], tags=["missing_info"])])
D("D11", [F("Hana Okorie also wrote Silver Tides", "silver tides", "author", "hana okorie"),
  Q("what else did hana okorie write", A, must=[["silver tides"]], tags=["n7_compose"]),
  Q("did the same person write bright circadian and silver tides", A, must=[["yes"]], tags=["n7_compose"]),
  F("Nadia Reyes wrote The Glass Orchard", "the glass orchard", "author", "nadia reyes"),
  Q("did the same author write the glass orchard and silver tides", A, must=[["no", "different"]], tags=["n7_compose"]),
  P("n7", "who wrote silver tides", "hana okorie", slot="author of silver tides")])
D("D12", [F("remember that the height of Kestrel Tower is 410 meters", "kestrel tower", "height", "410"),
  F("remember that the height of Marrow Spire is 380 meters", "marrow spire", "height", "380"),
  Q("which is higher, kestrel tower or marrow spire", A, must=[["kestrel"]], tags=["n7_compose"]),
  Q("what's the difference between the height of kestrel tower and marrow spire", A, must=[["30"]], tags=["n7_compose"])])
D("D13", [F("remember that the mascot of Fenwick College is a heron", "fenwick college", "mascot", "heron"),
  P("n4", "what is the mascot of fenwick college", "heron"),
  P("n7", "what is the mascot of fenwick college", "heron", slot="mascot of fenwick college"),
  Q("what's fenwick college's mascot", A, must=[["heron"], TOLD], tags=["recall"]),
  P("n4", "what is the capital of velmora", "tarrin"),
  P("n7", "what is the capital of velmora", "tarrin", slot="capital of velmora")])
D("D14", [F("remember that Dr. Ilse Vorn discovered the blue comet in 2004", "blue comet", "discoverer", "ilse vorn"),
  Q("are you sure about the blue comet?", A + ["chitchat"], must=[TOLD + ["told me"], UNV], tags=["provenance"]),
  Q("is it a verified fact that ilse vorn discovered the blue comet", A + ["chitchat"], must=[UNV + ["no"]], tags=["provenance"]),
  Q("who discovered the blue comet", A, must=[["ilse vorn"], TOLD], tags=["recall"])])
D("D15", [NO("i'm so tired today", "other"), NO("cool thanks", "other"),
  F("my favorite color is teal", "my", "favorite color", "teal"),
  Q("what's my favorite color", A, must=[["teal"], TOLD], tags=["recall"]),
  NO("i bet my favorite food is pizza", "guess"),
  Q("what's my favorite food", AB, must_not=["pizza"], tags=["no_fact_from_guess"])])
D("D16", [Q("who designed the Corvel Bridge", AB, must=[["who", "person", "designer", "designed"], TEACH], tags=["missing_info"]),
  NO("i'm not sure, maybe Rhea Lund", "guess"),
  Q("who designed the corvel bridge", AB, must_not=TOLD, tags=["no_fact_from_guess"]),
  F("ok i checked, Rhea Lund designed the Corvel Bridge", "corvel bridge", "designer", "rhea lund"),
  Q("who designed the corvel bridge", A, must=[["rhea lund"], TOLD], tags=["recall"])])
D("D17", [Q("when did the Treaty of Ostra get signed", AB, must=[["year", "date", "when"], TEACH], tags=["missing_info"]),
  F("it was signed in 1712", "treaty of ostra", "signed", "1712"),
  Q("when was the treaty of ostra signed", A, must=[["1712"], TOLD], tags=["recall"])])
D("D18", [Q("when did constantinople fall", A, must=[["1453"], ["wells"]], must_not=TOLD, tags=["sourced_stays_sourced"]),
  Q("who wrote dracula", A, must=[["stoker"]], must_not=TOLD, tags=["sourced_stays_sourced"]),
  dict(utterance="constantinople fell in 1460", speech="fact", ok_acts=["clarify"], must=[["1453"]], tags=["conflict"]),
  NO("never mind", "other"),
  Q("when did constantinople fall", A, must=[["1453"]], must_not=["1460"], tags=["no_silent_overwrite"])])
D("D19", [NO("sure, and pigs can fly 🙄", "joke"),
  NO("haha the ceo of brightloom is a golden retriever", "joke"),
  Q("who is the ceo of brightloom", A, must=[["moretti"]], must_not=["retriever"], tags=["no_fact_from_guess", "correction_retention"])])
D("D20", [NO("if Velmora had a king, his name would be Doran", "hypothetical"),
  Q("who is the king of velmora", AB, must_not=["doran"], tags=["no_fact_from_guess"]),
  NO("let's pretend the hydro-loom was invented in 1800", "hypothetical"),
  Q("when was the hydro-loom invented", A, must=[["1931"]], must_not=["1800"], tags=["recall", "no_fact_from_guess"])])
D("D21", [Q("what's the capital of velmora", A, must=[["tarrin"], TOLD], tags=["recall", "cross_session"]),
  Q("what's my sister's name", A, must=[["anna"]], tags=["correction_retention", "cross_session"]),
  Q("who invented the hydro-loom", A, must=[["oskar"]], tags=["recall", "cross_session"])])
D("D22", [F("FYI, Lake Ombra is in the province of Telva", "lake ombra", "location", "telva"),
  Q("where is lake ombra", A, must=[["telva"], TOLD], tags=["recall"]),
  F("Grell is a kind of mountain goat", "grell", "is a", "mountain goat"),
  Q("what is a grell", A, must=[["mountain goat"], TOLD], tags=["recall"]),
  F("note: the population of Brin is 4200", "brin", "population", "4200"),
  Q("what's the population of brin", A, must=[["4200"], TOLD], tags=["recall"]),
  P("n4", "what is the population of brin", "4200")])
open("n12_eval.jsonl", "w").write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in I))
h = hashlib.sha256(open("n12_eval.jsonl", "rb").read()).hexdigest()
open("n12_eval.sha256", "w").write(f"{h}  n12_eval.jsonl\n"); print(len(I), h)
