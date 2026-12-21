"""NEURON-12 taught-knowledge store. JSONL, append-only event log + materialized records.
Every record: provenance=user_taught, verified=False (never auto-promoted). Corrections keep history."""
import json, os, re, time, uuid
from pathlib import Path
from .extract import extract, render

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "store" / "taught_facts.jsonl"
J2_LEARNED = Path("/workspace/jarvis/jarvis2_conversation/knowledge/learned_facts.jsonl")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class Store:
    def __init__(self, path=None, migrate_j2=True):
        self.path = Path(path or os.environ.get("N12_STORE") or DEFAULT)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.recs = {}
        if self.path.exists():
            for l in self.path.read_text().splitlines():
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                self.recs[r["id"]] = r          # last write wins (event log of full snapshots)
        if migrate_j2 and J2_LEARNED.exists() and path is None and not os.environ.get("N12_STORE"):
            self._migrate()

    def _write(self, r):
        self.recs[r["id"]] = r
        with open(self.path, "a") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _migrate(self):
        done = {r.get("migrated_from") for r in self.recs.values()}
        for l in J2_LEARNED.read_text().splitlines():
            try:
                j = json.loads(l)
            except Exception:
                continue
            if j.get("id") in done:
                continue
            ex = extract(j.get("statement", ""), None)
            if ex:
                for e in ex:
                    self.add(e, raw=j.get("statement"), session=j.get("session"), origin="migrated_from_jarvis2_learner", migrated_from=j["id"])
            else:
                self.add({"entity": (j.get("subject") or "").lower(), "attribute": j.get("relation") or "fact", "value": str(j.get("value")),
                          "statement": j.get("statement")}, raw=j.get("statement"), session=j.get("session"), origin="migrated_from_jarvis2_learner",
                         migrated_from=j["id"])

    def active(self):
        return [r for r in self.recs.values() if r["status"] == "active"]

    def add(self, ex, raw, session, origin="user_statement", migrated_from=None, note=None):
        r = {"id": uuid.uuid4().hex[:10], "entity": ex["entity"], "entity_display": ex.get("entity_display") or ex["entity"],
             "attribute": ex["attribute"], "value": ex["value"], "statement": ex.get("statement") or render(ex), "raw": raw,
             "provenance": "user_taught", "verified": False, "origin": origin, "status": "active", "session": session,
             "ts": now(), "history": [], "note": note}
        if migrated_from:
            r["migrated_from"] = migrated_from
        self._write(r)
        return r

    def correct(self, rid, new_value, raw, session, kind="user_correction"):
        r = dict(self.recs[rid])
        r["history"] = list(r.get("history") or []) + [{"value": r["value"], "statement": r["statement"], "ts": r["ts"], "replaced_by": new_value,
                                                         "change": kind, "change_ts": now(), "raw": raw}]
        r["value"] = new_value
        r["statement"] = render(r)
        r["ts"] = now(); r["session"] = session; r["provenance"] = "user_taught"; r["verified"] = False
        r["corrected"] = True
        self._write(r)
        return r

    def find(self, entity, attribute):
        e = entity.lower().strip()
        c = [r for r in self.active() if r["attribute"] == attribute and (r["entity"] == e or r["entity"].removeprefix("the ") == e.removeprefix("the "))]
        return sorted(c, key=lambda r: r["ts"])[-1] if c else None

    def find_value(self, attribute, value):
        v = value.lower().strip()
        return [r for r in self.active() if r["attribute"] == attribute and (r["value"].lower() == v or v in r["value"].lower().split(" ", 1)[-1] or r["value"].lower().endswith(v))]

    def about(self, entity):
        e = entity.lower().strip()
        return [r for r in self.active() if r["entity"] == e]
