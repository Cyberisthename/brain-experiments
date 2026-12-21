import os, sys, tempfile, unittest
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from n12.live import JarvisN12
from n12.acts import classify
J = JarvisN12(shadow_n11=False, store_path=tempfile.mktemp(suffix=".jsonl"))

class T(unittest.TestCase):
    def test_classifier_rejects(self):
        for s, lab in [("maybe the king of Lom is Ved", "guess"), ("haha the king of Lom is a frog", "joke"), ("what if the king of Lom was Ved", "hypothetical")]:
            self.assertEqual(classify(s, True), lab)
        J.new_session(); n = len(J.store.recs)
        for s in ["i think the king of Lom is Ved", "lol the king of Lom is a frog jk", "imagine the king of Lom is Ved"]:
            J.chat(s)
        self.assertEqual(len(J.store.recs), n)
    def test_provenance_never_verified(self):
        J.new_session(); J.chat("remember that the river of Ulm is the Tav")
        self.assertTrue(all(r["provenance"] == "user_taught" and r["verified"] is False for r in J.store.recs.values()))
        self.assertIn("haven't checked", J.chat("what is the river of ulm").response)
    def test_conflict_clarify_and_correction(self):
        J.new_session(); J.chat("remember that the mayor of Dosk is Ivo")
        t = J.chat("the mayor of Dosk is Ula"); self.assertEqual(t.act, "clarify")
        J.chat("Ula is right"); r = J.store.find("dosk", "mayor")
        self.assertEqual(r["value"], "Ula"); self.assertEqual(r["history"][0]["value"], "Ivo")
    def test_sourced_not_overwritten(self):
        J.new_session(); self.assertEqual(J.chat("the capital of zorblax is Pim").act, "clarify"); J.chat("never mind")
        self.assertIn("Quendara", J.chat("what is the capital of zorblax").response)
    def test_visible_to_n4_n7_immediately(self):
        J.new_session(); J.chat("remember that the anthem of Velk is Morning Bell")
        o, _ = J.n4.ask("what is the anthem of velk"); self.assertIn("morning bell", str(o.get("answer")).lower())
        o, _ = J.n7.answer({"text": "anthem of velk", "task": "direct", "slot": "anthem of velk"}); self.assertIn("morning bell", str(o.get("answer")).lower())
        self.assertTrue(any(f["card"].startswith("n12:") for f in J.n8.facts))
    def test_n12_crash_does_not_kill_chat(self):
        J.new_session(); orig = J._n12_turn
        J._n12_turn = lambda turn: 1 / 0
        try:
            t = J.chat("who wrote dracula")
        finally:
            J._n12_turn = orig
        self.assertIn("Stoker", t.response)
    def test_missing_info_names_gap(self):
        J.new_session(); r = J.chat("when was the Velk bridge built").response.lower()
        self.assertTrue("year" in r or "date" in r); self.assertIn("tell me", r)

if __name__ == "__main__":
    unittest.main()
