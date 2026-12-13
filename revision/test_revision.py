import json
from pathlib import Path
import unittest

from benchmarks import extract, planning, score
from latent_analysis import exact_mcnemar, holm, mixed_policy, result
from native_latent import row_arc

class RevisionTests(unittest.TestCase):
    def test_numeric_and_fraction_parsers(self):
        self.assertEqual(extract("steps 7 and 4\nFinal answer: 1,200", "gsm8k"), "1.2E+3")
        self.assertEqual(extract(r"Final answer: \boxed{\frac{1}{2}}", "math500"), "0.5")

    def test_arc_remaps_numeric_labels(self):
        raw={"id":"x","question":"Which?","answerKey":"2","choices":{"label":["1","2"],"text":["a","b"]}}
        result=row_arc(raw,"test")
        self.assertEqual(result["gold"],"B")
        self.assertEqual(result["labels"],["A","B"])

    def test_exact_and_holm(self):
        self.assertEqual(exact_mcnemar([1,1,1,1,1]),.0625)
        self.assertEqual(exact_mcnemar([1,-1,0]),1.)
        self.assertEqual(holm([.01,.2,.02]),[.03,.2,.04])

    def test_mixture_matches_validation_budget(self):
        t=[dict(answer="A",features=[.5]*7,cumulative_ms=j,readout_tokens=4) for j in range(6)]
        r=[dict(trajectory=t,gold="A")]
        lo,hi,w=mixed_policy([], [("fixed",0,"full"),("fixed",5,"full")],r,2)
        self.assertAlmostEqual((1-w)*result(r[0],lo[3])[1]+w*result(r[0],hi[3])[1],2.)

    def test_planning_invalid_steps_are_rejected(self):
        example=planning(1)[0]
        self.assertFalse(score(example,"Final answer: A -> A -> H")[1])

    def test_archived_qwen_prompts_and_gold(self):
        root=Path(__file__).resolve().parent
        names={"train":"arc-train-complete.json","test":"arc-test-response.json"}
        expected={}
        for split,file in names.items():
            for raw in json.loads((root/"data"/file).read_text(encoding="utf-8"))["rows"]:
                row=row_arc(raw,split)
                expected[split,row["id"]]=row
        rows=[json.loads(x) for x in (root/"qwen-latent-main.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows),200)
        for row in rows:
            origin=expected[row["split"],row["id"]]
            for key in ("gold","labels","question"):
                self.assertEqual(origin[key],row[key])

if __name__=="__main__":unittest.main()

