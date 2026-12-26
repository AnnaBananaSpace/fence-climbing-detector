"""Run with python tests/test_quality.py. No model weights are required."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py_scripts"))
from quality import combined, match, measure, sweep


class QualityTests(unittest.TestCase):
    def test_one_target_cannot_be_counted_twice(self):
        row = dict(gt=[[0,0,10,10,0]], boxes=[[1,1,10,10,.6,0], [0,0,10,10,.8,0]])
        correct, extra, missed = match(row, .4)
        self.assertEqual((len(correct),len(extra),len(missed)),(1,1,0))
        self.assertEqual(correct[0][4], .8)
        self.assertEqual(measure([row], .6)["fp"], 0)

    def test_wrong_class_and_poor_overlap(self):
        row = dict(gt=[[0,0,10,10,0]], boxes=[[0,0,10,10,.9,1], [0,0,4,4,.7,0]])
        stats = measure([row], .5)
        self.assertEqual([stats[k] for k in ("tp","fp","fn")],[0,2,1])

    def test_background_and_missed(self):
        rows = [dict(gt=[],boxes=[[1,1,8,8,.7,0]]),dict(gt=[[0,0,9,9,0]],boxes=[])]
        stats = sweep(rows)
        self.assertEqual(len(stats),19)
        self.assertEqual([stats[7][k] for k in ("tp","fp","fn","f1")],[0,1,1,0])
        self.assertEqual(stats[-1]["fp"],0)

    def test_mirror(self):
        self.assertEqual(combined([],[],100),[])
        self.assertEqual(combined([[0,1,10,20,.6,0]],[[90,1,100,20,.8,0],
            [90,1,100,20,.7,1]],100),[[0,1,10,20,.8,0],[0,1,10,20,.7,1]])


if __name__ == "__main__":
    unittest.main()
