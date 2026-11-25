import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from batch_two_person import fit_rigid, job_name, longest_missing, write_json, summarize


class BatchTests(unittest.TestCase):
    def test_same_basename_different_folders(self):
        self.assertNotEqual(job_name("a/clip.mp4"),job_name("b/clip.mp4"))
        self.assertEqual(job_name("a/clip.mp4"),job_name("a/clip.mp4"))

    def test_missing_counts_include_clip_edges(self):
        self.assertEqual(longest_missing([3,4,8],12),3)
        self.assertEqual(longest_missing([],12),12)
        self.assertEqual(longest_missing(range(12),12),0)

    def test_rigid_alignment_preserves_scale_and_recovers_pose(self):
        x=np.random.default_rng(0).normal(size=(100,3))
        r=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        t=np.array([2.,3.,4.]);y=x@r+t
        fitted,translation=fit_rigid(x,y)
        np.testing.assert_allclose(x@fitted+translation,y,atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(fitted),1.)

    def test_alignment_never_introduces_reflection(self):
        x=np.random.default_rng(1).normal(size=(100,3));y=x*np.array([-1.,1.,1.])
        r,_=fit_rigid(x,y)
        self.assertAlmostEqual(np.linalg.det(r),1.)

    def test_failure_does_not_disappear_from_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rows=[{"video":"good.mp4","job":"good","status":"success","A_coverage":.8,"B_coverage":.9},
                  {"video":"bad.mp4","job":"bad","status":"failed","failed_stage":"track","error":"one track"}]
            summarize(root,rows)
            self.assertEqual(len(json.loads((root/"summary.json").read_text())),2)
            self.assertIn("bad.mp4",(root/"summary.csv").read_text(encoding="utf-8-sig"))
            self.assertIn("1/2",(root/"README_results.md").read_text())


if __name__=="__main__":
    unittest.main()
