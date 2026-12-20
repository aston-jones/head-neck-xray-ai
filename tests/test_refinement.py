import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

class RefinementTests(unittest.TestCase):
    def test_mirror_matching_fuses_one_box_without_crossing_classes(self):
        from refinement import fuse_views
        source=[(0,.8,[.1,.2,.3,.5]),(1,.9,[.1,.2,.3,.5])]
        other=[(0,.6,[.68,.2,.88,.5])]
        result=fuse_views(source,other)
        self.assertEqual(len(result),2)
        cls,score,box=next(v for v in result if v[0]==0)
        self.assertAlmostEqual(score,.7)
        self.assertTrue(.1<box[0]<.13)
        self.assertEqual(next(v for v in result if v[0]==1)[2],source[1][2])

    def test_distribution_free_threshold_uses_actual_observed_scores(self):
        from refinement import bone_thresholds
        result=bone_thresholds([0,0,0,1,1,1],[.1,.25,.35,.3,.6,.7])
        self.assertEqual(result['Balanced review'],.3)
        self.assertGreaterEqual(result['Balanced review'],result['Sensitivity first'])

if __name__=='__main__': unittest.main()
