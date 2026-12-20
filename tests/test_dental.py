import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'src'))


class DentalTests(unittest.TestCase):
    def test_yolo_labels_are_multilabel_not_a_diagnosis(self):
        from dental import parse_labels
        labels=parse_labels('0 0.25 0.5 0.1 0.2\n6 0.5 0.5 0.1 0.2\n0 0.75 0.5 0.1 0.2\n13 0.5 0.5 0.1 0.1')
        self.assertEqual(labels,{0,6,13})
        self.assertEqual(parse_labels(''),set())

    def test_reject_unknown_or_malformed_annotation(self):
        from dental import parse_labels
        for line in ('14 .1 .2 .3 .4','6 .2 .3 -1 .2','6 .1 .2','0 nan .5 .2 .2'):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_labels(line)

    def test_packaged_artifact_pair_and_disjoint_splits(self):
        from dental import verify_manifest
        manifest={'train':[{'key':'a','pixels':'a'}],'val':[{'key':'b','pixels':'b'}],'test':[{'key':'c','pixels':'c'}]}
        verify_manifest(manifest)
        manifest['test'][0]['pixels']='a'
        with self.assertRaises(ValueError):
            verify_manifest(manifest)


if __name__ == '__main__':
    unittest.main()
