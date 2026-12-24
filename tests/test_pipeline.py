import unittest
import numpy as np
import pandas as pd
from numpy_train import auc, Binner, ensure_submission, stratified_folds, stratified_holdout, target_values


class PipelineTests(unittest.TestCase):
    def test_auc_perfect_reversed_and_tied(self):
        self.assertAlmostEqual(auc([0, 1], [.1, .9]), 1)
        self.assertAlmostEqual(auc([0, 1], [.9, .1]), 0)
        self.assertAlmostEqual(auc([0, 1], [.5, .5]), .5)
        self.assertAlmostEqual(auc([0, 1, 0, 1], [.2, .5, .5, .9]), .875)

    def test_target_mapping(self):
        np.testing.assert_array_equal(target_values(pd.Series([False, True])), [0, 1])
        np.testing.assert_array_equal(target_values(pd.Series(["satisfied", "neutral or dissatisfied"])), [1, 0])

    def test_splits_stratified_and_disjoint(self):
        y = np.array([0]*70 + [1]*30)
        a, b = stratified_holdout(y, .2, 42)
        self.assertEqual(len(set(a)&set(b)),0)
        self.assertEqual(len(a)+len(b),100)
        self.assertEqual(y[b].sum(),6)
        folds = stratified_folds(y, 3, 43)
        self.assertEqual(len(np.unique(np.concatenate(folds))),100)
        self.assertTrue(all(y[f].sum()==10 for f in folds))

    def test_binner_does_not_use_validation_values(self):
        x = pd.DataFrame({"a":[1,2,3,100,np.nan],"b":["x","y","x","new","y"]})
        b = Binner().fit(x,np.array([0,1,2]))
        z,n,bins = b.transform(x)
        self.assertEqual(z[0,4],0)
        self.assertNotIn("b=new",n)
        self.assertEqual(z[1:,3].sum(),0)
        self.assertEqual(z[0,2],z[0,3])

    def test_submission_preserves_sample_order(self):
        test = pd.DataFrame({"id":[3,1,2]})
        sample = pd.DataFrame({"id":[1,2,3],"satisfaction":[0.,0.,0.]})
        result = ensure_submission(sample,test,np.array([.1,.2,.3]))
        np.testing.assert_allclose(result.satisfaction,[.2,.3,.1])
        with self.assertRaises(ValueError):
            ensure_submission(sample,test,np.array([.1,1.2,.3]))


if __name__ == "__main__":
    unittest.main()
