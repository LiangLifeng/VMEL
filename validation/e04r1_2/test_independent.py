"""Numerical and failure-path controls for R1.2."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from context import CONFIG, sha256, write_json
from field import grid_index
from identity_audit import identity_split, verify_split
from null_ensemble import estimate_null, role_config
from project_holdout import evaluation_scopes, null_summary, region_scope_rows
from train_space import freeze_pca, region_matching
from run_loco import pilot_reference_dirs, validate_owner_review


class IndependentLandscapeTests(unittest.TestCase):
    def test_transitive_subject_biosample_and_exact_linkage(self):
        cohorts=np.array(["target","A","B","C","C","D","D","target"])
        rows=[{"subject":s,"biosample":b} for s,b in (
            ("patient","first"),("patient","second"),("","second"),("unknown",""),("NA",""),
            ("","Z"),("","Z"),("","target-only"))]
        exact=np.array([1,2,3,1,4,5,6,1])
        split, group,_=identity_split(cohorts,rows,exact,"target")
        a,b=split["records"]
        np.testing.assert_array_equal(a,[3,4,5,6])
        self.assertEqual(verify_split(a,b,rows,group,exact,False)["shared_composition_count"],1)
        c,d=split["exact_unique"]
        np.testing.assert_array_equal(c,[4,5,6])
        np.testing.assert_array_equal(d,[0])
        self.assertEqual(verify_split(c,d,rows,group,exact,True)["shared_composition_count"],0)

    def test_subject_missingness_and_verified_components_are_distinct(self):
        rows=[dict(subject="",biosample="B1"),dict(subject="",biosample="B1"),dict(subject="NA",biosample="")]
        selection=evaluation_scopes(rows,np.array([1,1,2]),np.array([8,9,9]),np.array([True,True,False]))
        np.testing.assert_array_equal(selection["known_identity_components"],[0])
        np.testing.assert_array_equal(selection["unknown_both_records"],[2])
        self.assertEqual(len(selection["known_subject_one_visit"]),0)

    def test_training_only_axes_and_frozen_overflow(self):
        x=csr_matrix([[.4,.3,.2,.1],[.4,.2,.1,.3],[.3,.1,.3,.3],[.2,.3,.1,.4],[.2,.3,.3,.2]])
        trained,coords,_,_,error=freeze_pca(x,42)
        self.assertLess(error,3e-12)
        self.assertFalse((grid_index(coords,trained.bounds,18)==18**3).any())
        test=csr_matrix([[1.,0.,0.,0.]])
        self.assertEqual(grid_index(trained.project(test),trained.bounds,18)[0],18**3)
        copy,_,_,_,_=freeze_pca(x,42)
        np.testing.assert_array_equal(trained.basis,copy.basis)

    def test_empty_region_and_zero_scope_null(self):
        counts=null_summary(0,0,np.array([0,0]))
        self.assertIsNone(counts["observed_fraction"])
        self.assertIsNone(counts["delta_pp"])
        rows=region_scope_rows(["OTHER","E01","OUTSIDE"],np.array([0,1,2]),np.array([0,2]),
                               None,{"all":np.arange(2),"unknown":np.array([],dtype=int)})
        e=next(r for r in rows if r["train_region"]=="E01" and r["scope"]=="all")
        self.assertEqual(e["observed_count"],0)
        self.assertEqual(e["status"],"strict_test_null_not_estimable")
        self.assertTrue(all(r["delta_pp"] is None for r in rows))

    def test_region_matches_preserve_ambiguity_and_unmatched(self):
        train=np.array([[.87,.13],[.82,.18],[.9,.1],[0,0.]])
        g=np.array([[.85,.15],[.1,.9],[.8,.2]])
        summary,_=region_matching(["E01","E02","D01","D02"],train,np.array([12,30,5,0]),
                                  ["E01","E02","D01"],g,np.array([8,10,12]),.20)
        self.assertEqual([r["matching_status"] for r in summary],["ambiguous","unmatched","matched"])
        self.assertEqual(summary[0]["train_candidates"],"E01,E02")

    def test_secondary_review_binds_formal_primary_digest_and_cohort(self):
        with TemporaryDirectory() as name:
            root=Path(name)
            approval=root/"owner.json"
            formal=root/"primary.json"
            with self.assertRaisesRegex(ValueError,"requires the owner approval"):
                validate_owner_review("PRJEB74625",approval,formal)
            write_json(formal,dict(source_commit="A",cohort=CONFIG["primary_cohort"],pilot=False,
                                   strict_main_ready=True,status="verification_pass",
                                   retained_draw_target=CONFIG["n2b_full"],files={}))
            write_json(approval,dict(owner_disposition="accepted_primary_result_and_authorized_secondary_folds",
                                      authorized_cohorts=["PRJEB74625"],primary_cohort=CONFIG["primary_cohort"],
                                      primary_source_commit="A",primary_review_sha256=sha256(formal)))
            proof=validate_owner_review("PRJEB74625",approval,formal)
            self.assertEqual(proof["primary_source_commit"],"A")
            with self.assertRaisesRegex(ValueError,"does not authorize"):
                validate_owner_review("PRJEB37731",approval,formal)
            formal.write_text(formal.read_text()+"\n")
            with self.assertRaisesRegex(ValueError,"does not authorize"):
                validate_owner_review("PRJEB74625",approval,formal)

    def test_pilot_freeze_and_holdout_can_use_independent_named_directories(self):
        with TemporaryDirectory() as name:
            root=Path(name)
            freeze, projection=root/"train axes",root/"another"/"projected"
            freeze.mkdir()
            projection.mkdir(parents=True)
            common=dict(cohort=CONFIG["primary_cohort"],source_commit="A",files={},retained_draw_target=20)
            write_json(freeze/"freeze_manifest.json",common)
            actual=projection/"pilot evaluation.json"
            write_json(actual,dict(common,freeze_manifest_sha256=sha256(freeze/"freeze_manifest.json")))
            self.assertEqual(pilot_reference_dirs(actual,freeze),(freeze,projection))
            write_json(freeze/"freeze_manifest.json",dict(common,source_commit="other"))
            with self.assertRaisesRegex(ValueError,"do not correspond"):
                pilot_reference_dirs(actual,freeze)

    def test_failed_warmup_does_not_draw_or_supply_expectations(self):
        def forbidden(*args):
            self.fail("invalid warmup cannot produce a retained draw")
        fake=([],None,[dict(record="gate",status="insufficient_mixing_or_constraint_failure")],[],False)
        with TemporaryDirectory() as tmp, patch("null_ensemble.load_kernel",return_value=None), \
             patch("null_ensemble.chain_ensemble",return_value=fake):
            x=csr_matrix([[.4,.6],[.5,.5]])
            result=estimate_null(x,np.array(["C","C"]),(0,1,[1]),CONFIG["primary_cohort"],
                                 "records","test",20,Path(tmp)/"failed",forbidden)
            self.assertFalse(result["available"])
            self.assertEqual(result["used_draws"],0)
            self.assertEqual(result["valid_draws"],0)
        self.assertNotEqual(role_config("A","records","train")["seed"],role_config("A","records","test")["seed"])


if __name__=="__main__":
    unittest.main()
