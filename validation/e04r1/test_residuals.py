"""Small controls for signed bins, adjacency, and additive composition attribution."""

import unittest
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from audit import primary_band_flux
from field import CompositionMass, connected_regions, contrast, count_cells, grid_index, project_counts, signed_support
from summaries import aggregate_regions


class ResidualChecks(unittest.TestCase):
    def test_grid_includes_right_edge_and_explicit_overflow(self):
        bounds = np.array([[0., 0., 0.], [1., 1., 1.]])
        coordinates = np.array([[0.,0.,0.], [.5,.2,.25], [1.,1.,1.], [1.01,0.,0.]])
        indexes = grid_index(coordinates,bounds,2)
        np.testing.assert_array_equal(indexes,[0,4,7,8])
        self.assertEqual(count_cells(indexes,2).sum(),4)
        self.assertEqual(project_counts(count_cells(indexes,2),2,(0,2)).sum(),3)

    def test_regions_have_same_sign_face_connectivity(self):
        signed = np.array([1,1,0,-1,0,0,1,-1,0])
        differences = np.array([3.,2.,0.,-4.,0.,0.,1.,-2.,0.])
        regions,labels = connected_regions(signed,differences,2)
        self.assertEqual([list(r["cells"]) for r in regions],[[0,1],[6],[3,7]])
        self.assertEqual([r["region"] for r in regions],["E01","E02","D01"])
        self.assertEqual(labels[-1],4)

    def test_balanced_control_and_planted_difference(self):
        baseline = np.array([20,20,0,0,0,0,0,0,0])
        null = np.tile(baseline,(4,1))
        mean,lower,upper,delta = contrast(baseline,null,40,(.025,.975))
        np.testing.assert_equal(delta,0.)
        np.testing.assert_equal(signed_support(baseline,mean,lower,upper,10),0)
        planted = np.array([30,10,0,0,0,0,0,0,0])
        mean,lower,upper,delta = contrast(planted,null,40,(.025,.975))
        np.testing.assert_equal(delta[:2],[25.,-25.])
        np.testing.assert_equal(signed_support(planted,mean,lower,upper,10)[:2],[1,-1])

    def test_species_attributions_add_up_when_observed_region_is_empty(self):
        positions = np.array([0,0])
        null_positions = np.array([0,3])
        x = csr_matrix([[.8,.1,.1],[.2,.7,.1]])
        y = csr_matrix([[.6,.1,.3],[.4,.6,0.]])
        a,b = CompositionMass(2,3),CompositionMass(2,3)
        a.add(x,positions)
        b.add(y,null_positions)
        observed = count_cells(positions,2)
        null = count_cells(null_positions,2)[None,:]
        a.verify(observed)
        b.verify(null[0])
        mean,lo,hi,difference = contrast(observed,null,2,(.025,.975))
        sign = signed_support(observed,mean,lo,hi,1)
        zones,labels = connected_regions(sign,difference,2)
        _,rows,by_species = aggregate_regions(zones,labels,observed,null,difference,
                                              np.array([[0.,0.,0.],[1.,1.,1.]]),2,2,a,b,
                                              np.array(["Lc","Li","G"]),(0,1,[2]),(.025,.975))
        negative = next(row for row in rows if row["region"]=="D01")
        self.assertEqual(negative["composition_status"],"observed_empty")
        self.assertEqual(negative["delta_pp"],-50.)
        parts = [row["delta_mass_pp"] for row in by_species if row["region"]=="D01"]
        self.assertAlmostEqual(sum(parts),-50.)

    def test_middle_flux_uses_pair_specific_denominator(self):
        focal = np.array([[.5,.5,0],[.8,.2,0],[.2,.8,0],[.6,0,.4],[0,.5,.5]])
        points = np.array([0,1,1,2,3])
        flux = primary_band_flux(focal,points,2,.8)
        np.testing.assert_allclose(flux.sum(axis=1),[2/3,.5,.5])
        np.testing.assert_allclose(flux[0,:3],[1/3,1/3,0.])
        self.assertIsNone(primary_band_flux(np.array([[1.,0.,0.]]),np.array([0]),2,.8))


if __name__ == "__main__":
    unittest.main(verbosity=2)
