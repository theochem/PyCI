"""Test fill_wavefunction."""

import pytest

from scipy.special import comb

import pyci

from pyci.fanci.fanci import fill_wavefunction


@pytest.mark.parametrize("nbasis, nocc_up, nocc_dn", [(4, 2, 2), (4, 2, 1), (5, 2, 2), (6, 3, 3)])
def test_fill_wavefunction_seniority_fullci(nbasis, nocc_up, nocc_dn):
    # Filling by seniority must be able to reach every FullCI determinant
    ndet = comb(nbasis, nocc_up, exact=True) * comb(nbasis, nocc_dn, exact=True)
    wfn = fill_wavefunction(pyci.fullci_wfn(nbasis, nocc_up, nocc_dn), ndet, "seniority")
    assert len(wfn) == ndet
    # The P space is filled in increasing seniority order
    seniorities = [bin(int(det[0, 0]) ^ int(det[1, 0])).count("1") for det in wfn.to_det_array()]
    assert seniorities == sorted(seniorities)
