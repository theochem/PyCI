# This file is part of PyCI.
#
# PyCI is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your
# option) any later version.
#
# PyCI is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
# for more details.
#
# You should have received a copy of the GNU General Public License
# along with PyCI. If not, see <http://www.gnu.org/licenses/>.

r"""PyCI utility module."""

from itertools import combinations, permutations

import numpy as np
import pyci._pyci as pyci

__all__ = [
    "make_senzero_integrals",
    "reduce_senzero_integrals",
    "spinize_rdms",
    "spinize_rdms_1234",
    "non_redundant_spin_block_12",
    "non_redundant_spin_block_123",
    "non_redundant_spin_block_1234",
    "spin_free_rdms",
    "spin_free_rdms_12",
    "spin_free_rdms_123_new_version",
    "odometer_one_spin",
    "odometer_two_spin",
]


def make_senzero_integrals(one_mo, two_mo):
    r"""
    Return the non-zero chunks for seniority-zero of the full one- and two- particle integrals.

    Parameters
    ----------
    one_mo : numpy.ndarray
        Full one-particle integral array.
    two_mo : numpy.ndarray
        Full two-particle integral array.

    Returns
    -------
    h : numpy.ndarray
        Seniority-zero one-particle integrals.
    v : numpy.ndarray
        Seniority-zero two-particle integrals.
    w : numpy.ndarray
        Seniority-two two-particle integrals.

    """
    h = np.copy(np.diagonal(one_mo))
    v = np.copy(np.diagonal(np.diagonal(two_mo)))
    w = np.copy(np.diagonal(np.diagonal(np.transpose(two_mo, axes=(0, 2, 3, 1)))))
    w *= 2
    w -= np.diagonal(np.diagonal(np.transpose(two_mo, axes=(0, 3, 2, 1))))
    return h, v, w


def reduce_senzero_integrals(h, v, w, nocc):
    r"""
    Reduce the non-zero chunks for seniority-zero of the one- and two- particle integrals.

    Parameters
    ----------
    h : numpy.ndarray
        Seniority-zero one-particle integrals.
    v : numpy.ndarray
        Seniority-zero two-particle integrals.
    w : numpy.ndarray
        Seniority-two two-particle integrals.
    nocc : int
        Number of pair-occupied orbitals.

    Returns
    -------
    rv : numpy.ndarray
        Reduced seniority-zero two-particle integrals.
    rw : numpy.ndarray
        Reduced seniority-two two-particle integrals.

    """
    factor = 2.0 / (nocc * 2 - 1)
    rv = np.diag(h)
    rv *= factor
    rv += v
    rw = np.zeros_like(w)
    for h_row, rw_row, rw_col in zip(h, rw, np.transpose(rw)):
        rw_row += h_row
        rw_col += h_row
    rw *= factor
    rw += w
    return rv, rw

def spinize_rdms(d1, d2):
    r"""
    Convert the DOCI matrices or FullCI RDM spin-blocks to full, generalized RDMs.

    Parameters
    ----------
    d1 : numpy.ndarray
        :math:`D_0` matrix or FullCI 1-RDM spin-blocks.
    d2 : numpy.ndarray
        :math:`D_2` matrix or FullCI 2-RDM spin-blocks.

    Returns
    -------
    rdm1 : numpy.ndarray
        Generalized one-particle RDM.
    rdm2 : numpy.ndarray
        Generalized two-particle RDM.

    """
    nbasis = d1.shape[1]
    nspin = nbasis * 2
    rdm1 = np.zeros((nspin, nspin), dtype=np.double)
    rdm2 = np.zeros((nspin, nspin, nspin, nspin), dtype=np.double)
    aa = rdm1[:nbasis, :nbasis]
    bb = rdm1[nbasis:, nbasis:]
    aaaa = rdm2[:nbasis, :nbasis, :nbasis, :nbasis]
    bbbb = rdm2[nbasis:, nbasis:, nbasis:, nbasis:]
    abab = rdm2[:nbasis, nbasis:, :nbasis, nbasis:]
    baba = rdm2[nbasis:, :nbasis, nbasis:, :nbasis]
    abba = rdm2[:nbasis, nbasis:, nbasis:, :nbasis]
    baab = rdm2[nbasis:, :nbasis, :nbasis, nbasis:]
    if d1.ndim == 2:
        # DOCI matrices
        for p in range(nbasis):
            aa[p, p] = d1[p, p]
            bb[p, p] = d1[p, p]
            for q in range(nbasis):
                abab[p, p, q, q] += d1[p, q]
                baba[p, p, q, q] += d1[p, q]
                aaaa[p, q, p, q] += d2[p, q]
                bbbb[p, q, p, q] += d2[p, q]
                abab[p, q, p, q] += d2[p, q]
                baba[p, q, p, q] += d2[p, q]
        rdm2 -= np.transpose(rdm2, axes=(1, 0, 2, 3))
        rdm2 -= np.transpose(rdm2, axes=(0, 1, 3, 2))
        rdm2 *= 0.5
    else:
        # FullCI RDM spin-blocks
        aa += d1[0]  # +aa
        bb += d1[1]  # +bb
        aaaa += d2[0]  # +aaaa
        bbbb += d2[1]  # +bbbb
        abab += d2[2]  # +abab
        baba += np.swapaxes(np.swapaxes(d2[2], 0, 1), 2, 3)  # +abab
        abba -= np.swapaxes(d2[2], 2, 3)  # -abab
        baab -= np.swapaxes(d2[2], 0, 1)  # -abab
    return rdm1, rdm2


def spinize_rdms_1234(d1, d2, d3, d4, d5, d6, d7, flag='3RDM'):
    r"""
    Convert compact DOCI matrices to full spin-orbital RDMs.

    Parameters
    ----------
    d1 : numpy.ndarray
       math: d_1 = \left<pp|qq\right>
    d2 : numpy.ndarray
       math: d_2 = \left<pq|pq\right>
    d3 : numpy.ndarray
       math: d_3 = \left<pqr|pqr\right>
    d4 : numpy.ndarray
       math: d_4 = \left<pqq|prr\right>
    d5 : numpy.ndarray
       math: d_5 = \left<pqrs|pqrs\right>
    d6 : numpy.ndarray
       math: d_6 = \left<pqrr|pqss\right>
    d7 : numpy.ndarray
       math: d_7[p,q,r,s] = \left<ppqq|rrss\right>
    flag : ('3RDM' | '34RDM'), default='3RDM'
            RDM selection
    Returns
    -------
    rdm1 : numpy.ndarray
        Generalized one-particle RDM.
    rdm2 : numpy.ndarray
        Generalized two-particle RDM.
    rdm3 : numpy.ndarray
        Generalized three-particle RDM.
    rdm4 : numpy.ndarray or None
        Generalized four-particle RDM.
    """
    if flag not in ('3RDM', '34RDM'):
        raise ValueError("flag must be '3RDM' or '34RDM'")
    if flag == '34RDM':
        blocks = non_redundant_spin_block_1234(d1, d2, d3, d4, d5, d6, d7)
    else:
        blocks = non_redundant_spin_block_123(d1, d2, d3, d4)
    rdms = [_assemble_spin_blocks({1: blocks[0]}, full=True)]
    for rank in range(2, 5 if flag == '34RDM' else 4):
        mixed = blocks[rank - 1]
        canonical = {rank: _all_alpha_block(mixed), rank - 1: mixed}
        if rank == 4:
            canonical[2] = blocks[4]
        rdms.append(_assemble_spin_blocks(canonical, full=True))
    if flag == '3RDM':
        rdms.append(None)
    return tuple(rdms)


def _all_alpha_block(mixed):
    """Use the singlet spin identity on an alpha...alpha-beta block."""
    rank = mixed.ndim // 2
    result = mixed.copy()
    for axis in range(rank - 1):
        result -= mixed.swapaxes(axis, rank - 1)
    return result


def _permutation_sign(order):
    """Return the fermionic sign of an axis permutation."""
    return (-1) ** sum(x > y for i, x in enumerate(order) for y in order[i + 1:])


def _assemble_spin_blocks(canonical, full=False):
    """Expand canonical alpha-then-beta blocks, or sum matching spin sectors.
    """
    block = next(iter(canonical.values()))
    rank = block.ndim // 2
    nbasis = block.shape[0]
    result = np.zeros(((2 if full else 1) * nbasis,) * (2 * rank))
    for nalpha in range(rank + 1):
        source = canonical[max(nalpha, rank - nalpha)]
        # Under spin inversion, the source's leading indices become beta.
        leading_spin = 0 if nalpha >= rank - nalpha else 1
        nleading = max(nalpha, rank - nalpha)
        patterns = []
        for positions in combinations(range(rank), nleading):
            spins = tuple(leading_spin if i in positions else 1 - leading_spin
                          for i in range(rank))
            grouped = tuple(i for i in range(rank) if spins[i] == leading_spin)
            grouped += tuple(i for i in range(rank) if spins[i] != leading_spin)
            order = tuple(grouped.index(i) for i in range(rank))
            patterns.append((spins, order, _permutation_sign(order)))
        for bra, left, left_sign in patterns:
            if not full:
                result += source.transpose(left + tuple(rank + i for i in left))
                continue
            for ket, right, right_sign in patterns:
                slices = tuple(slice(spin * nbasis, (spin + 1) * nbasis)
                               for spin in bra + ket)
                view = source.transpose(left + tuple(rank + i for i in right))
                if left_sign == right_sign:
                    result[slices] = view
                else:
                    np.negative(view, out=result[slices])
    return result


def non_redundant_spin_block_12(d1, d2):
    r"""
    Return the independent aa and abab DOCI spin blocks.

    Parameters
    ----------
    d1 : numpy.ndarray
       math: d_1 = \left<pp|qq\right>
    d2 : numpy.ndarray
       math: d_2 = \left<pq|pq\right>
    Returns
    -------
    aa : numpy.ndarray
        all-alpha spin-block of one-particle RDM.
    abab : numpy.ndarray
        Mixed spin-block of two-particle RDM.
    """
    if d1.ndim != 2:
        raise TypeError('wfn must be a DOCI')
    nbasis = d1.shape[1]
    aa =  np.zeros((nbasis, nbasis), dtype=np.double)
    abab = np.zeros((nbasis, nbasis, nbasis, nbasis), dtype=np.double)
    for p in range(nbasis):
        aa[p, p] = d1[p, p]
        for q in range(nbasis):
            abab[p, p, q, q] += d1[p, q]
            abab[p, q, p, q] += d2[p, q]
    abab = 0.5* (abab + np.einsum('pqrs -> rspq',abab))
    return aa, abab

def non_redundant_spin_block_123(d1, d2, d3, d4):
    r"""
    Return the independent aa, abab and aabaab DOCI spin blocks.

    Parameters
    ----------
    d1 : numpy.ndarray
       math: d_1 = \left<pp|qq\right>
    d2 : numpy.ndarray
       math: d_2 = \left<pq|pq\right>
    d3 : numpy.ndarray
       math: d_3 = \left<pqr|pqr\right>
    d4 : numpy.ndarray
       math: d_4 = \left<pqq|prr\right>
    Returns
    -------
    aa : numpy.ndarray
        all-alpha spin-block of one-particle RDM.
    abab : numpy.ndarray
        Mixed spin-block of two-particle RDM.
    aabaab : numpy.ndarray
        Mixed spin-block of three-particle RDM.
    """
    if d1.ndim != 2:
        raise TypeError('wfn must be a DOCI')
    nbasis = d1.shape[1]
    aa =  np.zeros((nbasis, nbasis), dtype=np.double)
    abab = np.zeros((nbasis, nbasis, nbasis, nbasis), dtype=np.double)
    aabaab = np.zeros((nbasis, nbasis, nbasis, nbasis,nbasis,nbasis), dtype=np.double)
    for p in range(nbasis):
        aa[p, p] = d1[p, p]
        for q in range(nbasis):
            abab[p, p, q, q] += d1[p, q]
            abab[p, q, p, q] += d2[p, q]
            aabaab[p, q, q, p, q, q] += d2[p, q] 
            aabaab[q, p, q, q, p, q] += d2[p, q] 
            aabaab[q, q, p, q, q, p] += d2[p, q] 
            for r in range(nbasis):               
                aabaab[p, q, q, p, r, r] += d4[p, q, r]
                aabaab[q, p, q, r, p, r] += d4[p, q, r]
                aabaab[q, q, p, r, r, p] += d4[p, q, r] 
                aabaab[p, q, r, p, q, r] += d3[p, q, r]
    abab = 0.5* (abab + np.einsum('pqrs -> rspq',abab))
    aabaab[...] -= np.einsum('pqrstu -> qprstu', aabaab)
    aabaab[...] -= np.einsum('pqrstu -> pqrtsu', aabaab)
    aabaab *= 0.5
    return aa, abab, aabaab

def non_redundant_spin_block_1234(d1, d2, d3, d4, d5, d6, d7):
    r"""Return DOCI blocks aa, abab, aabaab, aaabaaab and aabbaabb.
    """
    aa, abab, aabaab = non_redundant_spin_block_123(d1, d2, d3, d4)
    nbasis = d1.shape[0]
    aaabaaab = np.zeros((nbasis,) * 8, dtype=np.double)
    aabbaabb = np.zeros_like(aaabaaab)
    for p in range(nbasis):
        for q in range(nbasis):
            aabbaabb[p, q, p, q, p, q, p, q] += d2[p, q] / 2
            for r in range(nbasis):
                aaabaaab[p, q, r, r, p, q, r, r] += d3[p, q, r] / 2
                aabbaabb[p, q, p, r, p, q, p, r] += d3[p, q, r]
                aabbaabb[p, q, p, q, p, r, p, r] += d4[p, q, r]
                for t in range(nbasis):
                    aaabaaab[p, q, r, t, p, q, r, t] += d5[p, q, r, t] / 6
                    aaabaaab[p, q, r, r, p, q, t, t] += d6[p, q, r, t] / 2
                    aabbaabb[p, q, r, t, p, q, r, t] += d5[p, q, r, t] / 4
                    aabbaabb[p, r, q, r, p, t, q, t] += d6[p, q, r, t]
                    aabbaabb[p, q, p, q, r, t, r, t] += d7[p, q, r, t] / 4
    # Unnormalized antisymmetrizers within each same-spin group. Seed factors
    # above remove the multiplicity from equivalent spectator/pair orderings.
    for axes in ((0, 1, 2), (4, 5, 6)):
        seed = aaabaaab.copy()
        aaabaaab.fill(0)
        for perm in permutations(range(3)):
            order = list(range(8))
            for i, axis in enumerate(axes):
                order[axis] = axes[perm[i]]
            if _permutation_sign(perm) == 1:
                aaabaaab += seed.transpose(order)
            else:
                aaabaaab -= seed.transpose(order)
    for first, second in ((0, 1), (2, 3), (4, 5), (6, 7)):
        aabbaabb -= aabbaabb.swapaxes(first, second)
    return aa, abab, aabaab, aaabaaab, aabbaabb


def spin_free_rdms_123_new_version(d1, d2, d3=None, d4=None, flag='12RDM'):
    """Compatibility wrapper returning three entries (third is None for 12RDM)."""
    if flag not in ('12RDM', '3RDM'):
        raise ValueError("flag must be '12RDM' or '3RDM'")
    result = spin_free_rdms(d1, d2, d3, d4, flag=flag)
    return result[:3] if flag == '3RDM' else (*result, None)


def spin_free_rdms(d1, d2=None, d3=None, d4=None, d5=None, d6=None, d7=None,
                   flag='3RDM'):
    r"""Return spin-traced RDMs directly from non-redundant spatial blocks.

    FullCI spin-block inputs retain their two-entry return convention (or one
    entry with '1RDM'). Indices follow the creation-then-annihilation convention.
    """
    if flag not in ('1RDM', '12RDM', '3RDM', '34RDM'):
        raise ValueError("flag must be '1RDM', '12RDM', '3RDM' or '34RDM'")
    if d1.ndim != 2:
        rdm1 = d1[0] + d1[1]
        if flag == '1RDM':
            return (rdm1,)
        if d2 is None:
            raise ValueError('d2 is required')
        return rdm1, d2[0] + d2[1] + d2[2] + d2[2].transpose(1, 0, 3, 2)
    required = {'1RDM': (), '12RDM': (d2,), '3RDM': (d2, d3, d4),
                '34RDM': (d2, d3, d4, d5, d6, d7)}
    if any(matrix is None for matrix in required[flag]):
        raise ValueError('Missing compact matrices required for ' + flag)
    if flag == '1RDM':
        return (2 * np.diag(np.diag(d1)),)
    if flag == '34RDM':
        blocks = non_redundant_spin_block_1234(d1, d2, d3, d4, d5, d6, d7)
    elif flag == '3RDM':
        blocks = non_redundant_spin_block_123(d1, d2, d3, d4)
    else:
        blocks = non_redundant_spin_block_12(d1, d2)
    result = [2 * blocks[0]]
    for rank in range(2, {'12RDM': 3, '3RDM': 4, '34RDM': 5}[flag]):
        mixed = blocks[rank - 1]
        canonical = {rank: _all_alpha_block(mixed), rank - 1: mixed}
        if rank == 4:
            canonical[2] = blocks[4]
        result.append(_assemble_spin_blocks(canonical))
    if flag == '3RDM':
        result.append(None)
    return tuple(result)


def spin_free_rdms_12(d1, d2):
    """Return spin-traced one- and two-particle RDMs without spin expansion."""
    return spin_free_rdms(d1, d2, flag='12RDM')


def odometer_one_spin(wfn, cost, t, qmax):
    r"""
    Iterates over determinants of a one-spin wave function, adding those that satisfy
    the given condition to the wave function in place.

    Parameters
    ----------
    wfn : pyci.wavefunction
        The wave function to be modified.
    cost : np.ndarray
        An array where each element represents the weight or significance of the
        corresponding node in the determinant. These weights are used in evaluating
        whether a determinant satisfies a condition based on its total weighted sum.
    t : float
        A scaling factor for the last node's weight in the condition check, adjusting
        the influence of the last particle's node weight on the overall determinant evaluation.
    qmax : float
        Cost of the most important neglected determinant.

    """
    old = np.arange(wfn.nocc_up, dtype=pyci.c_long)
    new = np.copy(old)
    # Index of last particle
    j = wfn.nocc_up - 1
    # Select determinants
    while True:
        if new[-1] < wfn.nbasis and (np.sum(cost[new]) + t * cost[new[-1]]) < qmax:
            # Accept determinant and go back to last particle
            wfn.add_occs(new)
            j = wfn.nocc_up - 1
        else:
            # Reject determinant and cycle j
            new[:] = old
            j -= 1
        # Check termination condition
        if j < 0:
            break
        # Generate next determinant
        old[:] = new
        new[j:] = np.arange(new[j] + 1, new[j] + wfn.nocc_up - j + 1)


def odometer_two_spin(wfn, cost, t, qmax):
    r"""
    Processes a two-spin wave function, applying the odometer algorithm to both up-spin
    and down-spin components and combining the accepted determinants into the wave function.

    Parameters
    ----------
    wfn : pyci.wavefunction
        The wave function to be modified.
    cost : np.ndarray
        An array where each element represents the weight or significance of the
        corresponding node in the determinant. These weights are used in evaluating
        whether a determinant satisfies a condition based on its total weighted sum.
    t : float
        A scaling factor for the last node's weight in the condition check, adjusting
        the influence of the last particle's node weight on the overall determinant evaluation.
    qmax : float
        Cost of the most important neglected determinant.

    """

    wfn_up = pyci.doci_wfn(wfn.nbasis, wfn.nocc_up, wfn.nocc_up)
    odometer_one_spin(wfn_up, cost, t, qmax)
    if not len(wfn_up):
        return
    if wfn.nocc_dn:
        wfn_dn = pyci.doci_wfn(wfn.nbasis, wfn.nocc_dn, wfn.nocc_dn)
        odometer_one_spin(wfn_dn, cost, t, qmax)
        if not len(wfn_dn):
            return
        for i in range(len(wfn_up)):
            det_up = wfn_up[i]
            for j in range(len(wfn_dn)):
                wfn.add_det(np.vstack((det_up, wfn_dn[j])))
    else:
        det_dn = np.zeros_like(wfn_up[0])
        for i in range(len(wfn_up)):
            wfn.add_det(np.vstack((wfn_up[i], det_dn)))
