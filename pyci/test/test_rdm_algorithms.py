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

import numpy as np
import numpy.testing as npt

from pyci.rdm.algorithms import Dykstra, Neumann, Halpern


def project_psd(matrix):
    """Project a symmetric matrix onto the positive semidefinite cone."""
    eigvals, eigvecs = np.linalg.eigh(matrix)
    return (eigvecs * np.clip(eigvals, 0, None)) @ eigvecs.T


def project_trace_one(matrix):
    """Project a matrix onto the matrices with trace 1."""
    shift = (1 - np.trace(matrix)) / matrix.shape[0]
    return matrix + shift * np.eye(matrix.shape[0])


# fixed rotation, so the matrices are not diagonal
ROTATION = np.linalg.qr(np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]]))[0]
# symmetric, trace 1.5, one negative eigenvalue
GUESS = ROTATION @ np.diag([1.2, 0.6, -0.3]) @ ROTATION.T
# closest matrix with trace 1 that is positive semidefinite (eigenvalues projected on the simplex)
CLOSEST = ROTATION @ np.diag([0.8, 0.2, 0.0]) @ ROTATION.T
CONSTRAINTS = [project_psd, project_trace_one]


def test_dykstra_finds_closest_matrix():
    result = Dykstra(GUESS, CONSTRAINTS, max_iterations=1000, eps=1e-12).optimize()
    npt.assert_allclose(result, CLOSEST, atol=1e-6)


def test_neumann_satisfies_constraints():
    result = Neumann(GUESS, CONSTRAINTS, max_iterations=1000, eps=1e-12).optimize()
    assert np.linalg.eigvalsh(result).min() > -1e-6
    npt.assert_allclose(np.trace(result), 1.0, atol=1e-6)


def test_halpern_approaches_closest_matrix():
    result = Halpern(GUESS, CONSTRAINTS, max_iterations=1000, eps=1e-12).optimize()
    npt.assert_allclose(result, CLOSEST, atol=1e-2)
