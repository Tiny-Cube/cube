"""Zero-field stationary transport of a periodic, possibly nonreversible Marcus graph."""
import numpy as np


def stationary_response(sites, edges, rows, kt, rank, *, diffusion=True):
    """Differentiate stationary drift with respect to field at fixed J and lambda.

    Q chi = v - b, b_i = sum_j k_ij d_ij. Differentiating pi Q = 0 gives
    dv/dF = sum pi_i (dk_ij/dF) (d_ij + chi_j - chi_i).
    The returned mobility includes the carrier sign (electron drift is against F).
    """
    from scipy.sparse import coo_matrix, diags, eye
    from scipy.sparse.linalg import splu

    source = np.array([e.source for e in edges], dtype=int)
    target = np.array([e.target for e in edges], dtype=int)
    rate = np.array([e.rate for e in edges], dtype=float)
    displacement = np.array([e.displacement for e in edges], dtype=float).reshape(-1, 3)
    local_drift = np.zeros((sites, 3))
    np.add.at(local_drift, source, rate[:, None] * displacement)
    pi = np.ones(sites)
    chi = np.zeros_like(local_drift)
    if sites > 1:
        # Self-image hops move the carrier but cancel from the site generator.
        moving = source != target
        hops = coo_matrix((rate[moving], (source[moving], target[moving])), shape=(sites, sites)).tocsr()
        escape = np.asarray(hops.sum(axis=1)).ravel()
        if np.any(escape <= 0):
            raise ValueError('stationary response requires a connected positive-rate graph')
        transition = diags(1 / escape) @ hops
        laplacian = (eye(sites) - transition).tocsc()
        anchor = int(np.argmax(np.asarray(transition.sum(axis=0)).ravel()))
        free = np.arange(sites) != anchor
        factor = splu(laplacian[free][:, free])
        flux = np.ones(sites)
        flux[free] = factor.solve(-laplacian[anchor, free].toarray().ravel(), trans='T')
        if not np.isfinite(flux).all() or np.any(flux <= 0):
            raise ValueError('stationary solve lost positive weights; rate network is numerically ill-conditioned')
        incoming = transition.T @ flux
        if np.max(np.abs(incoming - flux) / flux) > 1e-8:
            raise ValueError('stationary jump flux does not balance at every site')
        log_pi = np.log(flux) - np.log(escape)
        pi = np.exp(log_pi - log_pi.max())
        pi /= pi.sum()
        if np.any(pi == 0):
            raise ValueError('stationary probabilities underflow in double precision')
    drift = pi @ local_drift
    mobility = np.zeros((3, 3))
    tensor = np.zeros((3, 3))
    if rank:
        if sites > 1:
            rhs = (local_drift - drift) / escape[:, None]
            chi[free] = factor.solve(rhs[free])
            residual = laplacian @ chi - rhs
            scale = max(np.max(abs(rhs)), np.max(abs(chi)), np.finfo(float).tiny)
            if np.max(abs(residual)) > 1e-8 * scale:
                raise ValueError('stationary drift corrector failed its residual check')
        corrected = displacement + chi[target] - chi[source]
        activity = pi[source] * rate
        # delta_g(F) = delta_g(0) - z F.d in eV. z^2 = 1 for either carrier.
        sensitivity = np.array([(1 + r['delta_g_ev'] / r['reorganization_ev']) / (2 * kt) for r in rows])
        mobility = 1e4 * (corrected.T * (activity * sensitivity)) @ displacement
        if diffusion:
            tensor = .5 * (corrected.T * activity) @ corrected
    else:
        drift = np.zeros(3)  # All lattice cycles close. Long-time transport vanishes.
    response = {'method': 'stationary_drift_field_derivative', 'tensor_cm2_Vs': mobility.tolist(),
                'zero_field_drift_m_s': drift.tolist()}
    reference = {'status': 'completed', 'diffusion_tensor_m2_s': tensor.tolist(),
                 'stationary_distribution': pi.tolist(), 'drift_velocity_m_s': drift.tolist()} if diffusion else None
    return pi, response, reference
