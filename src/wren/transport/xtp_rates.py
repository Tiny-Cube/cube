"""Directional four-point reorganization energies and XTP Marcus rates (eV, K, s)."""
import math

# votca/tools/constants.h, VOTCA 92d06d7a. XTP internally converts both to Hartree units.
XTP_REVISION = '92d06d7a8691b3528bfaa5368346287ad37c6ae4'
XTP_KB_EV_K = 8.617332478e-5
XTP_HBAR_EV_S = 6.5821192815e-16
XTP_HARTREE_EV = 27.21138602
DEFAULT_PAIR_MODEL = 'four-point-directional'
PAIR_MODELS = (DEFAULT_PAIR_MODEL, 'four-point-mean', 'four-point-equivalent')


def directional_inner_ev(donor, acceptor):
    """XTP transport theory Eq. 9.12, evaluated on the final electronic surface."""
    forward = donor['neutral_relaxation'] + acceptor['charged_relaxation']
    reverse = acceptor['neutral_relaxation'] + donor['charged_relaxation']
    return forward, reverse


def pair_reorganization(forward, reverse, model, identity):
    if model == DEFAULT_PAIR_MODEL:
        if min(forward, reverse) < 1e-12 * XTP_HARTREE_EV:
            raise ValueError(f'invalid directional reorganization for {identity}: {forward}, {reverse} eV')
        return {'forward': forward, 'reverse': reverse}
    if model not in PAIR_MODELS:
        raise ValueError(f'unknown pair reorganization model: {model}')
    if model == 'four-point-equivalent' and abs(forward-reverse) > 1e-6 + 1e-4*abs(reverse):
        raise ValueError(f'inequivalent four-point lambdas for {identity}: {forward}, {reverse} eV')
    return (forward + reverse) / 2


def marcus_log_rate(coupling, lam, delta_g, kt, hbar=XTP_HBAR_EV_S):
    if coupling == 0:
        return -math.inf
    return (math.log(2 * math.pi / hbar) + 2 * math.log(abs(coupling))
            - .5 * math.log(4 * math.pi * lam * kt)
            - ((delta_g + lam) / math.sqrt(lam * kt))**2 / 4)


def comparison_rows(site_terms, carrier, rates, temperature):
    """Use physical units (eV, K, s) and XTP's energy-released convention."""
    kt = XTP_KB_EV_K * temperature
    for row in rates:
        source, target = row['source'], row['target']
        lam, other = directional_inner_ev(site_terms[source][carrier], site_terms[target][carrier])
        released = -row['delta_g_ev']
        coupling = row['coupling_ev']
        value = None
        if not all(math.isfinite(v) and v >= 1e-12 * XTP_HARTREE_EV for v in (lam, other)):
            status = 'invalid_directional_lambda'
        else:
            value = math.exp(marcus_log_rate(coupling, lam, -released, kt))
            status = 'underflow' if value == 0 and coupling != 0 else 'ok'
        yield {'pair': row['pair'], 'source': source, 'target': target,
               'image_a': row['image'][0], 'image_b': row['image'][1], 'image_c': row['image'][2],
               'delta_g_ev': row['delta_g_ev'], 'xtp_energy_released_ev': released,
               'coupling_ev': coupling, 'xtp_inner_lambda_ev': lam, 'xtp_outer_lambda_ev': 0.0,
               'xtp_rate_s_1': value, 'xtp_status': status,
               'kmc_lambda_ev': row['reorganization_ev'], 'kmc_rate_s_1': row['rate_s_1']}
