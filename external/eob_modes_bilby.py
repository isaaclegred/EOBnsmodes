import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import scipy.optimize as opt
import scipy.interpolate as interp
import scipy.integrate as integ
import scipy.special as sc
import h5py as h5
import os.path
import matplotlib.ticker
from matplotlib import cm
import sys
import bilby
import ca_mass_dependent 

import scipy.signal as signal

from numba import jit, njit, prange


from eobnsmodes import waveform as wave




import numpy as np
xp = np

def set_backend(backend):
    global xp
    if backend == "numpy":
        xp = np
    elif backend == "jax":
        import jax.numpy as jnp
        xp = jnp

def default_window(t, alpha=.01):
    return signal.windows.tukey(len(t), alpha=alpha)
    #return np.ones_like(t)

# Universal relation help
ai = 1.47
bi = 0.0817
ci = 0.0149
spectral_params = [1.9392, -96.4366, -69.8059, -191.0251, -360.1569, 152.5207, -1702.2789]
gp_params =[0.0833, -529.6368, 666.1701, -1119.5632,
                                          -84.2438, 144.0589, -2.7723]
tuned_params = [2.5, -96.4366, -69.8059, -191.0251, -360.1569, 152.5207, -1702.2789]
# nonlinear UR generic form
def I_of_lambda(lambda_, coeffs=[3.555, -2.122, 2.72, -1.491, 0.8644, -0.1428, -1.397]):
    
   alpha=2/5
   def pred(param, x, alpha=alpha):
       Kyx = param[0]
       a_array = np.array(param[1:4])
       b_array = np.array(param[4:])
       return (Kyx * x**alpha * (
               (1 + np.sum(np.array([a_array[i] * x**(- (i+1) / 5) for i in range(3)]), axis = 0))
                / (1 + np.sum(np.array([b_array[i] * x**(- (i+1) / 5) for i in range(3)]), axis = 0)) ) )

   return pred(coeffs, lambda_)


def C_of_Lambda(Lambda, coeffs=spectral_params):
    K_C_lambda = coeffs[0]
    a = xp.array(coeffs[1:4]).T
    b = xp.array(coeffs[4:]).T

    prefactor = K_C_lambda * Lambda**(-1/5)
    L15 = Lambda**(-1/5)
    Lvec = xp.power(L15, xp.arange(1, 4)[:,None])
    avec = xp.matmul(a, Lvec)
    bvec = xp.matmul(b, Lvec)

    return  prefactor* (
        (1 + avec) /
        (1 + bvec)
    )

def solar_masses_to_mpc(mass_solar):
    # light-seconds per solar mass * pc/light-second * pc/Mpc
    return mass_solar * 4.92549095e-6 / 1.029e+8 / 1e6


# https://arxiv.org/pdf/2502.02043
def Lambda3_of_Lambda_2(lambda_, coeffs=np.array([-1.163, 9.442e-1, 2.492e-1, -8.170e-2, 1.374e-2, -1.117e-3, 3.494e-5])):
    return np.exp(np.sum([coeffs[i] * np.log(lambda_)**i for i in range(len(coeffs))], axis=0))


# Chatgpt implementation for the universal relations from Zhao & Lattimer (2022)
def _poly_from_log_lambda(x, coeffs):
    """
    Evaluate polynomial with coeffs (a0 + a1 x + a2 x^2 + ...) at x = log10L.
    """
    val = 0.0
    for a in reversed(coeffs):
        val = val * x + a
    return val

def fmode_Momega(Lambda, which='hadronic'):
    """
    Compute dimensionless product M*omega (geometric units) for the f-mode
    using Zhao & Lattimer (2022) universal relations.

    Parameters
    ----------
    Lambda : float or array_like
        Dimensionless tidal deformability
    which : str
        Which EOS category fit to use: 'hadronic', 'quark' (extendable)

    Returns
    -------
    Momega_Re : float or ndarray
        Re(M*omega), dimensionless
    Momega_Im : float or ndarray
        Im(M*omega), dimensionless
    """
    # --- Polynomial coefficients from Zhao & Lattimer (2022, Table 2) ---
    if which == 'hadronic':
        coeffs_Re = [0.1817, -0.006652, -0.004105, 0.0004072, 1.712e-05, -4.796e-06, 2.838e-07, -5.743e-09]
        coeffs_Im = [4.514e-05, 1.907e-05, 4.3e-06, -5.025e-06, 1.133e-06, -1.165e-07, 5.851e-09, -1.167e-10]
    elif which == 'quark':
        coeffs_Re = [0.1817, -0.006652, -0.004105, 0.0004072,
                     1.712e-05, -4.796e-06, 2.838e-07, -5.743e-09]
        coeffs_Im = [4.514e-05, 1.907e-05, 4.3e-06, -5.025e-06,
                     1.133e-06, -1.165e-07, 5.851e-09, -1.167e-10]
    else:
        raise ValueError("Unknown 'which' fit requested")

    Lambda = np.asarray(Lambda, dtype=float)
    if np.any(Lambda <= 0):
        raise ValueError("Lambda must be > 0")

    x = np.log(Lambda)
    Re_val = _poly_from_log_lambda(x, coeffs_Re)
    Im_val = _poly_from_log_lambda(x, coeffs_Im)

    return Re_val, Im_val
# https://journals.aps.org/prd/pdf/10.1103/PhysRevD.90.124023 Eq 5.1
def M_omega_of_Lambda_and_I(Lambda, I, ell=2):
    double_factorial = lambda n_odd : np.prod([1 + 2 * k for k in range(0, int(n_odd+1/2))])
    return np.sqrt(4 * np.pi * ell / double_factorial(2 * ell - 1) * I / Lambda)

#  I have no idea what this should actually be
# for now this UR doesn't use the lambdas at all
def f_ell_3_from_compactness(C):
    ell = 3
    coeff = 2 * ell * (ell - 1) / (2 * ell + 1) 
    return np.sqrt(C**3 * coeff)





def eval_eob_model(t, t0, luminosity_distance, mass_1, mass_2, chi_1, chi_2, lambda_1, lambda_2,  use_tidal_spin=True, hom=False, iota=np.pi/2, r_M_init=18.0, phi_init=0.0, I1=None, I2=None, return_times=False):

    # Masses in solar masses

    # The following needs to be fixed
    def detector_frame_mass_to_source_frame(mass, luminosity_distance):
        z = luminosity_distance / 3000  # rough estimate
        return mass /(1 + z)
    mass_1_source, mass_2_source = detector_frame_mass_to_source_frame(mass_1, luminosity_distance), detector_frame_mass_to_source_frame(mass_2, luminosity_distance)
    # radii in [m]

    C_1 = C_of_Lambda(lambda_1)
    C_2 = C_of_Lambda(lambda_2)

    if hom:
        ll2 = np.array([2,2,2,3,3])
        mm2 = np.array([2,0,-2,3,-3])
    else:
        ll2 = np.array([2,2,2])
        mm2 = np.array([2,0,-2])
    # inputs to the GW waveform generation code
    # most of the variables' names should be self-explanatory
    # also see waveform.get_hDL_M_modes_vs_t for detailed explanation 
    kwargs = {
        'dt':1/2**15,
        'mass1':mass_1_source,
        'mass2':mass_2_source,
        'spin1z':chi_1, # physical background spin rate is -390 Hz
        'spin2z':chi_2,
        'r_M_init': r_M_init, # How to handle this?
        'phi_init':phi_init, # How to handle this?
        'iota':iota, 
        'R1_M1':1 / C_1[0], # If this is a vector the code will fail
        'I1_M1_3':I_of_lambda(lambda_1) if I1 is None else I1, # Universal relation?  I-Love-Q?
        'lam1_l2_M1_5':lambda_1,
        'lam1_l3_M1_7':Lambda3_of_Lambda_2(lambda_1), # Universal relation?  
        'M1wa01_l2': M_omega_of_Lambda_and_I(lambda_1, I_of_lambda(lambda_1) if I1 is None else I1, ell=2), # Universal relation which takes into account Lambda and I
        'M1wa01_l3':f_ell_3_from_compactness(C_1), # Universal relation?  
        'C1_l2':ca_mass_dependent.Ca_of_M(mass_1_source), # Universal relation? (What even is this?). Hang 
        'C1_l3':-1./3, # Universal relation?
        'll1':np.array([2, 2, 2, 3, 3]), # this specifies the list of NS modes to be evolved; not GW modes!
        'mm1':np.array([2, 0, -2, 3, -3]), # this specifies the list of NS modes to be evolved; not GW modes!
        'Ces1':6,
        'R2_M2':1 / C_2[0],
        'I2_M2_3':I_of_lambda(lambda_2) if I2 is None else I2, # Universal Relation? I-Love-Q?
        'lam2_l2_M2_5':lambda_2, # 0 for NSBH
        'lam2_l3_M2_7':Lambda3_of_Lambda_2(lambda_2), # 0 for NSBH # Universal Relation?
        'M2wa02_l2': M_omega_of_Lambda_and_I(lambda_2, I_of_lambda(lambda_2) if I2 is None else I2, ell=2), # Universal relation which takes into account Lambda and I
        'M2wa02_l3':f_ell_3_from_compactness(C_2), # Universal relation?
        'C2_l2':ca_mass_dependent.Ca_of_M(mass_2_source), # Universal relation? (What even is this?). Hang 
        'C2_l3':-1./3,
        'll2':np.array([2, 2, 2, 3, 3]),
        'mm2':np.array([2, 0, -2, 3, -3]),
        'Ces2':6,
        'atol':1e-8,
        'rtol':1e-8,
        'order':4,
        'dlogvar':2e-4,
    }



    # If M2 is a BH (for NSBH systems), please set lam2_l2_M2_5 = lam2_l3_M2_7 = 0 to zero the tide and Ces2 = 1
    # Please keep R2 and I2 finite, e.g., R2_M2=2 and I2_M2_3 = 4. The exact value will not affect the dynamics as long as R2 is not too large 
    # (When lam2's are zeroed, R2 will still enter the termination condition. The evolution is terminated at max(R1+R2, 3M) )








    # main code generating waveforms under the new EOB model
    # hDL_M_modes has a shape of [n_times, 5]
    # the last dim corresponds to (l, m) = (2,2), (2, 1), (3, 3), (3, 2), (4, 4) GW modes

    if use_tidal_spin:
        tt, hDL_M_modes = wave.get_hDL_M_modes_vs_t(**kwargs)


    # as a reference, also show waveforms generated under effective Love number approach 
    # (by zeroing the tidal spin in back-reactions)
    else:
        tt, hDL_M_modes= wave.get_hDL_M_modes_no_tspin_vs_t(**kwargs)
    if return_times:
        strain = hDL_M_modes[0, :]
    else:
        strain = interp.griddata(tt, hDL_M_modes[0, :], t-t0, fill_value=0.0)
    if hom:
        h_21 = interp.griddata(tt, hDL_M_modes[:, 1], t-t0, fill_value=0.0)
        h_33 = interp.griddata(tt, hDL_M_modes[:, 2], t-t0, fill_value=0.0)
        h_32 = interp.griddata(tt, hDL_M_modes[:, 3], t-t0, fill_value=0.0)
        h_44 = interp.griddata(tt, hDL_M_modes[:, 4], t-t0, fill_value=0.0)
        # Do something with the strain
        print("This is certainly not right implementation of higher modes")
    
    amplitude_correction = solar_masses_to_mpc((mass_1 + mass_2)) / luminosity_distance
    if return_times:
        # Pad with zeros at the end to make it so any windowing doesn't reduce high-frequency content
        padding_length = int(len(tt)*.05)
        tt = np.concatenate([tt, np.ones(padding_length)*(tt[-1] + (tt[1]-tt[0])*np.arange(1, padding_length+1))])
        strain = np.concatenate([strain, np.zeros(padding_length)])
        # This is not ideal but whatever
        
        return tt, {"plus": np.real(amplitude_correction * strain), "cross": -np.imag(amplitude_correction * strain)}
    else:
        return {"plus": np.real(amplitude_correction * strain), "cross": -np.imag(amplitude_correction * strain)}

def eob_waveform_model(t, t0, luminosity_distance, mass_1, mass_2, chi_1, chi_2, lambda_tilde, delta_lambda_tilde, iota=np.pi/2, r_M_init=18.0, phi_init=0.0):
    lambda_1, lambda_2 = bilby.gw.conversion.lambda_tilde_delta_lambda_tilde_to_lambda_1_lambda_2(lambda_tilde, delta_lambda_tilde, mass_1, mass_2)
    return eval_eob_model(t, t0, luminosity_distance, mass_1, mass_2, chi_1, chi_2, lambda_1, lambda_2, iota=iota, r_M_init=r_M_init, phi_init=phi_init)

def eob_waveform_model_moi(t, t0, luminosity_distance, mass_1, mass_2, chi_1, chi_2, lambda_tilde, delta_lambda_tilde, delta_I1, delta_I2, iota=np.pi/2, r_M_init=18.0, phi_init=0.0):
    lambda_1, lambda_2 = bilby.gw.conversion.lambda_tilde_delta_lambda_tilde_to_lambda_1_lambda_2(lambda_tilde, delta_lambda_tilde, mass_1, mass_2)
    I1 = I_of_lambda(lambda_1) + delta_I1
    I2 = I_of_lambda(lambda_2) + delta_I2
    return eval_eob_model(t, t0, luminosity_distance, mass_1, mass_2, chi_1, chi_2, lambda_1, lambda_2, iota=iota, r_M_init=r_M_init, phi_init=phi_init, I1=I1, I2=I2)

def eob_waveform_model_fd(f, t0, luminosity_distance, mass_1, mass_2, chi_1, chi_2, lambda_tilde, delta_lambda_tilde, iota, r_M_init, phi_init, fiducial,  **waveform_kwargs):
    lambda_1, lambda_2 = bilby.gw.conversion.lambda_tilde_delta_lambda_tilde_to_lambda_1_lambda_2(lambda_tilde, delta_lambda_tilde, mass_1, mass_2)
    tt, time_domain_strain = eval_eob_model(0.0 # unused t argument
                                            ,t0, luminosity_distance, mass_1, mass_2, chi_1, chi_2, lambda_1, lambda_2, iota=iota, r_M_init=r_M_init, phi_init=phi_init, return_times=True) 
    window = default_window(tt)
    h_p_hat, freqs = bilby.utils.nfft(window*(time_domain_strain["plus"]), sampling_frequency=1/(tt[1]-tt[0]))
    h_c_hat, freqs =  bilby.utils.nfft(window*(time_domain_strain["cross"]), sampling_frequency=1/(tt[1]-tt[0]))
    # Is this right?
    # Apply time shift in frequency domain
    h_p_hat *= np.exp(-2j * np.pi * freqs * t0)
    h_c_hat *= np.exp(-2j * np.pi * freqs * t0)
    if fiducial == 0:
        frequency_bin_edges = waveform_kwargs["frequency_bin_edges"]
        f = frequency_bin_edges
    return {"plus": interp.griddata(freqs, h_p_hat, f), "cross": interp.griddata(freqs, h_c_hat, f)}

def eob_waveform_model_fd_no_fid(f, t0, luminosity_distance, mass_1, mass_2, chi_1, chi_2, lambda_tilde, delta_lambda_tilde, iota, r_M_init, phi_init,  **waveform_kwargs):
    lambda_1, lambda_2 = bilby.gw.conversion.lambda_tilde_delta_lambda_tilde_to_lambda_1_lambda_2(lambda_tilde, delta_lambda_tilde, mass_1, mass_2)
    tt, time_domain_strain = eval_eob_model(0.0 # unused t argument
                                            ,t0, luminosity_distance, mass_1, mass_2, chi_1, chi_2, lambda_1, lambda_2, iota=iota, r_M_init=r_M_init, phi_init=phi_init, return_times=True) 
    print("len tt", len(tt))
    print("len plus", len(time_domain_strain["plus"]))
    window = default_window(tt)
    h_p_hat, freqs = bilby.utils.nfft(window*(time_domain_strain["plus"]), sampling_frequency=1/(tt[1]-tt[0]))
    h_c_hat, freqs =  bilby.utils.nfft(window*(time_domain_strain["cross"]), sampling_frequency=1/(tt[1]-tt[0]))
    # Is this right?
    # Apply time shift in frequency domain
    h_p_hat *= np.exp(-2j * np.pi * freqs * t0)
    h_c_hat *= np.exp(-2j * np.pi * freqs * t0)
    return {"plus": interp.griddata(freqs, h_p_hat, f), "cross": interp.griddata(freqs, h_c_hat, f)}

def eob_waveform_model_fd_moi(f, t0, luminosity_distance, mass_1, mass_2, chi_1, chi_2, lambda_tilde, delta_lambda_tilde, iota, r_M_init, phi_init, fiducial,  **waveform_kwargs):
    lambda_1, lambda_2 = bilby.gw.conversion.lambda_tilde_delta_lambda_tilde_to_lambda_1_lambda_2(lambda_tilde, delta_lambda_tilde, mass_1, mass_2)
    tt, time_domain_strain = eval_eob_model(0.0 # unused t argument
                                            ,t0, luminosity_distance, mass_1, mass_2, chi_1, chi_2, lambda_1, lambda_2, iota=iota, r_M_init=r_M_init, phi_init=phi_init, return_times=True) 
    window = default_window(tt)
    h_p_hat, freqs = bilby.utils.nfft(window*(time_domain_strain["plus"]), sampling_frequency=1/(tt[1]-tt[0]))
    h_c_hat, freqs =  bilby.utils.nfft(window*(time_domain_strain["cross"]), sampling_frequency=1/(tt[1]-tt[0]))
    # Is this right?
    # Apply time shift in frequency domain
    h_p_hat *= np.exp(-2j * np.pi * freqs * t0)
    h_c_hat *= np.exp(-2j * np.pi * freqs * t0)
    if fiducial == 0:
        frequency_bin_edges = waveform_kwargs["frequency_bin_edges"]
        f = frequency_bin_edges
    return {"plus": interp.griddata(freqs, h_p_hat, f), "cross": interp.griddata(freqs, h_c_hat, f)}

def eob_waveform_model_fd_no_fid_moi(f, t0, luminosity_distance, mass_1, mass_2, chi_1, chi_2, lambda_tilde, delta_lambda_tilde, iota, r_M_init, phi_init, I1, I2, **waveform_kwargs):
    lambda_1, lambda_2 = bilby.gw.conversion.lambda_tilde_delta_lambda_tilde_to_lambda_1_lambda_2(lambda_tilde, delta_lambda_tilde, mass_1, mass_2)
    tt, time_domain_strain = eval_eob_model(0.0 # unused t argument
                                            ,t0, luminosity_distance, mass_1, mass_2, chi_1, chi_2, lambda_1, lambda_2, iota=iota, r_M_init=r_M_init, phi_init=phi_init, I1=I1, I2=I2, return_times=True) 
    window = default_window(tt)
    h_p_hat, freqs = bilby.utils.nfft(window*(time_domain_strain["plus"]), sampling_frequency=1/(tt[1]-tt[0]))
    h_c_hat, freqs =  bilby.utils.nfft(window*(time_domain_strain["cross"]), sampling_frequency=1/(tt[1]-tt[0]))
    # Is this right?
    # Apply time shift in frequency domain
    h_p_hat *= np.exp(-2j * np.pi * freqs * t0)
    h_c_hat *= np.exp(-2j * np.pi * freqs * t0)
    return {"plus": interp.griddata(freqs, h_p_hat, f), "cross": interp.griddata(freqs, h_c_hat, f)}
