import eob_modes_bilby as eob
import bilby
import matplotlib.pyplot as plt

import matplotlib.pyplot as plt
from gwpy.timeseries import TimeSeries
from pycbc.waveform import get_td_waveform
from pycbc.filter import resample_to_delta_t
from pycbc.detector import Detector
import scipy.interpolate as interpolate
import astropy.units as u
import gwosc.datasets as gdatasets
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import gaussian

import numpy as np
# define parameters to inject.
injection_parameters = dict(
    luminosity_distance=50,
    mass_1=1.4,
    mass_2=1.4,
    chi_1=-0.4,
    chi_2=-0.2,
    r_M_init=24.,
    phi_init=0,
    iota=np.pi/2,
    lambda_tilde=450,
    delta_lambda_tilde=0,
    t0=0.0,
    delta_I1=0,
    delta_I2=0,

)
extrinsic_parameters = dict(
    phase=0,
    ra=13.25/24 * 2*np.pi,
    dec=-23/180 * np.pi,
    psi=1.659,
    geocent_time=0,
)
def plot_spectrogram(hp, hc, dt, gps= 1126259462+.42, ra= 13.25/24 * 2*np.pi, dec=-23/180 * np.pi, polarization=1.659,  DET="H1", add_white_noise=False, label="Default"):
    detector_obj = Detector(DET)
    # Detector.antenna_pattern expects: (ra, dec, psi, time)
    # time should be a GPS time (float)
    # Get some random data 
    # random_04_time =  1389456018 - 110000
    # data = TimeSeries.fetch_open_data(DET, random_04_time-0.5, random_04_time+0.5, host="https://gwosc.org")
    # spec = data.q_transform()
    # spec.plot()



    Fp, Fc = detector_obj.antenna_pattern(ra, dec, polarization, gps)
    print(f"Fp={Fp:.4f}, Fc={Fc:.4f}")
    strain = Fp * hp + Fc * hc
    print(strain.shape)
    if add_white_noise:
        strain += 1e-22 * np.random.randn(len(strain))

    new_ts = TimeSeries(strain,dt=dt * u.s, t0=0 * u.s )
    ts= new_ts
    print("strain is", type(strain))
    print("ts is", ts)
    # Explicitly compute stft
    g_std = 50  # standard deviation for Gaussian window in samples
    w = gaussian(200, std=g_std, sym=True)  # symmetric Gaussian window
    stft = ShortTimeFFT(w, 8, fs=1/dt)
    output = stft.stft(strain)
    print(output.shape)
    print("T is", stft.T)
    fig, ax = plt.subplots()

    # Invert the y-axis
    ax.text(0.5, 0.9, f"{label} spectrogram", horizontalalignment='center', verticalalignment='center', transform=ax.transAxes, fontsize=16, color="white")
    ax.imshow(np.abs(output), aspect='auto', origin='lower', extent=[0, 1.0, 0, 1/(2*dt)], cmap='viridis')
    #ax.invert_yaxis()


def plot_waveform(injection_parameters, t_start, duration=1, sampling_frequency=4096, outdir="outdir", label="eob_time_domain_source_model_relative_binning",fig=None, fid=None, window=None, waveform_model=eob.eob_waveform_model):   
    time = np.linspace(t_start, t_start + duration, int(sampling_frequency * duration))
    modes = waveform_model(
        time,
        **injection_parameters)
    if fig is None:
        fig = plt.figure(figsize=(10, 6))
    else:
        plt.sca(fig.gca())
    if window is not None:
        window_func = window(time)
    else:
        window_func = np.ones_like(time)
    if fid is not None:
        plt.plot(time, window_func * (modes["plus"]-fid["plus"]), label="plus")
    else:
        plt.plot(time, window_func * (modes["plus"]), label="plus")
        plt.plot(time, window_func * (modes["cross"]), label="cross")
    #plt.plot(time, modes["cross"], label="cross")

    
    return modes["plus"], modes["cross"], fig

def plot_fd_waveform(injection_parameters, f_start=250, f_stop=2048, df=1/32, sampling_frequency=4096, outdir="outdir", label="eob_time_domain_source_model_relative_binning",fig=None):   
    f = np.arange(f_start, f_stop, df)
    modes = eob.eob_waveform_model_fd_no_fid(
        f,
        **injection_parameters)
    if fig is None:
        fig = plt.figure(figsize=(10, 6))
    ax = fig.gca()
    ax.plot(f, np.abs(modes["plus"]), label="plus")
    ax.plot(f, np.abs(modes["cross"]), label="cross")
    return modes["plus"], modes["cross"], fig
if __name__ == "__main__":
    hp_fid, hc_fid, _ = plot_waveform(injection_parameters, t_start=0.0, sampling_frequency=8192, window=eob.default_window, waveform_model=eob.eob_waveform_model_moi)
    plt.show()
    #plot_spectrogram(hp, hc, dt=1/4096, gps= 0.5, ra= 13.25/24 * 2*np.pi, dec=-23/180 * np.pi, polarization=1.659, DET="H1", add_white_noise=True)
    #plt.show()
    fig = None

    duration = 4
    sampling_frequency = 4096


    # call the waveform_generator to create our waveform model.
    waveform = bilby.gw.waveform_generator.WaveformGenerator(
        duration=duration,
        sampling_frequency=sampling_frequency,
        time_domain_source_model=eob.eob_waveform_model_moi,
        parameter_conversion = lambda x : (x , []),
        start_time=extrinsic_parameters["geocent_time"] + 2.0 - duration,
    )
        # inject the signal into three interferometers
    ifos = bilby.gw.detector.InterferometerList(["H1", "L1", "V1"])
    ifos.set_strain_data_from_power_spectral_densities(
    sampling_frequency=sampling_frequency,
    duration=duration,
    start_time=extrinsic_parameters["geocent_time"] + 2.0 - duration,
    )
    ifos.inject_signal(
    waveform_generator=waveform, parameters={**injection_parameters, **extrinsic_parameters}, raise_error=False
    )
    likelihood = bilby.gw.likelihood.GravitationalWaveTransient(ifos, waveform)

    # lambda_grid = np.linspace(300, 600, 10)
    # lambda_tilde_grid = np.linspace(-200, 200, 10)
    # LambdaTilde, DeltaLambdaTilde = np.meshgrid(lambda_grid, lambda_tilde_grid)
    # logL = np.zeros_like(LambdaTilde)
    # for i in range(LambdaTilde.shape[0]):
    #     for j in range(LambdaTilde.shape[1]):
    #         injection_parameters["lambda_tilde"] = LambdaTilde[i, j]
    #         injection_parameters["delta_lambda_tilde"] = DeltaLambdaTilde[i, j]
    #         likelihood.parameters = {**injection_parameters, **extrinsic_parameters}
    #         Lambda_1, Lambda_2 = bilby.gw.conversion.lambda_tilde_delta_lambda_tilde_to_lambda_1_lambda_2(LambdaTilde[i, j], DeltaLambdaTilde[i, j], injection_parameters["mass_1"], injection_parameters["mass_2"])
    #         if Lambda_1 < 0 or Lambda_2 < 0:
    #             print(f"Skipping Lambda_tilde={LambdaTilde[i, j]}, delta_lambda_tilde={DeltaLambdaTilde[i, j]} because it gives negative Lambda_1 or Lambda_2")
    #             logL[i, j] = 0
    #             continue
    #         logL[i, j] = likelihood.log_likelihood_ratio()
    #         print(f"Lambda_tilde={LambdaTilde[i, j]}, delta_lambda_tilde={DeltaLambdaTilde[i, j]}, log_likelihood_ratio = {logL[i, j]}")
    # plt.contourf(LambdaTilde, DeltaLambdaTilde, logL, levels=30)
    # plt.colorbar(label="Log Likelihood Ratio")
    # plt.show()

    # for Lambda_i in np.linspace(400, 650, 8):
    #     for delta_lambda_i in [-150, 0, 150]:
    #         injection_parameters["lambda_tilde"] = Lambda_i
    #         injection_parameters["delta_lambda_tilde"] = delta_lambda_i
    #         #print(f"Lambda_1 and Lambda_2 are {Lambda_i}")
    #         likelihood.parameters = {**injection_parameters, **extrinsic_parameters}
    #         likelihood_eval = likelihood.log_likelihood_ratio()
    #         print(f"Lambda_tilde={Lambda_i}, delta_lambda_tilde={delta_lambda_i}, log_likelihood_ratio = {likelihood_eval}")
    #         hp, hc, fig = plot_waveform(injection_parameters, t_start=0, fig=fig, sampling_frequency=8192, fid={"plus":hp_fid, "cross":hc_fid})
    #         plot_spectrogram(hp-hp_fid, hc-hc_fid, dt=1/8192, gps= 0.0, ra= 13.25/24 * 2*np.pi, dec=-23/180 * np.pi, polarization=1.659, DET="H1", add_white_noise=True, label=f"Lambda= {np.round(Lambda_i, 3)}, delta_lambda={np.round(delta_lambda_i, 3)} \n logL={np.round(likelihood_eval, 1)}")
    # plt.legend()
    # plt.xlabel("Time (s)")
    # # plot_fd_waveform(injection_parameters, f_start=200, f_stop=2048, df=1, sampling_frequency=4096)
    # # f_test = np.linspace(200, 2048, 1000)
    # # plt.plot(f_test, 1.0e-22 * (f_test/100)**(-7/6), label="f^{-7/6}")
    # # plt.xscale("log")
    # # plt.yscale("log")
    # plt.show()
    injection_parameters["delta_I1"] = 0
    injection_parameters["delta_I2"] = 0
    for delta_I1 in np.linspace(-10, 10, 3):
        for delta_I2 in np.linspace(-10, 10, 3):
            injection_parameters["delta_I1"] = delta_I1
            injection_parameters["delta_I2"] = delta_I2
            #print(f"Lambda_1 and Lambda_2 are {Lambda_i}")
            likelihood.parameters = {**injection_parameters, **extrinsic_parameters}
            likelihood_eval = likelihood.log_likelihood_ratio()
            print(f"deltaI1={delta_I1}, deltaI2={delta_I2}, log_likelihood_ratio = {likelihood_eval}")
            hp, hc, fig = plot_waveform(injection_parameters, t_start=0, fig=fig, sampling_frequency=8192, fid={"plus":hp_fid, "cross":hc_fid}, waveform_model=eob.eob_waveform_model_moi)
            plot_spectrogram(hp-hp_fid, hc-hc_fid, dt=1/8192, gps= 0.0, ra= 13.25/24 * 2*np.pi, dec=-23/180 * np.pi, polarization=1.659, DET="H1", add_white_noise=True, label=f"deltaI1= {np.round(delta_I1, 3)}, deltaI2={np.round(delta_I2, 3)} \n logL={np.round(likelihood_eval, 1)}")
    plt.legend()
    plt.xlabel("Time (s)")
    plt.show()

    
