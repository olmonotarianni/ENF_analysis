import numpy as np
from scipy.signal import get_window

def func_STFT_multi_tone_search_weighted(signal, fs, window_dur, step_size_dur, fc, bound, FFT_res_factor):
    """
    ENF estimation based on search within weighted sum of harmonic components
    Implementation of the maximum-likelihood estimator proposed by Bykhovsky and Cohen.
    
    Inputs:
        signal:         time domain signal (1D array)
        fs:             sampling frequency
        window_dur:     window duration in seconds
        step_size_dur:  step size duration in seconds
        fc:             nominal multi-tone frequencies [100,150,200,...]
        bound:          tolerable deviation of IF from fc in Hz
        FFT_res_factor: number of FFT points = FFT_res_factor * fs
        
    Outputs:
        IF:             estimated ENF (array)
        weights:        weights of each harmonic component
    """
    
    window_length = int(window_dur * fs)
    window_func = np.ones(window_length)  # equivalent to rectwin
    step_size = int(step_size_dur * fs)
    NFFT = int(FFT_res_factor * fs)
    
    window_pos = np.arange(0, len(signal) - window_length + 1, step_size)
    IF = np.zeros(len(window_pos))
    
    # set bandwidth for local SNR estimation
    band_low_signal_1st  = round(49.98 * FFT_res_factor)
    band_high_signal_1st = round(50.02 * FFT_res_factor)
    band_low_noise_1st   = round(49.9 * FFT_res_factor)
    band_high_noise_1st  = round(50.1 * FFT_res_factor)
    
    weights = np.zeros(len(fc))
    
    # set harmonic search region
    search_region_1st = np.arange(round((50 - bound[0]/2) * FFT_res_factor),
                                  round((50 + bound[0]/2) * FFT_res_factor) + 1)
    length_per_band = len(search_region_1st)
    
    search_region = np.kron(search_region_1st, np.array(fc)/50).astype(int)
    
    # search loop
    for i, pos in enumerate(window_pos):
        segment = signal[pos:pos + window_length] * window_func
        temp = np.fft.fft(segment, NFFT)
        half_temp_fft = temp[:NFFT//2]
        abs_half_temp_fft = np.abs(half_temp_fft)
        
        # calculate weights for each harmonic component
        for j, f in enumerate(fc):
            sig_idx_start = int(band_low_signal_1st * f / 50)
            sig_idx_end   = int(band_high_signal_1st * f / 50) + 1
            noise_idx_start = int(band_low_noise_1st * f / 50)
            noise_idx_end   = int(band_high_noise_1st * f / 50) + 1
            
            signal_component = abs_half_temp_fft[sig_idx_start:sig_idx_end]
            signal_plus_noise = abs_half_temp_fft[noise_idx_start:noise_idx_end]
            
            weights[j] = np.linalg.norm(signal_component)**2 / \
                         (np.linalg.norm(signal_plus_noise)**2 - np.linalg.norm(signal_component)**2 + 1e-12)
        
        # normalize weights
        weights /= np.linalg.norm(weights)
        
        # harmonic weighted search
        fbin_candidate = abs_half_temp_fft[search_region]
        fbin_candidate = (weights[:, None] * fbin_candidate.reshape(len(fc), length_per_band))
        weighted_fbin = np.sum(fbin_candidate**2, axis=0)
        
        # find peak
        peak_loc = search_region_1st[np.argmax(weighted_fbin)]
        IF[i] = peak_loc * fs / NFFT * 2  # one sample shift compensated
    
    # enforce bounds
    norm_fc = 100
    norm_bound = 100 * bound[0] / fc[0]
    IF = np.clip(IF, norm_fc - norm_bound, norm_fc + norm_bound)
    
    return IF, weights
