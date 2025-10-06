import numpy as np

def func_STFT_single_tone(signal, fs, window_dur, step_size_dur, fc, bound, FFT_res_factor):
    """
    Single-tone ENF estimation. Values of IFs bounded by [fc-bound, fc+bound].
    Use only if input signal is properly bandpass filtered.
    
    Inputs:
        signal:         time domain signal (1D array)
        fs:             sampling frequency
        window_dur:     window duration in seconds
        step_size_dur:  step size duration in seconds
        fc:             nominal single-tone frequency (50, 100 Hz, etc.)
        bound:          tolerable deviation of IF from fc in Hz
        FFT_res_factor: number of FFT points = FFT_res_factor * fs
    
    Outputs:
        IF1:       estimated ENF without interpolation
        IF0:       estimated ENF with interpolation
        STFT_TFD:  estimated time-frequency distribution (complex FFT)
    """
    
    window_length = int(window_dur * fs)
    window_func = np.ones(window_length)  # rectwin equivalent
    step_size = int(step_size_dur * fs)
    NFFT = int(FFT_res_factor * fs)
    
    window_pos = np.arange(0, len(signal) - window_length + 1, step_size)
    STFT_TFD = np.zeros((NFFT, len(window_pos)), dtype=complex)
    IF0 = np.zeros(len(window_pos))
    IF1 = np.zeros(len(window_pos))
    
    absHalfTempFFT0 = np.zeros(NFFT//2)
    
    N_in1 = round(NFFT / fs)
    N_in2 = round(0.25 * NFFT / fs)
    
    for i, pos in enumerate(window_pos):
        segment = signal[pos:pos + window_length] * window_func
        temp = np.fft.fft(segment, NFFT)
        STFT_TFD[:, i] = temp
        
        half_temp_fft = temp[:NFFT//2]
        abs_half_temp_fft = np.abs(half_temp_fft)
        
        # Only copy the band around fc into absHalfTempFFT0
        start_idx = int(fc * N_in1 - N_in2)
        end_idx = int(fc * N_in1 + N_in2) + 1
        absHalfTempFFT0[:] = 0
        absHalfTempFFT0[start_idx:end_idx] = abs_half_temp_fft[start_idx:end_idx]
        
        # Find peak
        peak_loc = np.argmax(absHalfTempFFT0)
        IF1[i] = peak_loc * fs / NFFT
        
        # Parabolic interpolation
        if 1 <= peak_loc < len(half_temp_fft)-1:
            value_left = half_temp_fft[peak_loc - 1]
            value_center = half_temp_fft[peak_loc]
            value_right = half_temp_fft[peak_loc + 1]
            
            correction_coef = -np.real((value_right - value_left) / (2*value_center - value_right - value_left))
            IF0[i] = (peak_loc + correction_coef) * fs / NFFT
        else:
            IF0[i] = IF1[i]  # edge cases without interpolation
    
    # enforce bounds
    IF1 = np.clip(IF1, fc - bound, fc + bound)
    IF0 = np.clip(IF0, fc - bound, fc + bound)
    
    return IF1, IF0, STFT_TFD
