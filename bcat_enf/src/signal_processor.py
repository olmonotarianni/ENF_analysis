import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.signal import butter, filtfilt, find_peaks, periodogram, hilbert, correlate, correlation_lags
from scipy.optimize import minimize
from scipy.interpolate import interp1d
from scipy.sparse import spdiags
from scipy.fft import fft, fftfreq
from scipy.signal import czt, welch, cheby2, find_peaks, butter
from scipy.stats import kurtosis
from typing import Tuple
import warnings
import cmath


class SignalProcessor:

    def __init__(self, low_frequency: float = 49.9, high_frequency: float = 50.1, fs: int = 8000):
        """
        Initialize the SignalProcessor with filtering and sampling parameters.

        Args:
            low_frequency (float): Low cutoff frequency for bandpass filter in Hz.
            high_frequency (float): High cutoff frequency for bandpass filter in Hz.
            fs (int): Sampling frequency in Hz.
        """
        self.low_frequency = low_frequency
        self.high_frequency = high_frequency
        self.fs = fs

    def set_fs(self, fs: int):
        self.fs = fs
    
    def set_low_frequency(self, low_frequency: float):
        """Set the low frequency cutoff for bandpass filter."""
        self.low_frequency = low_frequency 

    def set_high_frequency(self, high_frequency: float):
        """Set the high frequency cutoff for bandpass filter."""
        self.high_frequency = high_frequency

    def normalize_min_max(self, signal: np.ndarray) -> np.ndarray:
        """Normalize the signal to a range of [0, 1]."""
        min_val = np.min(signal)
        max_val = np.max(signal)
        return (signal - min_val) / (max_val - min_val)

    def detrend(self, input_signal: np.ndarray, lambda_value: float=None) -> np.ndarray:
        """Detrend the signal."""
        signal_length = input_signal.shape[0]
        if signal_length < 3:
            raise ValueError("Signal length must be at least 3.")
        H = np.identity(signal_length)
        ones = np.ones(signal_length)
        minus_twos = -2 * np.ones(signal_length)
        diags_data = np.array([ones, minus_twos, ones])
        diags_index = np.array([0, 1, 2])
        D = spdiags(diags_data, diags_index, signal_length - 2, signal_length).toarray()
        if lambda_value == None:
            print("lambda_value not specified. using default value 100")
            lambda_value = 100
        detrended_signal = np.dot(
            (H - np.linalg.inv(H + (lambda_value ** 2) * np.dot(D.T, D))),
            input_signal
        )
        return detrended_signal

    def _mag2db(self, mag):
        """Convert magnitude to decibels (dB)."""
        return 20. * np.log10(mag)


    def compute_power_spectrum(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the power spectrum of the signal.

        Returns:
            frequencies (numpy.ndarray): The frequency components (bins).
            power (numpy.ndarray): The power spectrum of the signal.
        """
        # Perform the Fast Fourier Transform (FFT)
        fft_result = np.fft.rfft(signal)
        frequencies = np.fft.rfftfreq(len(signal), d=1/self.fs)
        power = np.abs(fft_result) ** 2
        # Consider only the positive frequencies
        positive_freq_indices = frequencies >= 0
        frequencies = frequencies[positive_freq_indices]
        power = power[positive_freq_indices]

        return frequencies, power

    def SNR_2harmonics(self, signal: np.ndarray, enf_target: float = 50) -> float:
        """Calculate SNR using the area under the curve of the frequency spectrum."""
        first_harmonic_freq = enf_target
        second_harmonic_freq = 2 * first_harmonic_freq
        deviation = 0.04    # 40 mHz
        N = self._next_power_of_2(len(signal))
        f, pxx = periodogram(signal, fs=self.fs, nfft=N, detrend=False)

        idx_harmonic1 = np.argwhere(
            (f >= first_harmonic_freq - deviation) & (f <= first_harmonic_freq + deviation)
        ).flatten()
        idx_harmonic2 = np.argwhere(
            (f >= second_harmonic_freq - deviation) & (f <= second_harmonic_freq + deviation)
        ).flatten()
        idx_remainder = np.argwhere(
            (f >= self.low_frequency) & (f <= self.high_frequency) &
            ~((f >= first_harmonic_freq - deviation) & (f <= first_harmonic_freq + deviation)) &
            ~((f >= second_harmonic_freq - deviation) & (f <= second_harmonic_freq + deviation))
        ).flatten()

        signal_power = np.sum(pxx[idx_harmonic1]) + np.sum(pxx[idx_harmonic2])
        noise_power = np.sum(pxx[idx_remainder])
        snr = 10 * np.log10(signal_power / noise_power) if noise_power != 0 else 0
        return snr

    def SNR_from_peak(self, smooth_freqs: np.ndarray, smooth_power_spectrum: np.ndarray, dev: float = 2.0,
                        plot_flag: bool = False) -> float:
        """
        Calculate the area around the peak of the normalized spectrum within a window of ±dev.

        Args:
            smooth_freqs (np.ndarray): Array of frequency values (Hz).
            smooth_power_spectrum (np.ndarray): Power spectrum corresponding to the frequencies.
            dev (float): Deviation around the peak (bpm) to define the window. Default is 2 bpm.

        Returns:
            snr (float): Area under the normalized spectrum within the window of ±dev around the peak.
        """
        smooth_freqs = np.asarray(smooth_freqs)
        smooth_power_spectrum = np.asarray(smooth_power_spectrum)
        dev_Hz = dev / 60

        # Normalize the power spectrum so that its integral (area) is 1
        power_spectrum_normalized = smooth_power_spectrum / np.sum(smooth_power_spectrum)

        # Identify the frequency corresponding to the peak
        peak_index = np.argmax(power_spectrum_normalized)
        peak_frequency = smooth_freqs[peak_index]

        # Define the window around the peak (peak ± dev)
        window_mask = (smooth_freqs >= peak_frequency - dev_Hz) & (smooth_freqs <= peak_frequency + dev_Hz)

        # Compute SNR as the area under the normalized spectrum within the window (peak ± dev)
        snr = np.sum(power_spectrum_normalized[window_mask])

        if plot_flag:
            plt.figure(figsize=(8, 4))
            plt.plot(smooth_freqs * 60, power_spectrum_normalized, label="Normalized Spectrum", color="green")
            plt.axvline(peak_frequency * 60, color="red", linestyle="--", label="Peak Frequency")
            plt.axvspan(peak_frequency * 60 - dev, peak_frequency * 60 + dev, color="orange", alpha=0.3,
                        label=f"Peak ± {dev} bpm")
            plt.xlabel("Frequency (bpm)")
            plt.ylabel("Normalized Power")
            plt.title(f"SNR (Normalized Spectrum within Peak and 2*dev): {snr}")
            plt.legend()
            plt.tight_layout()
            plt.show()

        return snr

    def _next_power_of_2(self, x: int) -> int:
        """Calculate the nearest power of 2."""
        return 1 if x == 0 else 2 ** (x - 1).bit_length()

    def kurtosis(self, signal: np.ndarray, center: bool = True) -> float:
        K = float(np.mean(((signal - np.mean(signal)) / np.std(signal)) ** 4))
        return K - 3 if center else K

    def skewness(self, signal: np.ndarray) -> float:
        return float(np.mean(((signal - np.mean(signal)) / np.std(signal)) ** 3))

    def entropy(self, signal: np.ndarray) -> float:
        return -np.sum(signal ** 2 * np.log(np.abs(signal ** 2) + 1e-10))  # Avoid log(0)

    def zerocrossing_rate(self, signal: np.ndarray) -> float:
        zero_crossings = np.where(np.diff(np.sign(signal)))[0]
        return len(zero_crossings) / (len(signal) - 1)


    def bandpass_filter(self, signal: np.ndarray, filter="cheby2") -> np.ndarray:
        """
        Apply a bandpass filter to the input signal.
        The filter can be either Chebyshev Type II or Butterworth.
        - "cheby2"
        - "butter"
        """
        nyquist_freq = 0.5 * self.fs
        low = self.low_frequency / nyquist_freq
        high = self.high_frequency / nyquist_freq

        if filter == "cheby2":
            b, a = cheby2(4, 40, [low, high], btype='bandpass')
        elif filter == "butter":
            b, a = butter(1, [low, high], btype='bandpass')
        elif filter == "moving_average":
            return self.moving_average(signal, window_size=3)
        else:
            raise ValueError("Invalid filter type. Choose 'cheby2', 'butter' or 'moving_average'.")
        return filtfilt(b, a, np.double(signal))

    def moving_average(self, signal: np.ndarray, window_size: int = 3) -> np.ndarray:
        """
        Perform a moving average of the signal using the specified window size.
        At the borders, use the available timesteps for averaging.

        Args:
            signal (np.ndarray): Input signal.
            window_size (int): Size of the moving window. Default is 3.

        Returns:
            np.ndarray: Signal after applying the moving average.
        """
        if window_size < 1:
            raise ValueError("Window size must be at least 1.")

        averaged_signal = np.zeros_like(signal)
        for i in range(len(signal)):
            start = max(0, i - window_size + 1)
            end = min(len(signal), i + 1)
            averaged_signal[i] = np.mean(signal[start:end])

        return averaged_signal

    def compute_padding(self, length: int) -> int:
        fn = self.fs / 2
        N = (2 * fn) / (0.5 / 60)
        half_pad = round((N - length * self.fs) / 2)
        return half_pad

    def compute_mae(self, predictions: np.ndarray, ground_truth: np.ndarray) -> float:
        """Calculate the Mean Absolute Error (MAE) between predictions and ground truth."""
        return np.mean(np.abs(predictions - ground_truth))

    #def synchronize_roll(self, signals):
    #    """
    #    Synchronize signals
    #    
    #    Args:
    #        signals (array): Input signals
    #    
    #    Returns:
    #        Synchronized signals
    #    """
    #    cumulative_dominant_frequency = []
    #    phases = []
    #
    #    for i, signal in enumerate(signals):
    #        signal = self.normalize_min_max(signal)
    #        try:
    #            with warnings.catch_warnings():
    #                warnings.simplefilter("error", UserWarning)
    #                domfreq = self.calculate_peak_hr(signal) / 60
    #                if (not np.isnan(domfreq)):
    #                    cumulative_dominant_frequency.append(self.calculate_peak_hr(signal) / 60)
    #        except UserWarning:
    #            print("Signal {i} is bad and cannot compute dominant frequency. Skipping this signal.")
    #        # We need the dominant freq to compute the delays, we can use the peak HR but 
    #        # we need to recast the value in Hz (/60)
    #        phases.append(np.array(np.angle(hilbert(signal))))
    #    if (cumulative_dominant_frequency == []):
    #        raise ValueError("All signals are bad and cannot compute dominant frequency.")
    #    dominant_frequency = np.mean(cumulative_dominant_frequency)
    #    phases = np.array(phases)
    #
    #    delays = []
    #    for i in range(len(phases)):
    #        for j in range(i + 1, len(phases)):
    #            # Unwraps this phase difference to remove discontinuities (artificial ones)
    #            phase_diff = np.unwrap(phases[i] - phases[j])
    #            delay = np.mean(phase_diff / (2 * np.pi * dominant_frequency))
    #            delays.append((i, j, delay))
    #
    #    aligned_signals = [np.roll(signal, int(delay[:][2] * self.fs)) for signal, delay in zip(signals, delays)]
    #
    #    # Combine signals (e.g., by averaging)
    #    combined_signal = np.mean(aligned_signals, axis=0)
    #    return aligned_signals, combined_signal

    def cross_correlation(self, reference_signal, signals):
        """ 
        Compute correlation bewtween the reference signal and the other signals
        Args:
            signals (array): Input signals
        Returns:
            Cross-correlation of the signals
        """
        correlation_vector = [correlate(reference_signal, signals[j]) for j in range(0, len(signals))]
        return correlation_vector

    def interpolate_signal(self, original_signal, original_fps, target_fps):
        """
        Interpolates a signal to achieve a target FPS.
        """
        # Calculate the original time points
        original_duration = len(original_signal) / original_fps  # Total duration in seconds
        original_time_points = np.linspace(0, original_duration, len(original_signal))

        # Calculate the new time points for the target FPS
        num_new_points = int(original_duration * target_fps)
        new_time_points = np.linspace(0, original_duration, num_new_points)

        # Interpolate the signal
        interpolator = interp1d(original_time_points, original_signal, kind='cubic')
        interpolated_signal = interpolator(new_time_points)

        return interpolated_signal, new_time_points

    def find_best_lag(self, signal1, signal2):
        correlation = correlate(signal1, signal2, mode='full')
        lags = correlation_lags(len(signal1), len(signal2), mode='full')  # corresponding lags

        # Find the best lag within the allowed range
        best_lag = lags[np.argmax(correlation)]
        max_correlation = np.max(correlation)

        return best_lag, max_correlation

    def find_reference_signal(self, signals):
        # correlation matrix between all signals
        n_signals = len(signals)
        corr_matrix = np.zeros((n_signals, n_signals))

        for i in range(n_signals):
            for j in range(i + 1, n_signals):
                corr = np.corrcoef(signals[i], signals[j])[0, 1]
                corr_matrix[i, j] = corr
                corr_matrix[j, i] = corr

        # avg absolute correlation for each signal
        avg_abs_correlations = np.nanmean(np.abs(corr_matrix), axis=1)
        reference_idx = np.argmax(avg_abs_correlations)
        reference_signal = signals[reference_idx]
        print(
            f"Using signal {reference_idx} as reference (avg absolute correlation: {avg_abs_correlations[reference_idx]:.3f})")

        return reference_idx

    def align_signals_correlation(self, signals, new_fps=120):
        """
        Aligns signals using correlation-based alignment after interpolation.
        Uses the signal with highest average correlation to others as reference.
        
        Parameters:
        -----------
        signals : list
            List of signals to align
        new_fps : int
            Target fps for interpolation
            
        Returns:
        --------
        aligned_signals : list
            List of aligned signals
        aligned_mean : array
            Mean of aligned signals 
        best_lags : list
            Lag values for each signal
        best_corrs : list
            Correlation values between each signal and reference
        """
        # interpolate to higher fps
        interpolated_signals = [self.interpolate_signal(s, self.fs, new_fps)[0] for s in signals]

        reference_idx = self.find_reference_signal(interpolated_signals)

        # reorder to put reference first
        # interpolated_signals = [interpolated_signals[reference_idx]] + [s for i,s in enumerate(interpolated_signals) if i != reference_idx]
        best_lags = []
        best_corrs = []
        for s_idx in range(len(interpolated_signals)):
            if s_idx == reference_idx:
                # Reference signal stays the same
                best_lags.append(0)
                best_corrs.append(1.0)
            else:
                lag, corr = self.find_best_lag(interpolated_signals[reference_idx], interpolated_signals[s_idx])
                best_lags.append(lag)
                best_corrs.append(corr)

        # maximum overlapping region
        # max_negative_lag = min(best_lags)  # earliest possible start
        # max_positive_lag = max(best_lags)  # latest possible end
        #
        # global_start = max(0, -max_negative_lag)
        # global_end = min(len(reference_signal) - max_positive_lag, len(reference_signal))
        #
        ## downsampling
        # step = new_fps // self.fs
        #
        ## trim and downsample
        # aligned_signals = []
        # for idx, lag in enumerate(best_lags):
        #    start_idx = global_start - lag
        #    end_idx = global_end - lag
        #
        #    start_idx = max(0, start_idx)
        #    end_idx = min(len(interpolated_signals[idx]), end_idx)
        #
        #    aligned_signal = interpolated_signals[idx][start_idx:end_idx]
        #    aligned_signals.append(aligned_signal)
        #
        #    print(f"Signal {idx}: Lag = {lag}, Start = {start_idx}, End = {end_idx}, Length = {len(aligned_signal)}")
        #
        # min_length = min(len(s) for s in aligned_signals)
        # aligned_signals = [s[:min_length:step] for s in aligned_signals]

        # print("PRINTING FINAL LENGTHS:", [len(s) for s in aligned_signals])

        # mean across the aligned signals
        # aligned_mean = np.mean(aligned_signals, axis=0)

        return best_lags, best_corrs

    def align_signals_phase(self, signals, new_fps=120):
        """
        Aligns signals using phase-based alignment after interpolation.
        Uses the signal with highest average absolute correlation to others as reference.
        
        Parameters:
        -----------
        signals : list
            List of signals to align
        new_fps : int
            Target fps for interpolation before alignment
            
        Returns:
        --------
        aligned_signals : list
            List of aligned signals
        aligned_mean : array
            Mean of aligned signals
        phase_shifts : list 
            Phase shifts applied to each signal
        correlations : list
            Correlation values between each signal and reference
        """
        # Interpolate all signals to higher fps
        interpolated_signals = [self.interpolate_signal(s, self.fs, new_fps)[0] for s in signals]

        # Find best reference signal through pairwise correlations
        n_signals = len(interpolated_signals)
        corr_matrix = np.zeros((n_signals, n_signals))

        for i in range(n_signals):
            for j in range(i + 1, n_signals):
                corr = np.corrcoef(interpolated_signals[i], interpolated_signals[j])[0, 1]
                corr_matrix[i, j] = corr
                corr_matrix[j, i] = corr

        # Average absolute correlation for each signal
        avg_abs_correlations = np.mean(np.abs(corr_matrix), axis=1)
        reference_idx = np.argmax(avg_abs_correlations)
        reference_signal = interpolated_signals[reference_idx]

        #print(
            #f"Using signal {reference_idx} as reference (avg absolute correlation: {avg_abs_correlations[reference_idx]:.3f})")

        # Get FFT of reference signal
        ref_fft = np.fft.fft(reference_signal)
        ref_phase = np.angle(ref_fft)

        phase_shifts = []
        correlations = []
        aligned_signals = []

        # Align all signals (including reference) to maintain consistent indexing
        for s_idx in range(len(interpolated_signals)):
            signal = interpolated_signals[s_idx]

            if s_idx == reference_idx:
                # Reference signal stays the same
                aligned_signals.append(signal)
                phase_shifts.append(0)
                correlations.append(1.0)
            else:
                # Get FFT and phase of current signal
                sig_fft = np.fft.fft(signal)
                sig_phase = np.angle(sig_fft)

                # Calculate phase difference
                phase_diff = ref_phase - sig_phase

                # Apply phase shift
                aligned_fft = np.abs(sig_fft) * np.exp(1j * ref_phase)
                aligned_signal = np.real(np.fft.ifft(aligned_fft))

                # Calculate correlation after alignment
                corr = np.corrcoef(reference_signal, aligned_signal)[0, 1]

                aligned_signals.append(aligned_signal)
                phase_shifts.append(np.mean(phase_diff))
                correlations.append(corr)

        # Ensure all signals have same length
        min_length = min(len(s) for s in aligned_signals)

        # Downsample back to original fps
        step = new_fps // self.fs
        aligned_signals = [s[:min_length:step] for s in aligned_signals]

        # Calculate mean of aligned signals
        aligned_mean = np.mean(aligned_signals, axis=0)

        print(f"Using signal {reference_idx} as reference (avg correlation: {avg_abs_correlations[reference_idx]:.3f})")

        return aligned_signals, aligned_mean, phase_shifts, correlations

    def huber_loss(self, theta, hr_estimates, k=1.345):
        residuals = hr_estimates - theta
        return np.sum(np.where(np.abs(residuals) <= k, 0.5 * residuals ** 2, k * np.abs(residuals) - 0.5 * k ** 2))

    # Huber loss function with reliability weights (to be measured on the dataset?)
    def weighted_huber_loss(self, theta, hr_estimates, weights, k=1.345):
        residuals = hr_estimates - theta
        return np.sum(
            weights * np.where(np.abs(residuals) <= k, 0.5 * residuals ** 2, k * np.abs(residuals) - 0.5 * k ** 2))


    def calculate_snr(self, signal):
        """
        Calculate SNR for a signal to use as a quality metric for weighting.
        Uses the ratio of power in the frequency band of interest to total power.
        
        Args:
            signal (np.array): Input signal
            
        Returns:
            float: SNR value
        """
        # Get power spectrum
        frequencies, power_spectrum = self.compute_power_spectrum(signal)

        # Define frequency bands
        hr_band_mask = (frequencies >= self.low_frequency) & (frequencies <= self.high_frequency)

        # Calculate power in HR band and total power
        hr_band_power = np.sum(power_spectrum[hr_band_mask])
        total_power = np.sum(power_spectrum)

        # Avoid division by zero
        if total_power == 0:
            return 0

        # Calculate SNR
        snr = 10 * np.log10(hr_band_power / (total_power - hr_band_power + 1e-10))

        # Normalize to [0,1] range using sigmoid
        normalized_snr = 1 / (1 + np.exp(-snr))

        return normalized_snr