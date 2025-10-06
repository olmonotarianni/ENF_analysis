import numpy as np
import scipy.io.wavfile as wavfile
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import subprocess
import platform


@dataclass
class AudioData:
    """Container for audio data and metadata."""
    signal: np.ndarray
    sample_rate: int
    duration: float
    num_channels: int
    bit_depth: int
    filepath: Path
    is_normalized: bool
    
    def __repr__(self):
        norm_str = "normalized" if self.is_normalized else "raw"
        return (f"AudioData({self.duration:.1f}s, {self.sample_rate}Hz, "
                f"{self.num_channels}ch, {self.bit_depth}bit, {norm_str})")


class AudioReader:
    
    def read(self, filepath: str, normalize: bool = True) -> AudioData:
        """
        Read audio file.
        
        Args:
            filepath: Path to audio file
            normalize: If True, normalize to [-1, 1] float64. If False, keep raw integers.
            
        Returns:
            AudioData object
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Audio file not found: {filepath}")
        
        sample_rate, signal = wavfile.read(filepath)
        
        bit_depth = self._get_bit_depth(signal.dtype)
        num_channels = 1 if signal.ndim == 1 else signal.shape[1]
        duration = len(signal) / sample_rate
        
        if normalize:
            signal = self._normalize_signal(signal)
        
        return AudioData(
            signal=signal,
            sample_rate=sample_rate,
            duration=duration,
            num_channels=num_channels,
            bit_depth=bit_depth,
            filepath=filepath,
            is_normalized=normalize
        )
    
    def _get_bit_depth(self, dtype: np.dtype) -> int:
        """Determine bit depth from numpy dtype."""
        dtype_map = {
            np.int16: 16,
            np.int32: 32,
            np.uint8: 8,
            np.float32: 32,
            np.float64: 64
        }
        return dtype_map.get(dtype, 16)
    
    def _normalize_signal(self, signal: np.ndarray) -> np.ndarray:
        """Normalize signal to float64 in range [-1, 1]."""
        if signal.dtype == np.int16:
            return signal.astype(np.float64) / 32768.0
        elif signal.dtype == np.int32:
            return signal.astype(np.float64) / 2147483648.0
        elif signal.dtype == np.uint8:
            return (signal.astype(np.float64) - 128) / 128.0
        elif signal.dtype in [np.float32, np.float64]:
            return signal.astype(np.float64)
        else:
            return signal.astype(np.float64) / 32768.0
    
    def get_mono(self, audio_data: AudioData) -> np.ndarray:
        """Convert to mono by averaging channels."""
        if audio_data.num_channels == 1:
            return audio_data.signal
        return np.mean(audio_data.signal, axis=1)
    
    def get_segment(self, audio_data: AudioData, 
                    start_time: float, end_time: float) -> np.ndarray:
        """Extract time segment."""
        start_sample = int(start_time * audio_data.sample_rate)
        end_sample = int(end_time * audio_data.sample_rate)
        start_sample = max(0, start_sample)
        end_sample = min(len(audio_data.signal), end_sample)
        
        if audio_data.num_channels == 1:
            return audio_data.signal[start_sample:end_sample]
        return audio_data.signal[start_sample:end_sample, :]
    
    def play(self, audio_data: AudioData, start_time: float = 0, 
             duration: Optional[float] = None):
        """
        Play audio using system audio player.
        
        Args:
            audio_data: AudioData to play
            start_time: Start time in seconds
            duration: Duration to play (None = play all from start_time)
        """
        try:
            import sounddevice as sd
            
            signal = self.get_mono(audio_data) if audio_data.num_channels > 1 else audio_data.signal
            
            # Normalize if not already normalized
            if not audio_data.is_normalized:
                if signal.dtype == np.int16:
                    signal = signal.astype(np.float64) / 32768.0
                elif signal.dtype == np.int32:
                    signal = signal.astype(np.float64) / 2147483648.0
            
            start_sample = int(start_time * audio_data.sample_rate)
            if duration is not None:
                end_sample = start_sample + int(duration * audio_data.sample_rate)
                signal = signal[start_sample:end_sample]
            else:
                signal = signal[start_sample:]
            
            print(f"▶️  Playing {audio_data.filepath.name} "
                  f"({len(signal)/audio_data.sample_rate:.1f}s)...")
            sd.play(signal, audio_data.sample_rate)
            sd.wait()
            print("✓ Playback complete")
            
        except ImportError:
            print("⚠️  Install sounddevice for audio playback: pip install sounddevice")
        except Exception as e:
            print(f"❌ Playback error: {e}")


def read_audio(filepath: str, normalize: bool = True) -> AudioData:
    """Convenience function to read audio file."""
    reader = AudioReader()
    return reader.read(filepath, normalize=normalize)