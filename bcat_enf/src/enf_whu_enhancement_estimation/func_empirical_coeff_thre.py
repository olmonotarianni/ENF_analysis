import numpy as np

def func_empirical_coeff_thre(signal_length: int, repeat_time: int) -> float:
    """
    Compute empirical threshold for correlation of random signals.

    Args:
        signal_length: length of each random signal
        repeat_time: number of random trials

    Returns:
        Maximum correlation coefficient observed
    """
    temp_coeff = np.zeros(repeat_time)

    for i in range(repeat_time):
        x = np.random.randn(signal_length)
        y = np.random.randn(signal_length)
        temp = np.corrcoef(x, y)  # 2x2 correlation matrix
        temp_coeff[i] = temp[0, 1]  # off-diagonal correlation

    thre = np.max(temp_coeff)
    return thre
