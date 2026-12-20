
import numpy as np
from scipy.signal import stft


def stft_transform(
    eegdata,
    sfreq=250,
    nperseg=128,
    noverlap=64,
    nfft=None,
    window='hann'
):
    X = eegdata['X'].copy()
    T, B, C, S = X.shape

    if sfreq <= 0:
        raise ValueError("sfreq deve ser positivo.")

    if not 0 < nperseg <= S:
        raise ValueError("nperseg deve estar entre 1 e o número de amostras.")

    if not 0 <= noverlap < nperseg:
        raise ValueError("noverlap deve estar entre 0 e nperseg - 1.")

    if nfft is not None and nfft < nperseg:
        raise ValueError("nfft deve ser maior ou igual a nperseg.")

    # Calcula a STFT ao longo do eixo temporal.
    # Entrada: (T, B, C, S)
    # Saída complexa: (T, B, C, frequências, frames)
    _, times, Zxx = stft(
        X,
        fs=sfreq,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        axis=-1,
        boundary='zeros',
        padded=True
    )

    # Potência do espectrograma.
    power = np.abs(Zxx) ** 2

    # Organiza frequências e frames como novas bandas.
    # (T, B, C, F, Frames)
    # -> (T, B*F, C, Frames)
    T, B, C, F, Frames = power.shape

    X_stft = power.transpose(0, 1, 3, 2, 4)
    X_stft = X_stft.reshape(T, B * F, C, Frames)

    eegdata['X'] = X_stft.astype(np.float32)

    # Metadados úteis para interpretar o resultado.
    eegdata['stft_frequencies'] = np.fft.rfftfreq(
        nfft if nfft is not None else nperseg,
        d=1.0 / sfreq
    )
    eegdata['stft_times'] = times

    return eegdata
