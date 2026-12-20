
import numpy as np
import pywt
import numpy as np
from dtcwt.numpy import Transform1d, Pyramid



def wavelet_dwt(eegdata, levels=5, wavelet='db4'):
    X = eegdata['X'].copy()
    T, B, C, S = X.shape

    X_ = []
    for t in range(T):
        for b in range(B):
            for c in range(C):
                coeffs = pywt.wavedec(
                    X[t, b, c], wavelet, level=levels
                )

                # Reconstruct each decomposition component separately.
                for j in range(len(coeffs)):
                    selected = [
                        np.zeros_like(coef) for coef in coeffs
                    ]
                    selected[j] = coeffs[j]

                    reconstructed = pywt.waverec(
                        selected, wavelet
                    )
                    X_.append(reconstructed[:S])

    X_ = np.asarray(X_).reshape(T, B, C, levels + 1, S)
    X_ = X_.transpose(0, 1, 3, 2, 4)
    eegdata['X'] = X_.reshape(T, B * (levels + 1), C, S)

    return eegdata


def wavelet_wpd(eegdata, levels=4, wavelet='db4'):
    X = eegdata['X'].copy()
    T, B, C, S = X.shape

    X_ = []
    for t in range(T):
        for b in range(B):
            for c in range(C):
                wp = pywt.WaveletPacket(
                    data=X[t, b, c],
                    wavelet=wavelet,
                    mode='symmetric',
                    maxlevel=levels
                )

                nodes = wp.get_level(levels, order='freq')

                # Reconstruct each packet node independently.
                for node in nodes:
                    wp_selected = pywt.WaveletPacket(
                        data=None,
                        wavelet=wavelet,
                        mode='symmetric',
                        maxlevel=levels
                    )
                    wp_selected[node.path] = node.data

                    reconstructed = wp_selected.reconstruct(
                        update=False
                    )
                    X_.append(reconstructed[:S])

    n_components = 2 ** levels
    X_ = np.asarray(X_).reshape(
        T, B, C, n_components, S
    )
    X_ = X_.transpose(0, 1, 3, 2, 4)
    eegdata['X'] = X_.reshape(
        T, B * n_components, C, S
    )

    return eegdata


def wavelet_dtcwt(eegdata, levels=5):
    """
    Aplica DT-CWT ao EEG e reconstrói a aproximação
    e cada nível de detalhe separadamente.

    Entrada:
        X: (trials, bands, channels, samples)

    Saída, para uma banda de entrada:
        X: (trials, levels + 1, channels, samples)
    """
    X = np.asarray(eegdata["X"], dtype=float)
    T, B, C, S = X.shape

    transform = Transform1d()
    output = np.zeros((T, B, levels + 1, C, S), dtype=float)

    for t in range(T):
        for b in range(B):
            for c in range(C):
                signal = X[t, b, c]

                # Garantir comprimento par
                if len(signal) % 2:
                    signal = np.pad(signal, (0, 1), mode="edge")

                coeffs = transform.forward(signal, nlevels=levels)

                # Aproximação: manter o lowpass e zerar detalhes
                approx_coeffs = Pyramid(
                    coeffs.lowpass,
                    [np.zeros_like(h) for h in coeffs.highpasses],
                    coeffs.scales
                )
                approx = transform.inverse(approx_coeffs)
                output[t, b, 0, c] = approx[:S]

                # Detalhes: manter apenas um nível por reconstrução
                for level in range(levels):
                    highpasses = [
                        np.zeros_like(h) for h in coeffs.highpasses
                    ]
                    highpasses[level] = coeffs.highpasses[level]

                    detail_coeffs = Pyramid(
                        np.zeros_like(coeffs.lowpass),
                        highpasses,
                        coeffs.scales
                    )
                    detail = transform.inverse(detail_coeffs)
                    output[t, b, level + 1, c] = detail[:S]

    result = dict(eegdata)

    if B == 1:
        result["X"] = output[:, 0]
    else:
        result["X"] = output.reshape(T, B * (levels + 1), C, S)

    return result
