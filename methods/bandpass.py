import numpy as np
from scipy import signal

def bandpass_conv(
    eegdata,
    low_cut=4,
    high_cut=40,
    transition=None,
    window_type='hamming',
    kind='same'
):
    """
    Band-pass FIR filter by convolution.

    Parameters
    ----------
    eegdata : dict
        Dictionary containing:
            eegdata['X'] : EEG data (..., time)
            eegdata['sfreq'] : sampling frequency (Hz)

    low_cut : float
        Lower cutoff frequency (Hz)

    high_cut : float
        Upper cutoff frequency (Hz)

    transition : float or list
        Transition bandwidth (Hz). If None, uses half of passband width.

    window_type : {'hamming', 'blackman'}

    kind : {'same', 'full', 'valid'}

    Returns
    -------
    output : dict
        Copy of eegdata with filtered signals.
    """

    X = eegdata['X'].copy()
    fs = eegdata['sfreq']

    original_shape = X.shape
    X = X.reshape((-1, original_shape[-1]))

    # ----------------------------------------------------------
    # Transition bandwidth
    # ----------------------------------------------------------

    if transition is None:
        transition = (high_cut - low_cut) / 2

    if np.isscalar(transition):
        transition = [transition, transition]

    # ----------------------------------------------------------
    # Filter lengths
    # ----------------------------------------------------------
    NL = int(np.ceil(4 * fs / transition[0]))
    NH = int(np.ceil(4 * fs / transition[1]))

    # odd lengths
    if NL % 2 == 0:
        NL += 1

    if NH % 2 == 0:
        NH += 1
    # ----------------------------------------------------------
    # Windows
    # ----------------------------------------------------------

    if window_type.lower() == 'hamming':
        winL = np.hamming(NL)
        winH = np.hamming(NH)

    elif window_type.lower() == 'blackman':
        winL = np.blackman(NL)
        winH = np.blackman(NH)

    else:
        raise ValueError("window_type must be 'hamming' or 'blackman'")

    # ----------------------------------------------------------
    # Low-pass
    # ----------------------------------------------------------

    nH = np.arange(NH) - (NH - 1) / 2
    fc = high_cut / fs

    hlpf = 2 * fc * np.sinc(2 * fc * nH)
    hlpf *= winH
    hlpf /= np.sum(hlpf)

    # ----------------------------------------------------------
    # High-pass (spectral inversion)
    # ----------------------------------------------------------

    nL = np.arange(NL) - (NL - 1) / 2
    fc = low_cut / fs
    
    hhpf = 2 * fc * np.sinc(2 * fc * nL)
    hhpf *= winL
    hhpf /= np.sum(hhpf)

    hhpf = -hhpf
    hhpf[(NL - 1) // 2] += 1

    # ----------------------------------------------------------
    # Band-pass kernel
    # ----------------------------------------------------------
    kernel = np.convolve(hlpf, hhpf)

    # ----------------------------------------------------------
    # Filtering
    # ----------------------------------------------------------

    filtered = np.empty_like(X)

    for i in range(X.shape[0]):
        filtered[i] = np.convolve(
            X[i],
            kernel,
            mode=kind
        )

    filtered = filtered.reshape(original_shape)

    output = eegdata.copy()
    output['X'] = filtered

    return output




def bandpass_conv_kernel(
        eegdata,
        kernel,
        kind='same'
    ):
    """
    Band-pass FIR filtering by convolution.

    Parameters
    ----------
    eegdata : dict
        Dictionary containing:
            eegdata['X']
            eegdata['sfreq']

    kernel : ndarray
        The filter kernel.

    kind : str
        'same', 'full', or 'valid'

    Returns
    -------
    filtered : ndarray
        Filtered EEG data with the same dimensions as input (if kind='same').
    """
    data = eegdata.copy()
    X = data['X']
    fs = data['sfreq']


    # -----------------------------------------
    # Design Kernel filter
    # -----------------------------------------
    h = kernel

    # -----------------------------------------
    # Allocate output
    # -----------------------------------------
    filtered = np.zeros_like(X)
    # -----------------------------------------
    # Apply convolution
    # -----------------------------------------
    if X.ndim == 4:

        n_trials, n_samples, n_channels, _ = X.shape

        for trial in range(n_trials):
            for sample in range(n_samples):
                for ch in range(n_channels):

                    filtered[trial, sample, ch] = signal.convolve(
                        X[trial, sample, ch],
                        h,
                        mode=kind
                    )

    elif X.ndim == 3:

        n_trials, n_channels, _ = X.shape

        for trial in range(n_trials):
            for ch in range(n_channels):

                filtered[trial, ch] = signal.convolve(
                    X[trial, ch],
                    h,
                    mode=kind
                )
    else:
        raise ValueError("Input data must be a 3D or 4D array.")
    data['X'] = filtered 
    return data



import numpy as np


def filterbank_conv(
    eegdata,
    bands=None,
    transition=None,
    window_type='hamming',
    kind='same'
):
    """
    Filterbank FIR using windowed-sinc convolution.

    Parameters
    ----------
    eegdata : dict
        Dictionary containing:
            eegdata['X']: EEG with shape (T, B, C, S)
            eegdata['sfreq']: sampling frequency (Hz)

    bands : list of tuple or None
        Frequency bands, e.g. [(4, 8), (8, 12), ..., (36, 40)].
        If None, uses nine bands from 4 to 40 Hz.

    transition : float, list, tuple or None
        Transition bandwidth in Hz. A scalar applies to both
        cutoff transitions. A pair specifies [low, high].
        If None, uses half the passband width for each band.

    window_type : {'hamming', 'blackman'}
        FIR window type.

    kind : {'same', 'full', 'valid'}
        Convolution mode. 'same' preserves the original time length.

    Returns
    -------
    dict
        Copy of eegdata with filtered X.
        For kind='same', output shape is
        (T, B * len(bands), C, S).
    """

    X = np.asarray(eegdata['X'])
    fs = float(eegdata['sfreq'])

    if X.ndim != 4:
        raise ValueError("X must have shape (T, B, C, S).")

    if fs <= 0:
        raise ValueError("sfreq must be positive.")

    if kind not in ('same', 'full', 'valid'):
        raise ValueError("kind must be 'same', 'full' or 'valid'.")

    if bands is None:
        bands = [
            (4, 8), (8, 12), (12, 16),
            (16, 20), (20, 24), (24, 28),
            (28, 32), (32, 36), (36, 40)
        ]

    bands = list(bands)

    if not bands:
        raise ValueError("bands must contain at least one band.")

    nyquist = fs / 2

    for low_cut, high_cut in bands:
        if not (0 < low_cut < high_cut < nyquist):
            raise ValueError(
                f"Invalid band ({low_cut}, {high_cut}). "
                f"Require 0 < low_cut < high_cut < {nyquist} Hz."
            )

    if window_type.lower() == 'hamming':
        window_fn = np.hamming
    elif window_type.lower() == 'blackman':
        window_fn = np.blackman
    else:
        raise ValueError(
            "window_type must be 'hamming' or 'blackman'."
        )

    T, B, C, S = X.shape
    filtered_bands = []

    # Process each frequency band independently.
    for low_cut, high_cut in bands:

        band_transition = transition
        if band_transition is None:
            band_transition = (high_cut - low_cut) / 2

        if np.isscalar(band_transition):
            trans_low = trans_high = float(band_transition)
        else:
            if len(band_transition) != 2:
                raise ValueError(
                    "transition must be a scalar or a pair."
                )
            trans_low, trans_high = map(float, band_transition)

        if trans_low <= 0 or trans_high <= 0:
            raise ValueError("Transition bandwidths must be positive.")

        # Filter lengths: odd values ensure a central coefficient.
        NL = int(np.ceil(4 * fs / trans_low))
        NH = int(np.ceil(4 * fs / trans_high))

        NL += (NL % 2 == 0)
        NH += (NH % 2 == 0)

        # Low-pass filter.
        nH = np.arange(NH) - (NH - 1) / 2
        fc_high = high_cut / fs

        h_lowpass = 2 * fc_high * np.sinc(2 * fc_high * nH)
        h_lowpass *= window_fn(NH)
        h_lowpass /= np.sum(h_lowpass)

        # High-pass filter by spectral inversion.
        nL = np.arange(NL) - (NL - 1) / 2
        fc_low = low_cut / fs

        h_highpass = 2 * fc_low * np.sinc(2 * fc_low * nL)
        h_highpass *= window_fn(NL)
        h_highpass /= np.sum(h_highpass)

        h_highpass = -h_highpass
        h_highpass[(NL - 1) // 2] += 1

        # Band-pass kernel.
        kernel = np.convolve(h_lowpass, h_highpass)

        # Filter each trial, input band and channel.
        signals = X.reshape(-1, S)
        filtered = []

        for signal in signals:
            if kind == 'same':
                # Explicit cropping guarantees exactly S samples,
                # even if the kernel is longer than the signal.
                full = np.convolve(signal, kernel, mode='full')
                start = (len(kernel) - 1) // 2
                result = full[start:start + S]

            elif kind == 'full':
                result = np.convolve(signal, kernel, mode='full')

            else:  # valid
                result = np.convolve(signal, kernel, mode='valid')

            filtered.append(result)

        filtered = np.stack(filtered, axis=0)

        if kind == 'same':
            filtered = filtered.reshape(T, B, C, S)
        else:
            filtered = filtered.reshape(T, B, C, -1)

        filtered_bands.append(filtered)

    # Concatenate filtered bands along the band axis.
    X_filterbank = np.concatenate(filtered_bands, axis=1)

    output = eegdata.copy()
    output['X'] = X_filterbank
    output['filterbank_bands'] = bands

    return output
