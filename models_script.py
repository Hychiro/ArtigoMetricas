import sys
import os
import time
import numpy as np
import pandas as pd

from bciflow.datasets.bciciv2a import bciciv2a
from bciflow.datasets.bciciv2b import bciciv2b
from bciflow.datasets.cbcic import cbcic

from bciflow.modules.core.kfold import kfold
from bciflow.modules.tf import (
    filterbank,
    cubic_resample,
    fft_resample,
    EMD
)
from bciflow.modules.tf.bandpass import chebyshevII
from bciflow.modules.sf.csp import csp
from bciflow.modules.fe.logpower import logpower
from bciflow.modules.fs import MIBIF
from bciflow.modules.analysis.metric_functions import kappa

from methods.eegnet import Eegnet
from methods.bandpass import bandpass_conv, filterbank_conv
from methods.ea import ea
from methods.stft import stft_transform
from methods.wavelet import wavelet_dwt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as lda


# ============================================================
# 1. CONFIGURACOES
# ============================================================

if len(sys.argv) < 2:
    raise ValueError("Informe o identificador do modelo.")

model = sys.argv[1].upper()

print(f"\nIniciando modelo: {model}", flush=True)


# ============================================================
# 2. DEFINICAO DOS METODOS
# ============================================================

resampling = {
    'N': None,
    'C': (cubic_resample, {'new_sfreq': 128.0}),
    'F': (fft_resample, {'new_sfreq': 128.0}),
}

temporal = {
    'H': (chebyshevII, {}),
    'C': (bandpass_conv, {}),
    'E': (EMD, {}), # EMD com problema
    'W': (wavelet_dwt, {}),
    'F': (filterbank, {'kind_bp': 'chebyshevII'}),
    'V': (filterbank_conv, {}),
    'S': (stft_transform, {}),
    'N': None,
}

spatial = {
    'C': (csp, {}),
    'N': None,
    'E': (ea, {}), #EA com proplema com todos por conta de um source
}

classifier = {
    'L': 'LDA',
    'E': 'EEGNet',
}


# ============================================================
# 3. VALIDACAO DO MODELO
# ============================================================

if len(model) != 4:
    raise ValueError(f"Modelo invalido: {model}")

r, t, s, cl = model

if r not in resampling or t not in temporal:
    raise ValueError(f"Configuracao desconhecida: {model}")

if s not in spatial or cl not in classifier:
    raise ValueError(f"Configuracao desconhecida: {model}")

if r != 'N' and cl != 'E':
    raise ValueError(
        "Reamostragem permitida somente com EEGNet."
    )

if temporal[t] is None and t != 'N':
    raise NotImplementedError(
        f"Metodo temporal {t} ainda nao implementado."
    )

if spatial[s] is None and s != 'N':
    raise NotImplementedError(
        f"Metodo espacial {s} ainda nao implementado."
    )

if cl == 'E' and s != 'N':
    raise ValueError(
        "EEGNet deve utilizar N na etapa espacial."
    )


# ============================================================
# 4. CONSTRUCAO DO PIPELINE
# ============================================================

def build_pipeline():

    pre_folding = {}
    pos_folding = {}

    # Reamostragem
    if resampling[r] is not None:
        function, params = resampling[r]
        pre_folding['tf1'] = (function, params)

    # Filtragem temporal
    if temporal[t] is not None:
        function, params = temporal[t]

        params = params.copy()

        # STFT: utiliza a frequência de amostragem atual
        # STFT: ajusta a frequência de amostragem e a resolução temporal
        if t == 'S':
            params['nperseg'] = 16
            params['noverlap'] = 8
            if r != 'N':
                 params['sfreq'] = 128.0

        key = 'tf2' if r != 'N' else 'tf'
        pre_folding[key] = (function, params)

    # Filtragem espacial
    if spatial[s] is not None:
        function, params = spatial[s]
        pos_folding['sf'] = (function(), params)

    # Extração, Seleção de Features e Classificador
    if cl == 'L':
        pos_folding['fe'] = (logpower, {'flating': True})
        if t in ['E','F','V']:
            pos_folding['fs'] = (MIBIF(8, clf=lda()), {})
        pos_folding['clf'] = (lda(), {})

    elif cl == 'E':
        pos_folding['clf'] = (Eegnet(), {})

    return pre_folding, pos_folding


# ============================================================
# 5. DATASETS
# ============================================================

datasets = {
    '2b': {
        'function': bciciv2b,
        'path': (
            'C:/Users/Hychiro/Documents/Ufjf/bci/'
            'testes no codigo do bciflow/Data/2b'
        ),
        'max_subjects': 9,
        'start_range': (0, 2.0),
        'test_range': (-2, 2.0),
    },

    '2a': {
        'function': bciciv2a,
        'path': (
            'C:/Users/Hychiro/Documents/Ufjf/bci/'
            'testes no codigo do bciflow/Data/2a'
        ),
        'max_subjects': 9,
        'start_range': (0, 2.0),
        'test_range': (-2, 2.0),
    },

    'cbcic': {
        'function': cbcic,
        'path': 'C:/Users/Hychiro/Documents/Ufjf/bci/'
                    'testes no codigo do bciflow/Data/cbcic',
        'max_subjects': 10,
        'start_range': (0, 3.0),
        'test_range': (-2, 3.0),
    },
}


# ============================================================
# 6. CONFIGURACOES DAS JANELAS
# ============================================================

WINDOW_SIZE = 2.0

def get_window_config(dataset_name, cue_start):

    info = datasets[dataset_name]

    # Janela fixa: 2 segundos, iniciando 0.5 s após o cue
    fixed = {
        'name': 'fixed',
        'start_window': np.array([cue_start + 0.5]),
        'start_test_window': None,
    }

    # Janela deslizante
    start_min, start_max = info['start_range']
    test_min, test_max = info['test_range']

    sliding = {
        'name': 'sliding',
        'start_window': np.round(
            cue_start + np.arange(start_min, start_max + 0.05, 0.1),
            1
        ),
        'start_test_window': np.round(
            cue_start + np.arange(test_min, test_max + 0.05, 0.1),
            1
        ),
    }

    return [fixed, sliding]


# ============================================================
# 7. EXECUCAO
# ============================================================

for dataset_name, info in datasets.items():

    print(f"\n{'=' * 60}", flush=True)
    print(f"Dataset: {dataset_name}", flush=True)
    print(f"{'=' * 60}", flush=True)

    dataset_function = info['function']
    path = info['path']
    max_subjects = info['max_subjects']

    for window_config_name in ['fixed']:#, 'sliding']:

        print(
            f"\nConfiguracao de janela: {window_config_name}",
            flush=True
        )

        accuracies = []
        time_used = []

        for subject in range(1, max_subjects + 1):

            print(
                f"\nModelo {model} | Dataset {dataset_name} | "
                f"Subject {subject} | Janela {window_config_name}",
                flush=True
            )

            start_time = time.time()

            # ------------------------------------------------
            # Carregamento do dataset
            # ------------------------------------------------

            if path is None:
                data = dataset_function(subject=subject)
            else:
                data = dataset_function(
                    subject=subject,
                    path=path,
                    labels=['left-hand', 'right-hand']
                )

            cue_start = data['events']['cue'][0]

            pre_folding, pos_folding = build_pipeline()

            # ------------------------------------------------
            # Configuracao da janela
            # ------------------------------------------------

            window_configs = get_window_config(
                dataset_name,
                cue_start
            )

            config = next(
                item for item in window_configs
                if item['name'] == window_config_name
            )

            start_window = config['start_window']
            start_test_window = config['start_test_window']

            print(
                f"Start window: {start_window}",
                flush=True
            )

            if start_test_window is not None:
                print(
                    f"Start test window: {start_test_window}",
                    flush=True
                )

            # ------------------------------------------------
            # Execucao do K-fold
            # ------------------------------------------------

            kfold_args = {
                'target': data,
                'start_window': start_window,
                'window_size': WINDOW_SIZE,
                'pre_folding': pre_folding,
                'pos_folding': pos_folding,
            }

            if start_test_window is not None:
                kfold_args['start_test_window'] = start_test_window

            results = kfold(**kfold_args)

            # ------------------------------------------------
            # Avaliacao
            # ------------------------------------------------

            acc = kappa(results)

            elapsed = time.time() - start_time

            accuracies.append(acc)
            time_used.append(elapsed)

            print(
                f"kappa: {acc:.4f} | "
                f"Time: {elapsed:.2f}s",
                flush=True
            )

            # ------------------------------------------------
            # Salvamento dos resultados individuais
            # ------------------------------------------------

            output_dir = (
                f'results/{dataset_name}/{window_config_name}'
            )

            os.makedirs(output_dir, exist_ok=True)

            if window_config_name == 'fixed':
                window_description = 'start_0_50'
            else:
                window_description = (
                    f'start_{info["start_range"][0]:.2f}_'
                    f'{info["start_range"][1]:.2f}_step_0_10'
                )

            filename = (
                f'{output_dir}/{model}_subject_{subject}_'
                f'{window_description}_window_2_00.csv'
            )

            results.to_csv(
                filename,
                index=False,
                columns=[
                    'fold',
                    'tmin',
                    'true_label',
                    *data['y_dict'].keys()
                ]
            )

        # ====================================================
        # 8. RESUMO DE ACURACIA
        # ====================================================

        summary_dir = 'results/tables_and_graphs'
        os.makedirs(summary_dir, exist_ok=True)

        summary = pd.DataFrame({
            'subject': range(1, max_subjects + 1),
            'kappa': accuracies,
            'time_seconds': time_used,
        })

        summary.to_csv(
            f'{summary_dir}/{dataset_name}_{model}_'
            f'{window_config_name}_kappa.csv',
            index=False
        )

        # ====================================================
        # 9. RESUMO DE TEMPOS
        # ====================================================

        total_time = sum(time_used)
        time_per_subject = total_time / len(time_used)

        # time_summary = pd.DataFrame({
        #     'subject': [
        #         *range(1, max_subjects + 1),
        #         'total_time',
        #         'time_per_subject'
        #     ],
        #     'time_seconds': [
        #         *time_used,
        #         total_time,
        #         time_per_subject
        #     ]
        # })

        # times_dir = f'{summary_dir}/times'
        # os.makedirs(times_dir, exist_ok=True)

        # time_summary.to_csv(
        #     f'{times_dir}/{dataset_name}_{model}_'
        #     f'{window_config_name}_time_data.csv',
        #     index=False
        # )

        print(
            f"\nModelo {model} finalizado no dataset "
            f"{dataset_name}, janela {window_config_name}.",
            flush=True
        )


print(
    f"\nModelo {model}: todos os datasets e janelas finalizados!",
    flush=True
)