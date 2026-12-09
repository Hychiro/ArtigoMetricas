
import os
import re
import glob
import numpy as np
import pandas as pd

from sklearn.metrics import cohen_kappa_score


# ============================================================
# 1. CONFIGURACOES
# ============================================================

DATASETS = ['2a', '2b', 'cbcic']

RESULTS_DIR = 'results'
OUTPUT_DIR = 'results/temporal_metrics'

# False: integral literal da equacao apresentada.
# True: integral dividida pela duracao do intervalo.
NORMALIZE_INTEGRATION = False

# Casas decimais da tabela
DECIMALS = 4

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. LEITURA E CALCULO DO KAPPA
# ============================================================

METADATA_COLUMNS = ['fold', 'tmin', 'true_label']


def calculate_kappa(df):
    """
    Calcula Cohen's Kappa a partir das probabilidades
    de cada classe presentes no CSV.
    """

    class_columns = [
        col for col in df.columns
        if col not in METADATA_COLUMNS
    ]

    if len(class_columns) < 2:
        raise ValueError(
            "Nao foram encontradas colunas de probabilidades."
        )

    # Remove linhas sem informacoes completas
    df = df.dropna(
        subset=['true_label', *class_columns]
    ).copy()

    if df.empty:
        return np.nan

    # Classe prevista: maior probabilidade
    probabilities = df[class_columns].to_numpy()

    predicted_indices = np.argmax(
        probabilities,
        axis=1
    )

    predicted_labels = np.array(class_columns)[
        predicted_indices
    ]

    true_labels = df['true_label'].to_numpy()

    # Caso true_label esteja codificado como 0, 1, ...
    # converte os indices para os nomes das colunas.
    try:
        numeric_labels = true_labels.astype(float)

        valid_indices = (
            np.all(numeric_labels >= 0)
            and np.all(numeric_labels < len(class_columns))
            and np.all(numeric_labels == numeric_labels.astype(int))
        )

        if valid_indices:
            true_labels = np.array(class_columns)[
                numeric_labels.astype(int)
            ]

    except (ValueError, TypeError):
        pass

    return cohen_kappa_score(
        true_labels.astype(str),
        predicted_labels.astype(str)
    )


# ============================================================
# 3. KAPPA DA JANELA FIXA
# ============================================================

def calculate_fixed_metrics(filepath):

    df = pd.read_csv(filepath)

    kappa = calculate_kappa(df)

    time = pd.to_numeric(
        df['tmin'],
        errors='coerce'
    ).dropna().mean()

    return time, kappa


# ============================================================
# 4. CURVA KAPPA(t) DA JANELA DESLIZANTE
# ============================================================

def calculate_sliding_curve(filepath):

    df = pd.read_csv(filepath)

    df['tmin'] = pd.to_numeric(
        df['tmin'],
        errors='coerce'
    )

    df = df.dropna(subset=['tmin'])

    curve = []

    for time, group in df.groupby('tmin'):

        kappa = calculate_kappa(group)

        curve.append({
            'time': time,
            'kappa': kappa
        })

    curve = pd.DataFrame(curve)

    curve = curve.dropna(
        subset=['time', 'kappa']
    )

    curve = curve.sort_values('time')

    return curve


# ============================================================
# 5. WD-SCORE, INTEGRAL E OSCILACAO
# ============================================================

def calculate_temporal_metrics(curve):

    if len(curve) < 2:
        raise ValueError(
            "A curva precisa ter pelo menos dois pontos."
        )

    times = curve['time'].to_numpy(dtype=float)
    kappas = curve['kappa'].to_numpy(dtype=float)

    # --------------------------------------------------------
    # Window-Delay Score
    # --------------------------------------------------------

    max_index = np.argmax(kappas)

    wd_time = times[max_index]
    wd_score = kappas[max_index]

    # --------------------------------------------------------
    # Integral de desempenho
    # Int = integral de kappa(t) dt
    # --------------------------------------------------------

    integration = np.trapezoid(
        kappas,
        x=times
    )

    duration = times[-1] - times[0]

    normalized_integration = (
        integration / duration
        if duration > 0
        else np.nan
    )

    if NORMALIZE_INTEGRATION:
        integration = normalized_integration

    # --------------------------------------------------------
    # Oscilacao
    # Osc = integral |dkappa(t)/dt| dt
    #
    # Pela aproximacao em segmentos lineares:
    # Osc = soma |kappa[i+1] - kappa[i]|
    # --------------------------------------------------------

    oscillation = np.sum(
        np.abs(np.diff(kappas))
    )

    return {
        'wd_time': wd_time,
        'wd_score': wd_score,
        'integration': integration,
        'raw_integration': np.trapezoid(
            kappas,
            x=times
        ),
        'normalized_integration': normalized_integration,
        'oscillation': oscillation,
    }


# ============================================================
# 6. IDENTIFICACAO DOS ARQUIVOS
# ============================================================

def get_subject_files(dataset, window_type):

    directory = (
        f'{RESULTS_DIR}/{dataset}/{window_type}'
    )

    pattern = os.path.join(
        directory,
        '*_subject_*_window_2_00.csv'
    )

    files = glob.glob(pattern)

    subject_files = {}

    for filepath in files:

        filename = os.path.basename(filepath)

        match = re.match(
            r'(.+)_subject_(\d+)_',
            filename
        )

        if match is None:
            continue

        model = match.group(1)
        subject = int(match.group(2))

        subject_files[(model, subject)] = filepath

    return subject_files


# ============================================================
# 7. PROCESSAMENTO DE CADA DATASET
# ============================================================

def process_dataset(dataset):

    print(f'\nProcessando dataset: {dataset}')

    fixed_files = get_subject_files(
        dataset,
        'fixed'
    )

    sliding_files = get_subject_files(
        dataset,
        'sliding'
    )

    # Apenas combinacoes que possuem os dois resultados
    common_keys = sorted(
        set(fixed_files.keys())
        & set(sliding_files.keys())
    )

    if not common_keys:
        print(
            f'Nenhum resultado encontrado para {dataset}.'
        )
        return

    subject_results = []

    for model, subject in common_keys:

        print(
            f'Modelo: {model} | Sujeito: {subject}'
        )

        # ----------------------------------------------------
        # Janela fixa
        # ----------------------------------------------------

        fixed_time, fixed_kappa = calculate_fixed_metrics(
            fixed_files[(model, subject)]
        )

        # ----------------------------------------------------
        # Janela deslizante
        # ----------------------------------------------------

        curve = calculate_sliding_curve(
            sliding_files[(model, subject)]
        )

        temporal_metrics = calculate_temporal_metrics(
            curve
        )

        # ----------------------------------------------------
        # Armazenamento
        # ----------------------------------------------------

        subject_results.append({
            'model': model,
            'subject': subject,

            'fixed_time': fixed_time,
            'fixed_kappa': fixed_kappa,

            **temporal_metrics
        })

    results = pd.DataFrame(subject_results)

    # Salva resultados individuais por sujeito
    results.to_csv(
        f'{OUTPUT_DIR}/{dataset}_subject_metrics.csv',
        index=False
    )

    # ========================================================
    # 8. MEDIA ENTRE SUJEITOS
    # ========================================================

    summary = (
        results
        .groupby('model')
        .agg({
            'fixed_time': 'mean',
            'fixed_kappa': 'mean',
            'wd_time': 'mean',
            'wd_score': 'mean',
            'integration': 'mean',
            'raw_integration': 'mean',
            'normalized_integration': 'mean',
            'oscillation': 'mean',
        })
        .reset_index()
    )

    summary.to_csv(
        f'{OUTPUT_DIR}/{dataset}_summary.csv',
        index=False
    )

    # ========================================================
    # 9. GERACAO DA TABELA LATEX
    # ========================================================

    latex = []

    latex.append(r'\begin{table}[ht]')
    latex.append(r'    \centering')
    latex.append(
        rf'    \caption{{Average temporal results for dataset {dataset}.}}'
    )
    latex.append(
        rf'    \label{{tab:{dataset}_temporal_results}}'
    )
    latex.append('')
    latex.append(r'    \renewcommand{\arraystretch}{1.2}')
    latex.append(r'    \begin{adjustbox}{max width=\columnwidth}')
    latex.append('')
    latex.append(r'    \begin{tabular}{ccccc}')
    latex.append(r'        \hline')
    latex.append(
        r'        \textbf{Model} & '
        r'\textbf{Kappa (t,s)} & '
        r'\textbf{WD-Score (t,s)} & '
        r'\textbf{Integration} & '
        r'\textbf{Oscillation} \\'
    )
    latex.append(r'        \hline')

    for _, row in summary.iterrows():

        fixed = (
            f"({row['fixed_time']:.{DECIMALS}f}, "
            f"{row['fixed_kappa']:.{DECIMALS}f})"
        )

        wd = (
            f"({row['wd_time']:.{DECIMALS}f}, "
            f"{row['wd_score']:.{DECIMALS}f})"
        )

        integration = (
            f"{row['integration']:.{DECIMALS}f}"
        )

        oscillation = (
            f"{row['oscillation']:.{DECIMALS}f}"
        )

        latex.append(
            f"        {row['model']} & "
            f"{fixed} & "
            f"{wd} & "
            f"{integration} & "
            f"{oscillation} \\\\"
        )

    latex.append(r'        \hline')
    latex.append(r'    \end{tabular}')
    latex.append(r'    \end{adjustbox}')
    latex.append(r'\end{table}')

    latex_text = '\n'.join(latex)

    with open(
        f'{OUTPUT_DIR}/{dataset}_table.tex',
        'w',
        encoding='utf-8'
    ) as file:
        file.write(latex_text)

    print(
        f'\nTabela LaTeX gerada: '
        f'{OUTPUT_DIR}/{dataset}_table.tex'
    )


# ============================================================
# 10. EXECUCAO
# ============================================================

for dataset in DATASETS:
    process_dataset(dataset)

print('\nAnalise temporal finalizada!')
