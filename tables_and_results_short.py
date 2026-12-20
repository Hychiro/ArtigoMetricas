
import os
import glob
import re
import numpy as np
import pandas as pd

from sklearn.metrics import cohen_kappa_score


# ============================================================
# 1. CONFIGURACOES
# ============================================================

DATASETS = ['2a', '2b', 'cbcic']

RESULTS_DIR = 'results'
OUTPUT_DIR = 'results/temporal_metrics'

DECIMALS = 4

os.makedirs(OUTPUT_DIR, exist_ok=True)

METADATA_COLUMNS = ['fold', 'tmin', 'true_label']


# ============================================================
# 2. CALCULO DO KAPPA
# ============================================================

def calculate_kappa(df):

    class_columns = [
        col for col in df.columns
        if col not in METADATA_COLUMNS
    ]

    df = df.dropna(
        subset=['true_label', *class_columns]
    ).copy()

    if df.empty:
        return np.nan

    probabilities = df[class_columns].to_numpy()

    predicted_labels = np.array(class_columns)[
        np.argmax(probabilities, axis=1)
    ]

    true_labels = df['true_label'].to_numpy()

    # Conversao de labels numericos para nomes das classes
    try:
        numeric_labels = true_labels.astype(float)

        if (
            np.all(numeric_labels >= 0)
            and np.all(numeric_labels < len(class_columns))
            and np.all(numeric_labels == numeric_labels.astype(int))
        ):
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
# 3. IDENTIFICACAO DOS ARQUIVOS FIXED
# ============================================================

def get_subject_files(dataset):

    directory = f'{RESULTS_DIR}/{dataset}/fixed'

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
# 4. PROCESSAMENTO
# ============================================================

def process_dataset(dataset):

    print(f'\nProcessando dataset: {dataset}')

    files = get_subject_files(dataset)

    if not files:
        print(f'Nenhum resultado encontrado para {dataset}.')
        return

    subject_results = []

    for (model, subject), filepath in sorted(files.items()):

        print(f'Modelo: {model} | Sujeito: {subject}')

        df = pd.read_csv(filepath)

        kappa = calculate_kappa(df)

        time = pd.to_numeric(
            df['tmin'],
            errors='coerce'
        ).mean()

        subject_results.append({
            'model': model,
            'subject': subject,
            'fixed_time': time,
            'fixed_kappa': kappa
        })

    results = pd.DataFrame(subject_results)

    # Resultados individuais
    results.to_csv(
        f'{OUTPUT_DIR}/{dataset}_subject_metrics.csv',
        index=False
    )

    # ========================================================
    # 5. MEDIA ENTRE SUJEITOS
    # ========================================================

    summary = (
        results
        .groupby('model')
        .agg({
            'fixed_time': 'mean',
            'fixed_kappa': 'mean'
        })
        .reset_index()
    )

    summary.to_csv(
        f'{OUTPUT_DIR}/{dataset}_summary.csv',
        index=False
    )

    # ========================================================
    # 6. TABELA LATEX
    # ========================================================

    latex = []

    latex.append(r'\begin{table}[ht]')
    latex.append(r'    \centering')
    latex.append(
        rf'    \caption{{Average results for dataset {dataset}.}}'
    )
    latex.append(
        rf'    \label{{tab:{dataset}_fixed_results}}'
    )
    latex.append('')
    latex.append(r'    \renewcommand{\arraystretch}{1.2}')
    latex.append(r'    \begin{tabular}{ccc}')
    latex.append(r'        \hline')
    latex.append(
        r'        \textbf{Model} & '
        r'\textbf{Time (s)} & '
        r'\textbf{Kappa} \\'
    )
    latex.append(r'        \hline')

    for _, row in summary.iterrows():

        latex.append(
            f"        {row['model']} & "
            f"{row['fixed_time']:.{DECIMALS}f} & "
            f"{row['fixed_kappa']:.{DECIMALS}f} \\\\"
        )

    latex.append(r'        \hline')
    latex.append(r'    \end{tabular}')
    latex.append(r'\end{table}')

    latex_text = '\n'.join(latex)

    with open(
        f'{OUTPUT_DIR}/{dataset}_table.tex',
        'w',
        encoding='utf-8'
    ) as file:
        file.write(latex_text)

    print(f'Tabela LaTeX gerada para {dataset}.')


# ============================================================
# 7. EXECUCAO
# ============================================================

for dataset in DATASETS:
    process_dataset(dataset)

print('\nAnalise fixed finalizada!')
