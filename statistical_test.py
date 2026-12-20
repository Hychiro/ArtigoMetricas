
import numpy as np
import pandas as pd

from pathlib import Path
from scipy import stats
import scikit_posthocs as sp


# ============================================================
# 1. CONFIGURACOES
# ============================================================

DATASETS = {
    '2a': 9,
    '2b': 9,
    'cbcic': 10,
}

RESULTS_DIR = Path('results')

OUTPUT_DIR = (
    RESULTS_DIR
    / 'tables_and_graphs'
    / 'probability_statistics'
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_DESCRIPTION = 'start_0_50_window_2_00'

CONFIDENCE_LEVEL = 0.95
ALPHA = 0.05


# ============================================================
# 2. MODELOS
# ============================================================

METHODS = [

    # Reamostragem C
    'CCNE', 'CENE', 'CFNE', 'CHNE',
    'CNNE', 'CSNE', 'CVNE', 'CWNE',

    # Reamostragem F
    'FCNE', 'FENE', 'FFNE', 'FHNE',
    'FNNE', 'FSNE', 'FVNE', 'FWNE',

    # Sem reamostragem: grupo 1
    'NCCL', 'NCEL', 'NCNE', 'NCNL',
    'NECL', 'NEEL', 'NENE', 'NENL',
    'NFCL', 'NFEL', 'NFNE', 'NFNL',
    'NHCL', 'NHEL', 'NHNE', 'NHNL',

    # Sem reamostragem: grupo 2
    'NNCL', 'NNEL', 'NNNE', 'NNNL',
    'NSCL', 'NSEL', 'NSNE', 'NSNL',
    'NVCL', 'NVEL', 'NVNE', 'NVNL',
    'NWCL', 'NWEL', 'NWNE', 'NWNL',
]



# ============================================================
# 4. EXTRAIR PROBABILIDADE DA CLASSE VERDADEIRA
# ============================================================

def extract_true_class_probability(df):

    probabilities = []

    for _, row in df.iterrows():

        true_label = row['true_label']

        if true_label not in df.columns:
            raise ValueError(
                f'Coluna {true_label} não encontrada.'
            )

        probabilities.append(
            float(row[true_label])
        )

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError(
            'Foram encontradas probabilidades inválidas.'
        )

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError(
            'Existem probabilidades fora do intervalo [0, 1].'
        )

    return probabilities


# ============================================================
# 5. CARREGAMENTO DOS RESULTADOS
# ============================================================

def load_dataset(dataset_name, n_subjects):

    all_data = []

    reference_by_subject = {}

    for subject in range(1, n_subjects + 1):

        print(
            f'Carregando {dataset_name} | '
            f'Sujeito {subject}',
            flush=True
        )

        for method in METHODS:

            filename = (
                f'{method}_subject_{subject}_'
                f'{WINDOW_DESCRIPTION}.csv'
            )

            file_path = (
                RESULTS_DIR
                / dataset_name
                / 'fixed'
                / filename
            )

            if not file_path.exists():
                raise FileNotFoundError(
                    f'Arquivo não encontrado: {file_path}'
                )

            df = pd.read_csv(file_path)

            required_columns = [
                'fold',
                'tmin',
                'true_label',
            ]

            if not all(
                column in df.columns
                for column in required_columns
            ):
                raise ValueError(
                    f'Colunas obrigatórias ausentes: {file_path}'
                )

            # Verifica se todos os modelos utilizaram
            # exatamente as mesmas amostras.
            reference = df[
                required_columns
            ].reset_index(drop=True)

            if subject not in reference_by_subject:

                reference_by_subject[subject] = reference

            elif not reference_by_subject[subject].equals(reference):

                raise ValueError(
                    f'Amostras desalinhadas: '
                    f'{dataset_name}, sujeito {subject}, '
                    f'método {method}.'
                )

            probabilities = extract_true_class_probability(df)

            for sample_index, probability in enumerate(probabilities):

                all_data.append({

                    'dataset': dataset_name,
                    'subject': subject,
                    'sample_index': sample_index,

                    'method': method,

                    'fold': df.iloc[sample_index]['fold'],
                    'tmin': df.iloc[sample_index]['tmin'],
                    'true_label': df.iloc[sample_index]['true_label'],

                    'probability': probability,

                })

    return pd.DataFrame(all_data)


# ============================================================
# 6. INTERVALO DE CONFIANCA DE 95%
# ============================================================

def calculate_confidence_interval(values):

    values = np.asarray(
        values,
        dtype=float
    )

    n = len(values)

    mean = np.mean(values)

    standard_error = stats.sem(values)

    critical_value = stats.t.ppf(
        (1 + CONFIDENCE_LEVEL) / 2,
        df=n - 1
    )

    margin = critical_value * standard_error

    lower = mean - margin
    upper = mean + margin

    return lower, upper


# ============================================================
# 7. ESTATISTICAS DESCRITIVAS E INTERVALOS
# ============================================================

def load_kappa_values(dataset_name, method):

    kappa_file = (
        RESULTS_DIR
        / 'tables_and_graphs'
        / f'{dataset_name}_{method}_fixed_kappa.csv'
    )

    if not kappa_file.exists():
        raise FileNotFoundError(
            f'Arquivo de Kappa nao encontrado: {kappa_file}'
        )

    kappa_df = pd.read_csv(kappa_file)

    # Prioriza uma coluna explicitamente chamada "kappa".
    kappa_columns = [
        column for column in kappa_df.columns
        if column.strip().lower() == 'kappa'
    ]

    if len(kappa_columns) == 1:
        kappa_values = pd.to_numeric(
            kappa_df[kappa_columns[0]],
            errors='coerce'
        ).dropna().to_numpy(dtype=float)

    else:
        # Se o arquivo tiver apenas uma coluna numerica,
        # utiliza essa coluna como os valores de Kappa.
        numeric_df = kappa_df.apply(
            pd.to_numeric,
            errors='coerce'
        )

        numeric_columns = [
            column for column in numeric_df.columns
            if numeric_df[column].notna().any()
        ]

        if len(numeric_columns) != 1:
            raise ValueError(
                f'Nao foi possivel identificar a coluna de Kappa em '
                f'{kappa_file}. Colunas encontradas: '
                f'{list(kappa_df.columns)}'
            )

        kappa_values = (
            numeric_df[numeric_columns[0]]
            .dropna()
            .to_numpy(dtype=float)
        )

    if len(kappa_values) < 2:
        raise ValueError(
            f'O arquivo {kappa_file} precisa conter pelo menos '
            f'dois valores validos de Kappa para calcular o IC.'
        )

    if not np.all(np.isfinite(kappa_values)):
        raise ValueError(
            f'Valores invalidos de Kappa em {kappa_file}'
        )

    return kappa_values


def calculate_descriptive_statistics(df, dataset_name):

    results = []

    for method in METHODS:

        # Estatisticas das probabilidades permanecem inalteradas.
        probability_values = df.loc[
            df['method'] == method,
            'probability'
        ].to_numpy()

        # O IC de 95% agora e calculado usando os Kappas
        # armazenados nos arquivos *_fixed_kappa.csv.
        kappa_values = load_kappa_values(
            dataset_name,
            method
        )

        ci_lower, ci_upper = calculate_confidence_interval(
            kappa_values
        )

        results.append({

            'method': method,

            'n_probability': len(probability_values),

            'mean_probability': np.mean(probability_values),

            'median_probability': np.median(probability_values),

            'std_probability': np.std(probability_values, ddof=1),

            'n_kappa': len(kappa_values),

            'mean_kappa': np.mean(kappa_values),

            'std_kappa': np.std(kappa_values, ddof=1),

            'ci_95_lower_kappa': ci_lower,

            'ci_95_upper_kappa': ci_upper,

        })

    return pd.DataFrame(results)


# ============================================================
# 8. KRUSKAL-WALLIS
# ============================================================

def calculate_kruskal_wallis(df):

    groups = [

        df.loc[
            df['method'] == method,
            'probability'
        ].to_numpy()

        for method in METHODS

    ]

    statistic, p_value = stats.kruskal(
        *groups
    )

    return pd.DataFrame([{

        'test': 'Kruskal-Wallis',

        'statistic': statistic,

        'p_value': p_value,

        'alpha': ALPHA,

        'significant': p_value < ALPHA,

    }])


# ============================================================
# 9. DUNN POST-HOC
# ============================================================

def calculate_dunn(df):

    dunn_matrix = sp.posthoc_dunn(

        df,

        val_col='probability',

        group_col='method',

        p_adjust='holm'

    )

    results = []

    for i, method_a in enumerate(METHODS):

        for method_b in METHODS[i + 1:]:

            p_value = dunn_matrix.loc[
                method_a,
                method_b
            ]

            results.append({

                'method_1': method_a,

                'method_2': method_b,

                'p_value_adjusted': p_value,

                'alpha': ALPHA,

                'significant': p_value < ALPHA,

            })

    return pd.DataFrame(results), dunn_matrix


# ============================================================
# 10. EXECUCAO DA ANALISE
# ============================================================

all_descriptive = []
all_kruskal = []
all_dunn = []

for dataset_name, n_subjects in DATASETS.items():

    print('\n' + '=' * 70)
    print(f'ANALISE DO DATASET: {dataset_name}')
    print('=' * 70)

    # --------------------------------------------------------
    # Carregamento das probabilidades individuais
    # --------------------------------------------------------

    df = load_dataset(
        dataset_name,
        n_subjects
    )

    df.to_csv(
        OUTPUT_DIR
        / f'{dataset_name}_individual_probabilities.csv',
        index=False
    )

    # --------------------------------------------------------
    # 1. Intervalo de confianca de 95%
    # --------------------------------------------------------

    descriptive = calculate_descriptive_statistics(
        df,
        dataset_name
    )

    descriptive.insert(
        0,
        'dataset',
        dataset_name
    )

    descriptive.to_csv(
        OUTPUT_DIR
        / f'{dataset_name}_descriptive_statistics.csv',
        index=False
    )

    all_descriptive.append(descriptive)

    # --------------------------------------------------------
    # 2. Kruskal-Wallis
    # --------------------------------------------------------

    kruskal = calculate_kruskal_wallis(
        df
    )

    kruskal.insert(
        0,
        'dataset',
        dataset_name
    )

    kruskal.to_csv(
        OUTPUT_DIR
        / f'{dataset_name}_kruskal_wallis.csv',
        index=False
    )

    all_kruskal.append(kruskal)

    # --------------------------------------------------------
    # 3. Dunn post-hoc
    # --------------------------------------------------------

    dunn, dunn_matrix = calculate_dunn(
        df
    )

    dunn.insert(
        0,
        'dataset',
        dataset_name
    )

    dunn.to_csv(
        OUTPUT_DIR
        / f'{dataset_name}_dunn_posthoc.csv',
        index=False
    )

    dunn_matrix.to_csv(
        OUTPUT_DIR
        / f'{dataset_name}_dunn_matrix.csv'
    )

    all_dunn.append(dunn)

    # --------------------------------------------------------
    # Resultados no terminal
    # --------------------------------------------------------

    print('\nINTERVALOS DE CONFIANCA:')

    print(
        descriptive.to_string(index=False)
    )

    print('\nKRUSKAL-WALLIS:')

    print(
        kruskal.to_string(index=False)
    )

    print('\nCOMPARACOES SIGNIFICATIVAS DE DUNN:')

    significant = dunn[
        dunn['significant']
    ]

    if significant.empty:

        print('Nenhuma comparação significativa.')

    else:

        print(
            significant.to_string(index=False)
        )


# ============================================================
# 11. RESULTADOS CONSOLIDADOS
# ============================================================

pd.concat(
    all_descriptive,
    ignore_index=True
).to_csv(
    OUTPUT_DIR / 'descriptive_statistics_ALL.csv',
    index=False
)

pd.concat(
    all_kruskal,
    ignore_index=True
).to_csv(
    OUTPUT_DIR / 'kruskal_wallis_ALL.csv',
    index=False
)

pd.concat(
    all_dunn,
    ignore_index=True
).to_csv(
    OUTPUT_DIR / 'dunn_posthoc_ALL.csv',
    index=False
)


# ============================================================
# 12. FINALIZACAO
# ============================================================

print('\n' + '=' * 70)
print('ANALISE ESTATISTICA FINALIZADA!')
print(f'Modelos analisados: {len(METHODS)}')
print(f'Datasets analisados: {len(DATASETS)}')
print(f'Resultados: {OUTPUT_DIR.resolve()}')
print('=' * 70)
