
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path(
    'results/tables_and_graphs/probability_statistics'
)

OUTPUT_DIR = RESULTS_DIR / 'heatmaps'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for file in RESULTS_DIR.glob('*_dunn_matrix.csv'):

    df = pd.read_csv(file, index_col=0)

    plt.figure(figsize=(24, 20))

    sns.heatmap(
        df,
        cmap='coolwarm',
        vmin=0,
        vmax=0.05,
        annot=False,
        linewidths=0,
        cbar_kws={
            'label': 'p-value ajustado (Holm)'
        }
    )

    plt.title(file.stem, fontsize=18)
    plt.xlabel('Método')
    plt.ylabel('Método')

    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)

    plt.tight_layout()

    output_file = OUTPUT_DIR / f'{file.stem}.pdf'

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()

    print(f'Imagem salva: {output_file}')

print('Todos os heatmaps foram gerados!')
