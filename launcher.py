
import subprocess
import time
from pathlib import Path


# ============================================================
# 1. CONFIGURACOES
# ============================================================

git_bash = r"C:/Program Files/Git/bin/bash.exe"

venv_path = Path(
    r"C:/Users/Hychiro/Documents/Mestrado/Tese de Mestrado/Safka"
)
projeto = Path(
    r"C:/Users/Hychiro/Documents/Mestrado/ArtigoMetricas"
)
python_venv = venv_path / "eegnet_tester" / "Scripts" / "python.exe"
script = projeto / "models_script.py"

# LIMITE MAXIMO DE PROCESSOS SIMULTANEOS
MAX_PARALLEL = 5

CHECK_INTERVAL = 90


# ============================================================
# 2. AS 48 CONFIGURACOES
# ============================================================

valid_models = [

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


# Verificacao da quantidade e de duplicatas
assert len(valid_models) == 48, (
    f"Esperadas 48 configuracoes, encontradas {len(valid_models)}."
)

assert len(set(valid_models)) == 48, (
    "Existem configuracoes duplicadas na lista."
)


# ============================================================
# 3. VALIDACAO
# ============================================================

if not python_venv.exists():
    raise FileNotFoundError(python_venv)

if not script.exists():
    raise FileNotFoundError(script)

if not Path(git_bash).exists():
    raise FileNotFoundError(git_bash)


# ============================================================
# 4. FILA DE EXECUCAO
# ============================================================

pending = valid_models.copy()

running = {}
finished = []
failed = []

print("=" * 60)
print("LAUNCHER DE EXPERIMENTOS")
print("=" * 60)

print(f"Total de modelos: {len(valid_models)}")
print(f"Limite simultaneo: {MAX_PARALLEL}")
print(f"Intervalo de verificacao: {CHECK_INTERVAL} segundos")
print("=" * 60)


while pending or running:

    # --------------------------------------------------------
    # VERIFICAR PROCESSOS FINALIZADOS
    # --------------------------------------------------------

    for model, process in list(running.items()):

        return_code = process.poll()

        if return_code is not None:

            if return_code == 0:
                print(f"\n[OK] Modelo {model} finalizado.")
                finished.append(model)

            else:
                print(
                    f"\n[ERRO] Modelo {model} "
                    f"Codigo: {return_code}"
                )
                failed.append(model)

            del running[model]

    # --------------------------------------------------------
    # INICIAR NOVOS PROCESSOS ATE COMPLETAR O LIMITE
    # --------------------------------------------------------

    while pending and len(running) < MAX_PARALLEL:

        model = pending.pop(0)

        comando = (
            f'cd "{projeto.as_posix()}" && '
            f'unset PYTHONPATH && '
            f'"{python_venv.as_posix()}" '
            f'"{script.as_posix()}" "{model}";'
            f'exec bash'
        )

        print(f"\n[INICIANDO] Modelo: {model}")

        process = subprocess.Popen(
            [
                git_bash,
                "--login",
                "-i",
                "-c",
                comando
            ],
            creationflags=subprocess.CREATE_NEW_CONSOLE
        )

        running[model] = process

        print(
            f"Em execucao: {len(running)}/{MAX_PARALLEL} | "
            f"Na fila: {len(pending)}"
        )

    # --------------------------------------------------------
    # AGUARDAR PROXIMA VERIFICACAO
    # --------------------------------------------------------

    if running:
        time.sleep(CHECK_INTERVAL)


# ============================================================
# 5. RESUMO FINAL
# ============================================================

print("\n" + "=" * 60)
print("EXECUCAO FINALIZADA")
print("=" * 60)

print(f"Total de modelos: {len(valid_models)}")
print(f"Concluidos: {len(finished)}")
print(f"Falharam: {len(failed)}")

if failed:

    print("\nModelos que apresentaram erro:")

    for model in failed:
        print(f" - {model}")

print("\nTodos os processos foram encerrados.")
