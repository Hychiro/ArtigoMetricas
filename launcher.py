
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

# LIMITE DE PROCESSOS SIMULTANEOS POR GRUPO
MAX_PARALLEL_L = 10
MAX_PARALLEL_E = 1

# Intervalo de verificacao (segundos)
CHECK_INTERVAL = 2


# ============================================================
# 2. CONFIGURACOES DOS MODELOS
# ============================================================

valid_models = [
    # # Sem reamostragem: grupo 1
    # 'NCCL', 'NCEL',
    # 'NCNE', 'NCNL',
    # 'NECL', 'NEEL',
    # 'NENE', 'NENL',
    # 'NFCL', 'NFEL',
    # 'NFNE', 'NFNL',
    # 'NHCL', 'NHEL',
    # 'NHNE', 'NHNL',

    # # Sem reamostragem: grupo 2
    # 'NNCL', 'NNEL',
    # 'NNNE', 'NNNL',
    # 'NSCL', 'NSEL',
    # 'NSNE', 'NSNL',
    # 'NVCL', 'NVEL',
    # 'NVNE', 'NVNL',
    # 'NWCL', 'NWEL',
    # 'NWNE', 'NWNL',

    # Reamostragem C
    # 'CCNE', 
    # 'CENE', 
    # 'CFNE', 
    # 'CHNE',
    # 'CNNE', 
    # 'CSNE', 
    # 'CVNE', 
    # 'CWNE',

    # Reamostragem F
    # 'FCNE', 
    # 'FENE', 
    # 'FFNE', 
    # 'FHNE',
    # 'FNNE', 
    # 'FSNE', 
    # 'FVNE', 
    # 'FWNE',


    'NENE',
    'NFNE',
    'NSNE',
    'NVNE',
    'NWNE',
]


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
# 4. SEPARACAO DOS MODELOS
# ============================================================

models_L = [m for m in valid_models if m.endswith("L")]
models_E = [m for m in valid_models if m.endswith("E")]

# Verificar terminacoes invalidas
invalid_models = [
    m for m in valid_models
    if not (m.endswith("L") or m.endswith("E"))
]

if invalid_models:
    raise ValueError(
        f"Modelos com terminacao invalida: {invalid_models}"
    )

# PILHAS LIFO
# Os modelos L serao executados primeiro.
# A ordem original sera preservada dentro de cada grupo.

pending_L = list(reversed(models_L))
pending_E = list(reversed(models_E))


# ============================================================
# 5. CONTROLE DOS PROCESSOS
# ============================================================

running = {}

finished = []
failed = {}

print("=" * 60)
print("LAUNCHER DE EXPERIMENTOS")
print("=" * 60)

print(f"Total de modelos: {len(valid_models)}")
print(f"Modelos terminados em L: {len(models_L)}")
print(f"Modelos terminados em E: {len(models_E)}")

print(f"Limite simultaneo L: {MAX_PARALLEL_L}")
print(f"Limite simultaneo E: {MAX_PARALLEL_E}")
print(
    f"Limite total: "
    f"{MAX_PARALLEL_L + MAX_PARALLEL_E}"
)

print(f"Intervalo de verificacao: {CHECK_INTERVAL} segundos")

print("=" * 60)

print("\nORDEM DE EXECUCAO:")
print(f"Grupo L: {models_L}")
print(f"Grupo E: {models_E}")

print("\nPilha inicial:")
print(f"Modelos L: {len(pending_L)}")
print(f"Modelos E: {len(pending_E)}")

print("=" * 60)


# ============================================================
# 6. LOOP PRINCIPAL
# ============================================================

while pending_L or pending_E or running:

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

                failed[model] = return_code

            # Remover processo finalizado
            del running[model]

    # --------------------------------------------------------
    # CONTAR PROCESSOS ATIVOS
    # --------------------------------------------------------

    running_L = sum(
        1 for m in running if m.endswith("L")
    )

    running_E = sum(
        1 for m in running if m.endswith("E")
    )

    # --------------------------------------------------------
    # INICIAR MODELOS L PRIMEIRO
    # --------------------------------------------------------

    while pending_L and running_L < MAX_PARALLEL_L:

        # Retirar modelo do topo da pilha L
        model = pending_L.pop()

        comando = (
            f'cd "{projeto.as_posix()}" && '
            f'unset PYTHONPATH && '
            f'"{python_venv.as_posix()}" '
            f'"{script.as_posix()}" "{model}"; '
        )

        print(f"\n[INICIANDO L] Modelo: {model}")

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
        running_L += 1

        print(
            f"Em execucao: "
            f"L {running_L}/{MAX_PARALLEL_L} | "
            f"E {running_E}/{MAX_PARALLEL_E} | "
            f"Pendentes L: {len(pending_L)} | "
            f"Pendentes E: {len(pending_E)}"
        )

    # --------------------------------------------------------
    # INICIAR MODELOS E
    # SOMENTE QUANDO TODOS OS L JA TIVEREM SIDO INICIADOS
    # --------------------------------------------------------

    if not pending_L:

        while pending_E and running_E < MAX_PARALLEL_E:

            # Retirar modelo do topo da pilha E
            model = pending_E.pop()

            comando = (
                f'cd "{projeto.as_posix()}" && '
                f'unset PYTHONPATH && '
                f'"{python_venv.as_posix()}" '
                f'"{script.as_posix()}" "{model}";'
            )

            print(f"\n[INICIANDO E] Modelo: {model}")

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
            running_E += 1

            print(
                f"Em execucao: "
                f"L {running_L}/{MAX_PARALLEL_L} | "
                f"E {running_E}/{MAX_PARALLEL_E} | "
                f"Pendentes L: {len(pending_L)} | "
                f"Pendentes E: {len(pending_E)}"
            )

    # --------------------------------------------------------
    # AGUARDAR PROXIMA VERIFICACAO
    # --------------------------------------------------------

    if running:
        time.sleep(CHECK_INTERVAL)


# ============================================================
# 7. RESUMO FINAL
# ============================================================

print("\n" + "=" * 60)
print("EXECUCAO FINALIZADA")
print("=" * 60)

print(f"Total de modelos: {len(valid_models)}")
print(f"Concluidos: {len(finished)}")
print(f"Falharam: {len(failed)}")

if failed:

    print("\nMODELOS QUE APRESENTARAM ERRO:")

    for model, error_code in failed.items():

        print(
            f" - Modelo: {model} | "
            f"Codigo de erro: {error_code}"
        )

else:

    print("\nNenhum modelo apresentou erro.")

print("\nTodos os processos foram encerrados.")

