# ArtigoMetricas
gera uma venv chamada eegnet_tester com o requirements.txt

altera no bciflow dentro da pasta lib o arquivo ressample_cubic e ressample_fft referente ao bciflow:
"eegnet_tester\Lib\site-packages\bciflow\modules\tf\ressample_cubic.py"
"eegnet_tester\Lib\site-packages\bciflow\modules\tf\ressample_fft.py"

altera a linha:
X_ = X_.reshape(*eegdata['X'].shape[:-1], eegdata['X'].shape[-1]//divisor)
para:
X_ = X_.reshape(*eegdata['X'].shape[:-1], X_.shape[-1])

Executa o launcher.py 
(vai rodar de 5 em 5 metodos, se seu pc for ruim como o meu, comenta todos os modelos de reamostragem como 
mostra abaixo e roda depois essa parte separada colocando pra ir de 2 em 2 ou 3 em 3)
```
# Reamostragem C
    'CCNE', 'CENE', 'CFNE', 'CHNE',
    'CNNE', 'CSNE', 'CVNE', 'CWNE',

# Reamostragem F
    'FCNE', 'FENE', 'FFNE', 'FHNE',
    'FNNE', 'FSNE', 'FVNE', 'FWNE',
```
    
depois de executar tudo executa o tables_and_results.py
