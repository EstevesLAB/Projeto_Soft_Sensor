# Projeto: detecção de falhas e soft sensor

Projeto com uma base real de clima e estufa, nove notebooks encadeados e pastas de resultados.

## Ordem de execução

1. `01_integracao_sincronizacao.ipynb`
2. `02_analise_exploratoria_dados_brutos.ipynb`
3. `03_qualidade_tratamento_dados.ipynb`
4. `04_preparacao_soft_sensor.ipynb`
5. `05_treinamento_soft_sensor.ipynb`
6. `06_preparacao_classificacao_falhas.ipynb`
7. `07_treinamento_classificador_falhas.ipynb`
8. `08_integracao_avaliacao_final.ipynb`
9. `09_resumo_apresentacao.ipynb`

## Configuração no VS Code

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Instale as extensões **Python** e **Jupyter** da Microsoft, abra esta pasta no VS Code, selecione o kernel `.venv` e execute os notebooks em ordem.

## Observação

### Soft sensor

Os notebooks 04 e 05 preparam e treinam o soft sensor somente com `dados/02_intermediarios/dados_sincronizados_filtrados.csv`, usando as observações reais, válidas e os eventos climáticos presentes nessa base. As entradas medidas são `temperatura_ambiente_C`, `radiacao_solar_global_W_m2`, `velocidade_vento_m_s`, `umidade_relativa_ar_pct`, `umidade_relativa_interna_pct`, `radiacao_inst_133` e `co2_444`. O timestamp é convertido em codificações cíclicas seno/cosseno da hora e do dia do ano; `temperatura_interna_C` é o alvo, não uma entrada. Ponto de orvalho, DPV e a segunda medição redundante de umidade não são usados como preditores. A preparação preserva a ordem temporal e separa treino, validação e teste cronologicamente. O notebook 03 é uma auditoria independente: calcula flags de qualidade e grava `dados_qualidade_base_real.csv`; não injeta falhas nem altera a base de treinamento.

### Classificador de falhas

Depois do treinamento do soft sensor, o notebook 06 relê a base real limpa, cria uma cópia em `dados/02_intermediarios/dados_com_flags_qualidade.csv` e injeta falhas somente em `temperatura_interna_C`. A base limpa permanece inalterada. A configuração padrão injeta 15 eventos de 12 amostras para cada uma das seis classes de falha: sensor travado, ruído, falha de comunicação, dados ausentes aleatórios, valor fisicamente impossível e pico isolado. O classificador também aprende a classe normal.

Os resultados do classificador medem o desempenho nesses cenários sintéticos e não comprovam desempenho em falhas reais. `evento_referencia` e as flags são rótulos de auditoria, não atributos de entrada do classificador. A integração usa as previsões do classificador para decidir quando reconstruir a temperatura com o soft sensor.
