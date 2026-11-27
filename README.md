# Planejamento Logístico sob Incerteza no E-Commerce Brasileiro (PFC2)

Repositório oficial do artigo técnico-científico desenvolvido como Projeto Final de Curso (PFC2) na Escola de Engenharia Elétrica, Mecânica e de Computação (EMC) da Universidade Federal de Goiás (UFG).

## Estrutura do Repositório

```text
├── README.md
├── requirements.txt
└── scripts/
    └── executar_pipeline_completo.py   # Pipeline ponta a ponta (ETL, ML, AMPL/HiGHS, inferência e figuras)
```
## Pré-requisitos e Licença AMPL Community Edition
Requer Python 3.13. 

O script utiliza o solver linear **HiGHS** via `amplpy`. A licença gratuita **AMPL Community Edition** (válida para uso acadêmico e no Google Colab) pode ser ativada diretamente pelo gerenciador de módulos do `amplpy`:
```bash
pip install -r requirements.txt
python -m amplpy.modules install highs
python -m amplpy.modules activate <SUA_CHAVE_AMPL_COMMUNITY>
```
## Execução e Reprodutibilidade

Para reproduzir integralmente o ETL sem vazamento temporal, o teste causal (Canary Test), as tabelas de resultados (CSV e fragmentos LaTeX), a estratificação H3, a análise de sensibilidade e as 8 figuras vetoriais (`.pdf` e `.png` a 300 DPI), execute a partir da raiz do repositório:
```bash
python scripts/executar_pipeline_completo.py --seed 42
```
Por padrão, o conjunto de dados público Brazilian E-Commerce Public Dataset by Olist é baixado automaticamente via `kagglehub`. Caso já possua os arquivos `.csv` localmente, informe o diretório com `--data-dir /caminho/para/olist`.

## Artefatos Gerados (`artigo_outputs/`)
- `env_versoes.csv`: registro das versões reais de Python, bibliotecas e solver AMPL/HiGHS.
- `tempos_solver_ampl.csv`: tempos de parede (`perf_counter`) das resoluções determinísticas (***S=1***) e estocásticas (***S=50***).
- `tabela1_preditiva.csv` / `.tex`: métricas de erro pontual (`MAE`, `WAPE`, `MASE`, `RMSSE`, `MAPE_y>0`) na malha principal (Top 30 corredores, ***h=1***).
- `sensibilidade_resumo.csv` e `inferencia_pareada.csv`: resultados operacionais e intervalos de confiança de 95% (moving-block bootstrap, ***b=2***, ***2.000*** reamostragens) para o cenário base e sensibilidades (`P2`, `P3`, `8c/0,5c` e `1,0xB`).
- `estratificacao_h3.csv`: análise por regime de esparsidade (***n=141*** corredores ativos, corte na mediana de ***26,92%*** de semanas nulas) e diferença-em-diferenças (DiD).
- `fig1_matriz_od_esparsidade.pdf`, `fig2_protocolo_origem_movel.pdf`, `fig3_mecanismo_jornaleiro_spsp.pdf`, `fig4_calibracao_quantis.pdf`, `fig5_forest_plot_pareado.pdf`, `fig6_custo_razao_penalidade.pdf`, `fig7_fronteira_custo_servico.pdf`, `figA1_custo_semanal_apendice.pdf`.
