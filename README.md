# Planejamento Logístico sob Incerteza no E-Commerce Brasileiro (PFC2)

Repositório oficial do artigo técnico-científico desenvolvido como Projeto Final de Curso (PFC2) na Escola de Engenharia Elétrica, Mecânica e de Computação (EMC) da Universidade Federal de Goiás (UFG).

## Estrutura do Repositório

```text
├── README.md
├── requirements.txt
└── scripts/
    └── executar\_pipeline\_completo.py   # Pipeline ponta a ponta (ETL, ML, AMPL/HiGHS, inferência e figuras)
```

## Pré-requisitos e Licença AMPL Community Edition

Requer Python 3.13.

O script utiliza o solver linear **HiGHS** via `amplpy`. A licença gratuita **AMPL Community Edition** (válida para uso acadêmico e no Google Colab) pode ser ativada diretamente pelo gerenciador de módulos do `amplpy`:

```bash
pip install -r requirements.txt
py -m amplpy.modules install highs
py -m amplpy.modules activate <SUA\_CHAVE\_AMPL\_COMMUNITY>
```

## Execução e Reprodutibilidade

Para reproduzir integralmente o ETL sem vazamento temporal, o teste causal (Canary Test), as tabelas de resultados (CSV e fragmentos LaTeX), a estratificação H3, a análise de sensibilidade e as 8 figuras vetoriais (`.pdf` e `.png` a 300 DPI), execute a partir da raiz do repositório:

```bash
py scripts/executar\_pipeline\_completo.py --seed 42
```

> \*\*Nota de reprodutibilidade entre sistemas operacionais:\*\* Os valores exatos das tabelas e figuras do artigo foram gerados em ambiente `Linux x86\_64` (Google Colab, conforme Tabela VIII do Apêndice B). Em `Windows` ou `macOS`, os modelos `B1\_Naive`, `B2\_Croston\_SBA`, `M0\_RandomForest` e o solver `AMPL/HiGHS` reproduzem os resultados bit a bit, enquanto os modelos baseados em `XGBoost` (`M1`, `M2` e `M3`) podem apresentar variações numéricas inferiores a `0,5%` devido a diferenças de ponto flutuante no construtor de histogramas C++ entre compiladores (GCC vs. MSVC), preservando integralmente o ordenamento e as conclusões do estudo.



Por padrão, o conjunto de dados público Brazilian E-Commerce Public Dataset by Olist é baixado automaticamente via `kagglehub`. Caso já possua os arquivos `.csv` localmente, informe o diretório com `--data-dir /caminho/para/olist`.

## Artefatos Gerados (`artigo\_outputs/`)

* Tabelas e diagnósticos (CSVs):



    - `tab\_olist\_bruta.csv` e `tab\_resumo\_descritivo.csv` (Tabelas I e II)



    - `tab1\_preditiva\_blindada.csv`, `diagnostico\_m2\_pinball\_cobertura.csv` e `diagnostico\_convergencia\_m2\_porte.csv` (Tabela IV e Seção VII-E)



    - `sensibilidade\_resumo.csv`, `sensibilidade\_inferencia\_ic.csv`, `decisoes\_base\_semanal.csv` e `previsoes\_base\_semanal.csv` (Tabelas V e VI)



    - `h3\_estratos\_completo.csv` (Tabela VII, incluindo o DiD)



    - `calibracao\_quantis\_treino\_teste.csv`, `grade\_custo\_penalidade.csv`, `exemplo\_sp\_sp\_resumo.csv`, `exemplo\_sp\_sp\_cenarios.csv`, `eda\_serie\_semanal.csv`, `eda\_corredores.csv`



    - `env\_versoes.csv`, `requirements\_freeze.txt` e `tempos\_solver\_ampl.csv` (Tabela VIII)



* 10 figuras vetoriais (`.pdf` e `.png`, 300 DPI):



    - `fig\_linha\_tempo\_decisao` (Fig. 1), `fig1\_matriz\_od\_esparsidade` (Fig. 2), `fig\_pipeline\_completo` (Fig. 3), `fig2\_protocolo\_origem\_movel` (Fig. 4), `fig5\_forest\_plot\_pareado` (Fig. 5), `fig7\_fronteira\_custo\_servico` (Fig. 6), `fig6\_custo\_razao\_penalidade` (Fig. 7), `fig3\_mecanismo\_jornaleiro\_spsp` (Fig. 8), `fig4\_calibracao\_quantis` (Fig. 9) e `figA1\_custo\_semanal\_apendice` (Fig. 10).

