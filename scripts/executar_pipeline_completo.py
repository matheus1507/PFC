#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline Reprodutível Ponta a Ponta — PFC2 (UFG / EMC)
Previsão de Demanda e Otimização Linear na Reserva de Capacidade Logística
com Dados da Olist (AMPL + HiGHS).

Versão sincronizada com o artigo revisado (tag v1.1.0-pfc2):
- M3_Estocastico principal com resíduos fora da amostra (h=1, janela W=26 sem.)
  e variante M3_InSample para comparação explícita;
- Estratificação H3 principal em malha comum (141 corredores ativos) + malhas
  separadas como análise complementar;
- Experimento 3(a) de validação separada (out/2017–mar/2018), curvas de
  aprendizagem por porte de corredor e avaliação dos modelos ajustados;
- Determinismo exato no mesmo ambiente (SEED=42, n_jobs=1) e geração das
  11 figuras vetoriais (.pdf e .png).

Uso:
    python scripts/executar_pipeline_completo.py --seed 42
    python scripts/executar_pipeline_completo.py --seed 42 --data-dir ./dados_olist --out-dir artigo_outputs
    python scripts/executar_pipeline_completo.py --seed 42 --check-determinism
"""

import argparse
import os
import platform
import subprocess
import sys
import time
from typing import Optional
import warnings

import matplotlib
matplotlib.use("Agg")  # Compatível com ambientes headless / sem display
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import amplpy
from amplpy import AMPL

warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURAÇÕES GLOBAIS E MODELO AMPL
# ==============================================================================
DATA_CORTE_PRE_TESTE = "2018-01-01"
ORIG_HIST = pd.date_range("2017-07-03", "2018-08-13", freq="W-MON")
ORIGENS_VAL = pd.date_range("2017-10-02", "2018-03-26", freq="W-MON")
ORIGENS_TESTE = pd.date_range("2018-04-02", "2018-08-13", freq="W-MON")
JANELA_RES_OOS_SEM = 26

FEATURES_COLS = [
    "lag1", "lag2", "lag4", "mm4", "std4",
    "zeros_12s", "semana_ano", "mes", "is_black_friday",
    "dist_km", "peso_med_hist", "vol_med_hist",
]

MODELO_AMPL = """
set CORREDORES;
set CENARIOS;

param c {CORREDORES} >= 0;
param pm {CORREDORES} >= 0;
param pp {CORREDORES} >= 0;
param d {CORREDORES, CENARIOS} >= 0;
param U {CORREDORES} >= 0;
param a {CORREDORES} >= 0;
param B >= 0;
param S := card(CENARIOS);

var y {l in CORREDORES} >= 0, <= U[l];
var u {CORREDORES, CENARIOS} >= 0;
var o {CORREDORES, CENARIOS} >= 0;

minimize CustoTotal:
    sum {l in CORREDORES} c[l] * y[l]
  + (1/S) * sum {l in CORREDORES, s in CENARIOS} ( pm[l] * u[l,s] + pp[l] * o[l,s] );

subject to Balanco {l in CORREDORES, s in CENARIOS}:
    y[l] + u[l,s] - o[l,s] = d[l,s];

subject to Orcamento:
    sum {l in CORREDORES} a[l] * y[l] <= B;
"""


def obter_params_congelados(seed: int):
    params_xgb = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": seed,
        "n_jobs": 1,
    }
    params_rf = {
        "n_estimators": 200,
        "max_depth": 8,
        "min_samples_leaf": 1,
        "random_state": seed,
        "n_jobs": 1,
    }
    return params_xgb, params_rf


# ==============================================================================
# 1. AMBIENTE E CARREGAMENTO DA BASE OLIST
# ==============================================================================
def registrar_ambiente(ampl: AMPL, out_dir: str) -> dict:
    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgb.__version__,
        "matplotlib": matplotlib.__version__,
        "amplpy": amplpy.__version__,
        "ampl_version": ampl.get_option("version").strip(),
    }
    pd.DataFrame([env_info]).to_csv(os.path.join(out_dir, "env_versoes.csv"), index=False)
    try:
        freeze_txt = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"]
        ).decode("utf-8")
        with open(os.path.join(out_dir, "requirements_freeze.txt"), "w", encoding="utf-8") as f:
            f.write(freeze_txt)
    except Exception:
        pass
    return env_info


def carregar_dados_olist(data_dir: Optional[str] = None) -> dict:
    if data_dir is None:
        import kagglehub
        data_dir = kagglehub.dataset_download("olistbr/brazilian-ecommerce")

    arquivos = {
        "customers": "olist_customers_dataset.csv",
        "geolocation": "olist_geolocation_dataset.csv",
        "items": "olist_order_items_dataset.csv",
        "orders": "olist_orders_dataset.csv",
        "products": "olist_products_dataset.csv",
        "sellers": "olist_sellers_dataset.csv",
    }
    return {k: pd.read_csv(os.path.join(data_dir, v)) for k, v in arquivos.items()}


# ==============================================================================
# 2. ETL BLINDADO, FEATURES CAUSAIS, CANARY TEST E ESTATÍSTICAS DESCRITIVAS
# ==============================================================================
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * R * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def executar_etl_blindado(dfs: dict, data_corte: str = DATA_CORTE_PRE_TESTE):
    orders = dfs["orders"].copy()
    items = dfs["items"].copy()
    sellers = dfs["sellers"].copy()
    customers = dfs["customers"].copy()
    products = dfs["products"].copy()
    geo = dfs["geolocation"].copy()

    geo_valido = geo[
        geo["geolocation_lat"].between(-34, 6)
        & geo["geolocation_lng"].between(-74, -34)
    ]
    coords_uf = (
        geo_valido.groupby(["geolocation_state", "geolocation_zip_code_prefix"])[
            ["geolocation_lat", "geolocation_lng"]
        ]
        .median()
        .groupby("geolocation_state")
        .median()
    )

    orders_valid = orders[
        orders["order_status"].isin(["delivered", "shipped"])
        & orders["order_purchase_timestamp"].notna()
    ]

    df_itens = (
        items.merge(
            orders_valid[["order_id", "customer_id", "order_purchase_timestamp"]],
            on="order_id",
        )
        .merge(sellers[["seller_id", "seller_state"]], on="seller_id")
        .merge(customers[["customer_id", "customer_state"]], on="customer_id")
        .merge(
            products[
                [
                    "product_id",
                    "product_weight_g",
                    "product_length_cm",
                    "product_height_cm",
                    "product_width_cm",
                ]
            ],
            on="product_id",
            how="left",
        )
    )

    df_itens["corredor"] = df_itens["seller_state"] + "_" + df_itens["customer_state"]
    df_itens["semana"] = (
        pd.to_datetime(df_itens["order_purchase_timestamp"])
        .dt.to_period("W-SUN")
        .dt.start_time
    )

    # Imputação causal usando EXCLUSIVAMENTE histórico < data_corte
    mask_hist = df_itens["semana"] < pd.to_datetime(data_corte)
    vol_raw = (
        df_itens["product_length_cm"]
        * df_itens["product_height_cm"]
        * df_itens["product_width_cm"]
    )
    n_nan_peso = int(df_itens["product_weight_g"].isna().sum())
    n_nan_vol = int(vol_raw.isna().sum())

    med_peso_hist = df_itens.loc[mask_hist, "product_weight_g"].median() / 1000.0
    med_vol_hist = vol_raw.loc[mask_hist].median()

    df_itens["peso_kg"] = (df_itens["product_weight_g"] / 1000.0).fillna(med_peso_hist)
    df_itens["volume_cm3"] = vol_raw.fillna(med_vol_hist)

    df_itens["dist_km"] = haversine(
        df_itens["seller_state"].map(coords_uf["geolocation_lat"]),
        df_itens["seller_state"].map(coords_uf["geolocation_lng"]),
        df_itens["customer_state"].map(coords_uf["geolocation_lat"]),
        df_itens["customer_state"].map(coords_uf["geolocation_lng"]),
    )
    df_itens.loc[
        df_itens["seller_state"] == df_itens["customer_state"], "dist_km"
    ] = 50.0

    obs = (
        df_itens.groupby(["corredor", "semana"])
        .agg(d=("order_item_id", "count"))
        .reset_index()
    )
    corredores = obs[["corredor"]].drop_duplicates()
    semanas = pd.date_range(obs["semana"].min(), obs["semana"].max(), freq="W-MON")
    grade = corredores.merge(pd.DataFrame({"semana": semanas}), how="cross")

    df_grade = grade.merge(obs, on=["corredor", "semana"], how="left")
    df_grade["d"] = df_grade["d"].fillna(0)

    assert df_grade["d"].sum() == obs["d"].sum(), "Erro na conservação de itens!"
    print(
        f"ETL blindado: {len(corredores)} corredores | {len(semanas)} semanas | "
        f"{int(df_grade['d'].sum())} itens | NaNs imputados (<{data_corte}): peso={n_nan_peso}, vol={n_nan_vol}"
    )
    return df_grade, df_itens, orders_valid


def criar_features_sem_vazamento(
    df_grade: pd.DataFrame,
    df_itens_bruto: pd.DataFrame,
    data_corte: str = DATA_CORTE_PRE_TESTE,
) -> pd.DataFrame:
    df = df_grade.sort_values(["corredor", "semana"]).reset_index(drop=True).copy()

    g_d = df.groupby("corredor")["d"]
    df["lag1"] = g_d.shift(1)
    df["lag2"] = g_d.shift(2)
    df["lag4"] = g_d.shift(4)
    df["mm4"] = g_d.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    df["std4"] = g_d.transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).std()
    ).fillna(0.0)

    df["is_zero"] = (df["d"] == 0).astype(int)
    df["zeros_12s"] = (
        df.groupby("corredor")["is_zero"]
        .transform(lambda s: s.shift(1).rolling(12, min_periods=1).sum())
        .fillna(0.0)
    )
    df.drop(columns=["is_zero"], inplace=True)

    df["semana_ano"] = df["semana"].dt.isocalendar().week.astype(int)
    df["mes"] = df["semana"].dt.month
    df["is_black_friday"] = (
        (df["mes"] == 11) & (df["semana"].dt.day >= 20)
    ).astype(int)

    df["dist_km"] = df["corredor"].map(
        df_itens_bruto.groupby("corredor")["dist_km"].first()
    )

    fisico_sem = (
        df_itens_bruto.groupby(["corredor", "semana"])
        .agg(peso_sem=("peso_kg", "mean"), vol_sem=("volume_cm3", "mean"))
        .reset_index()
    )
    df = df.merge(fisico_sem, on=["corredor", "semana"], how="left")

    itens_hist = df_itens_bruto[df_itens_bruto["semana"] < pd.to_datetime(data_corte)]
    med_peso_hist = itens_hist["peso_kg"].median()
    med_vol_hist = itens_hist["volume_cm3"].median()

    df["peso_med_hist"] = (
        df.groupby("corredor")["peso_sem"]
        .transform(lambda s: s.ffill().shift(1))
        .fillna(med_peso_hist)
    )
    df["vol_med_hist"] = (
        df.groupby("corredor")["vol_sem"]
        .transform(lambda s: s.ffill().shift(1))
        .fillna(med_vol_hist)
    )
    df.drop(columns=["peso_sem", "vol_sem"], inplace=True)

    primeiras_linhas = df.groupby("corredor").head(1)
    assert primeiras_linhas["lag1"].isna().all(), "Erro: lag1 vazou entre corredores!"
    assert primeiras_linhas["mm4"].isna().all(), "Erro: mm4 vazou entre corredores!"

    return df.dropna(subset=["lag4"]).reset_index(drop=True)


def executar_canary_test(df_grade: pd.DataFrame, df_itens_bruto: pd.DataFrame):
    t0_canary = pd.to_datetime("2018-04-02")
    df_grade_pert = df_grade.copy()
    df_grade_pert.loc[df_grade_pert["semana"] >= t0_canary, "d"] = 999999.0

    df_itens_pert = df_itens_bruto.copy()
    df_itens_pert.loc[
        df_itens_pert["semana"] >= t0_canary, ["peso_kg", "volume_cm3"]
    ] = 999999.0

    f_orig = criar_features_sem_vazamento(df_grade, df_itens_bruto)
    f_pert = criar_features_sem_vazamento(df_grade_pert, df_itens_pert)

    cols = ["corredor"] + FEATURES_COLS
    sub_orig = (
        f_orig[f_orig["semana"] == t0_canary][cols]
        .sort_values("corredor")
        .reset_index(drop=True)
    )
    sub_pert = (
        f_pert[f_pert["semana"] == t0_canary][cols]
        .sort_values("corredor")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(sub_orig, sub_pert)


def exportar_estatisticas_descritivas(
    dfs: dict,
    df_grade: pd.DataFrame,
    df_itens: pd.DataFrame,
    orders_valid: pd.DataFrame,
    top30: list,
    out_dir: str,
):
    tab_bruta = pd.DataFrame(
        [
            {"tabela": k, "registros": len(v), "colunas": v.shape[1]}
            for k, v in dfs.items()
        ]
    )
    tab_bruta.to_csv(os.path.join(out_dir, "tab_olist_bruta.csv"), index=False)

    corredores = df_grade[["corredor"]].drop_duplicates()
    semanas = sorted(df_grade["semana"].unique())
    grade_top30 = df_grade[df_grade["corredor"].isin(top30)]
    grade_top30_teste = grade_top30[
        (grade_top30["semana"] >= "2018-04-02") & (grade_top30["semana"] <= "2018-08-13")
    ]

    semanas_pre26 = sorted(df_grade[df_grade["semana"] < "2018-04-02"]["semana"].unique())[-26:]
    pre26 = df_grade[df_grade["semana"].isin(semanas_pre26)]
    taxa_zeros_26 = pre26.groupby("corredor")["d"].apply(lambda s: (s == 0).mean())
    ativos_141 = taxa_zeros_26[taxa_zeros_26 <= 0.70].index.tolist()

    n_multi_item = int((df_itens.groupby("order_id")["order_item_id"].count() > 1).sum())
    n_multi_uf = int((df_itens.groupby("order_id")["seller_state"].nunique() > 1).sum())
    n_intra = int((corredores["corredor"].str[:2] == corredores["corredor"].str[3:]).sum())

    resumo = {
        "periodo_compras_min": str(df_itens["order_purchase_timestamp"].min()),
        "periodo_compras_max": str(df_itens["order_purchase_timestamp"].max()),
        "grade_iso_min": str(pd.Timestamp(semanas[0]).date()),
        "grade_iso_max": str(pd.Timestamp(semanas[-1]).date()),
        "n_semanas_grade": len(semanas),
        "pedidos_elegiveis": len(orders_valid),
        "pedidos_com_itens_validos": int(df_itens["order_id"].nunique()),
        "pedidos_multi_item": n_multi_item,
        "pedidos_multi_uf_vendedor": n_multi_uf,
        "total_itens_preservados": int(df_grade["d"].sum()),
        "corredores_direcionados": len(corredores),
        "corredores_intraestaduais": n_intra,
        "celulas_grade_completa": len(df_grade),
        "semanas_zeradas_grade_n": int((df_grade["d"] == 0).sum()),
        "semanas_zeradas_grade_pct": round(float((df_grade["d"] == 0).mean() * 100.0), 2),
        "semanas_zeradas_top30_106s_pct": round(float((grade_top30["d"] == 0).mean() * 100.0), 2),
        "semanas_zeradas_top30_20s_pct": round(float((grade_top30_teste["d"] == 0).mean() * 100.0), 2),
        "volume_top30_itens": int(grade_top30["d"].sum()),
        "volume_top30_pct": round(float(grade_top30["d"].sum() / df_grade["d"].sum() * 100.0), 2),
        "volume_medio_semanal_top30_teste": round(
            float(grade_top30_teste.groupby("semana")["d"].sum().mean()), 2
        ),
        "corredores_ativos_h3_n": len(ativos_141),
        "corredores_ativos_h3_mediana_zeros_pct": round(
            float(taxa_zeros_26.loc[ativos_141].median() * 100.0), 2
        ),
    }
    pd.DataFrame([resumo]).to_csv(os.path.join(out_dir, "tab_resumo_descritivo.csv"), index=False)
    return resumo


# ==============================================================================
# 3. PROXIES DE CUSTO CAUSAIS (P1, P2, P3) E OTIMIZADOR AMPL/HiGHS
# ==============================================================================
def calcular_proxies_custo(df_itens_treino: pd.DataFrame, corredores_ativos: list) -> dict:
    df = df_itens_treino.copy()
    p01, p99 = df["freight_value"].quantile(0.01), df["freight_value"].quantile(0.99)
    df["frete_win"] = df["freight_value"].clip(lower=p01, upper=p99)
    med_global = df["frete_win"].median()

    # P1: Mediana por corredor
    p1_s = df.groupby("corredor")["frete_win"].median()
    P1 = {c: float(p1_s.get(c, med_global)) for c in corredores_ativos}

    # P2: Ajustado por faixas (quartis de peso x quartis de volume)
    df["f_peso"] = pd.qcut(df["peso_kg"], q=4, duplicates="drop")
    df["f_vol"] = pd.qcut(df["volume_cm3"], q=4, duplicates="drop")
    df["frete_p2"] = (
        df.groupby(["f_peso", "f_vol"], observed=False)["frete_win"]
        .transform("median")
        .fillna(med_global)
    )
    p2_s = df.groupby("corredor")["frete_p2"].median()
    P2 = {c: float(p2_s.get(c, med_global)) for c in corredores_ativos}

    # P3: Frete por kg·km winsorizado reconvertido ao mix do corredor
    kg_km = (df["peso_kg"] * df["dist_km"]).replace(0, np.nan)
    taxa = df["frete_win"] / kg_km
    df["taxa_kg_km"] = taxa.clip(lower=taxa.quantile(0.01), upper=taxa.quantile(0.99))
    P3 = {}
    for c in corredores_ativos:
        sub = df[df["corredor"] == c]
        if len(sub) > 0 and sub["taxa_kg_km"].notna().any():
            P3[c] = float(
                sub["taxa_kg_km"].median() * (sub["peso_kg"] * sub["dist_km"]).median()
            )
        else:
            P3[c] = float(med_global)

    return {"P1": P1, "P2": P2, "P3": P3}


def resolver_com_ampl(
    ampl: AMPL,
    corredores: list,
    c_dict: dict,
    pm_dict: dict,
    pp_dict: dict,
    d_df: pd.DataFrame,
    U_dict: dict,
    a_dict: dict,
    B_val: float,
    tempos_solve: Optional[dict] = None,
):
    ampl.reset()
    ampl.eval(MODELO_AMPL)
    ampl.set["CORREDORES"] = corredores
    ampl.set["CENARIOS"] = list(d_df.columns)
    ampl.param["c"] = c_dict
    ampl.param["pm"] = pm_dict
    ampl.param["pp"] = pp_dict
    ampl.param["U"] = U_dict
    ampl.param["a"] = a_dict
    ampl.param["B"] = B_val
    ampl.param["d"] = d_df

    ampl.option["solver"] = "highs"
    ampl.option["highs_options"] = "outlev=0"

    t0_s = time.perf_counter()
    ampl.solve()
    dt = time.perf_counter() - t0_s

    if tempos_solve is not None:
        chave = "S1_det" if len(d_df.columns) == 1 else "S50_est"
        tempos_solve[chave].append(dt)

    return ampl.var["y"].to_dict(), ampl.get_value("solve_result")


# ==============================================================================
# 4. RESÍDUOS OOS (h=1), BACKTESTING SEMANAL, BLOCK BOOTSTRAP E DiD
# ==============================================================================
def calcular_erros_oos_m1(
    df_analitica: pd.DataFrame,
    corredores_alvo: list,
    params_xgb: dict,
    orig_hist: pd.DatetimeIndex = ORIG_HIST,
) -> pd.DataFrame:
    corredores = sorted(corredores_alvo)
    df_sub = df_analitica[df_analitica["corredor"].isin(corredores)].copy()
    erros = []
    for t in orig_hist:
        t = pd.to_datetime(t)
        tr = df_sub[df_sub["semana"] < t]
        te = df_sub[df_sub["semana"] == t]
        if len(te) == 0:
            continue
        assert tr["semana"].max() < te["semana"].min()
        m1 = xgb.XGBRegressor(objective="reg:squarederror", **params_xgb)
        m1.fit(tr[FEATURES_COLS], tr["d"])
        prev = np.maximum(0.0, m1.predict(te[FEATURES_COLS]))
        erros.append(
            pd.DataFrame(
                {
                    "corredor": te["corredor"].values,
                    "origem": t,
                    "d_real": te["d"].values,
                    "prev_m1": prev,
                    "erro": te["d"].values - prev,
                }
            )
        )
    return pd.concat(erros, ignore_index=True)


def bootstrap_blocos_rigoroso(
    df_dec: pd.DataFrame,
    est_nova: str,
    est_base: str,
    b: int = 2,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    piv_c = df_dec.pivot(index="semana", columns="estrategia", values="custo_total").sort_index()
    piv_ns = df_dec.pivot(index="semana", columns="estrategia", values="nivel_servico").sort_index()

    diff_abs = (piv_c[est_nova] - piv_c[est_base]).values
    diff_pct = ((piv_c[est_nova] - piv_c[est_base]) / piv_c[est_base] * 100.0).values
    diff_ns = ((piv_ns[est_nova] - piv_ns[est_base]) * 100.0).values

    n = len(diff_abs)
    blocos = [np.arange(i, i + b) for i in range(n - b + 1)]
    k_blocos = int(np.ceil(n / b))

    b_abs, b_pct, b_ns = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for k in range(n_boot):
        idx = np.concatenate(
            [blocos[j] for j in rng.choice(len(blocos), size=k_blocos, replace=True)]
        )[:n]
        b_abs[k] = np.mean(diff_abs[idx])
        b_pct[k] = np.mean(diff_pct[idx])
        b_ns[k] = np.mean(diff_ns[idx])

    ic_abs = np.percentile(b_abs, [2.5, 97.5])
    ic_pct = np.percentile(b_pct, [2.5, 97.5])
    ic_ns = np.percentile(b_ns, [2.5, 97.5])

    return {
        "comparacao": f"{est_nova} vs {est_base}",
        "est_nova": est_nova,
        "est_base": est_base,
        "diff_abs_media": float(np.mean(diff_abs)),
        "ic95_abs_low": float(ic_abs[0]),
        "ic95_abs_high": float(ic_abs[1]),
        "sig_abs": bool((ic_abs[0] > 0) or (ic_abs[1] < 0)),
        "diff_pct_media": float(np.mean(diff_pct)),
        "ic95_pct_low": float(ic_pct[0]),
        "ic95_pct_high": float(ic_pct[1]),
        "sig_pct": bool((ic_pct[0] > 0) or (ic_pct[1] < 0)),
        "diff_ns_pp": float(np.mean(diff_ns)),
        "ic95_ns_low": float(ic_ns[0]),
        "ic95_ns_high": float(ic_ns[1]),
        "sig_ns": bool((ic_ns[0] > 0) or (ic_ns[1] < 0)),
    }


def did_estratos(
    df_d: pd.DataFrame,
    df_e: pd.DataFrame,
    est_nova: str,
    est_base: str,
    n_total_corredores: int,
    b: int = 2,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    pc_d = df_d.pivot(index="semana", columns="estrategia", values="custo_total").sort_index()
    pc_e = df_e.pivot(index="semana", columns="estrategia", values="custo_total").sort_index()
    pn_d = df_d.pivot(index="semana", columns="estrategia", values="nivel_servico").sort_index()
    pn_e = df_e.pivot(index="semana", columns="estrategia", values="nivel_servico").sort_index()

    ef_c_d = ((pc_d[est_nova] - pc_d[est_base]) / pc_d[est_base] * 100.0).values
    ef_c_e = ((pc_e[est_nova] - pc_e[est_base]) / pc_e[est_base] * 100.0).values
    ef_n_d = ((pn_d[est_nova] - pn_d[est_base]) * 100.0).values
    ef_n_e = ((pn_e[est_nova] - pn_e[est_base]) * 100.0).values

    did_c = ef_c_e - ef_c_d
    did_n = ef_n_e - ef_n_d

    n = len(did_c)
    blocos = [np.arange(i, i + b) for i in range(n - b + 1)]
    k_b = int(np.ceil(n / b))
    bc, bn = np.empty(n_boot), np.empty(n_boot)
    for k in range(n_boot):
        idx = np.concatenate(
            [blocos[j] for j in rng.choice(len(blocos), size=k_b, replace=True)]
        )[:n]
        bc[k] = np.mean(did_c[idx])
        bn[k] = np.mean(did_n[idx])

    ic_c = np.percentile(bc, [2.5, 97.5])
    ic_n = np.percentile(bn, [2.5, 97.5])
    return {
        "estrato": "DiD (Esparso - Denso)",
        "n_corredores": n_total_corredores,
        "comparacao": f"{est_nova} vs {est_base}",
        "diff_pct_media": float(np.mean(did_c)),
        "ic95_pct_low": float(ic_c[0]),
        "ic95_pct_high": float(ic_c[1]),
        "sig_pct": bool((ic_c[0] > 0) or (ic_c[1] < 0)),
        "diff_ns_pp": float(np.mean(did_n)),
        "ic95_ns_low": float(ic_n[0]),
        "ic95_ns_high": float(ic_n[1]),
        "sig_ns": bool((ic_n[0] > 0) or (ic_n[1] < 0)),
    }


def rodar_cenario_completo(
    ampl: AMPL,
    df_analitica: pd.DataFrame,
    df_itens_bruto: pd.DataFrame,
    origens_semanais: pd.DatetimeIndex,
    corredores_alvo: list,
    erros_oos: pd.DataFrame,
    janela_res_sem: int = JANELA_RES_OOS_SEM,
    proxy: str = "P1",
    mult_falta: float = 4.0,
    mult_excesso: float = 0.5,
    fator_orc: float = 1.3,
    S_cenarios: int = 50,
    incluir_todos_baselines: bool = True,
    incluir_insample: bool = True,
    salvar_exemplo_corredor: Optional[str] = None,
    retornar_corredor: bool = False,
    seed: int = 42,
    tempos_solve: Optional[dict] = None,
):
    params_xgb, params_rf = obter_params_congelados(seed)
    rng_oos = np.random.default_rng(seed)
    rng_ins = np.random.default_rng(seed)
    corredores = sorted(corredores_alvo)
    tau_critico = (mult_falta - 1.0) / (mult_falta + mult_excesso)

    df_sub = df_analitica[df_analitica["corredor"].isin(corredores)].copy()
    itens_sub = df_itens_bruto[df_itens_bruto["corredor"].isin(corredores)].copy()

    reg_dec, reg_prev, reg_corr, reg_ex_resumo, reg_ex_cen = [], [], [], [], []

    for t0 in origens_semanais:
        t0 = pd.to_datetime(t0)
        treino = df_sub[df_sub["semana"] < t0].copy()
        teste = df_sub[df_sub["semana"] == t0].copy()
        if len(teste) == 0:
            continue
        assert treino["semana"].max() < teste["semana"].min()

        c_dict = calcular_proxies_custo(itens_sub[itens_sub["semana"] < t0], corredores)[proxy]
        pm_dict = {l: mult_falta * c_dict[l] for l in corredores}
        pp_dict = {l: mult_excesso * c_dict[l] for l in corredores}
        max_hist = treino.groupby("corredor")["d"].max()
        U_dict = {l: max(10.0, float(max_hist.get(l, 10.0)) * 1.5) for l in corredores}
        a_dict = {l: 1.0 for l in corredores}

        ultimas_8s = treino[treino["semana"] >= (t0 - pd.Timedelta(weeks=8))]
        B_t = float(fator_orc * ultimas_8s.groupby("semana")["d"].sum().mean())

        teste_idx = teste.set_index("corredor").reindex(corredores).fillna(0)
        d_real = teste_idx["d"].values
        mapa_idx = {c: i for i, c in enumerate(teste["corredor"].values)}

        c_vec = np.array([c_dict[l] for l in corredores])
        pm_vec = np.array([pm_dict[l] for l in corredores])
        pp_vec = np.array([pp_dict[l] for l in corredores])

        def registrar_decisao(est_nome: str, y_vec: np.ndarray, status: str):
            falta_vec = np.maximum(0.0, d_real - y_vec)
            excesso_vec = np.maximum(0.0, y_vec - d_real)
            atendido_vec = np.minimum(y_vec, d_real)
            custo_vec = c_vec * y_vec + pm_vec * falta_vec + pp_vec * excesso_vec

            custo_tot = float(np.sum(custo_vec))
            ns = float(np.sum(atendido_vec) / np.sum(d_real)) if np.sum(d_real) > 0 else 1.0
            reg_dec.append(
                {
                    "semana": t0,
                    "estrategia": est_nome,
                    "custo_total": custo_tot,
                    "nivel_servico": ns,
                    "orcamento_ativo": bool((B_t - np.sum(y_vec)) <= 1e-3),
                    "status_solver": status,
                }
            )
            if retornar_corredor:
                for i_c, corr in enumerate(corredores):
                    reg_corr.append(
                        {
                            "semana": t0,
                            "estrategia": est_nome,
                            "corredor": corr,
                            "y": float(y_vec[i_c]),
                            "d": float(d_real[i_c]),
                            "falta": float(falta_vec[i_c]),
                            "excesso": float(excesso_vec[i_c]),
                            "atendido": float(atendido_vec[i_c]),
                            "custo": float(custo_vec[i_c]),
                        }
                    )

        preds = {}
        preds["Oraculo"] = d_real.copy()

        # B1 Naive
        b1_map = treino.sort_values("semana").groupby("corredor")["d"].last()
        preds["B1_Naive"] = np.array([b1_map.get(c, 0.0) for c in corredores])

        if incluir_todos_baselines:
            # B0 Média histórica expansiva
            b0_map = treino.groupby("corredor")["d"].mean()
            preds["B0_Media"] = np.array([b0_map.get(c, 0.0) for c in corredores])

            # B2 Croston/SBA (alpha = 0.15)
            croston_preds = {}
            alpha = 0.15
            for corr, grp in treino.sort_values("semana").groupby("corredor"):
                z, p, q = None, None, 1
                for val in grp["d"].values:
                    if val > 0:
                        z = val if z is None else alpha * val + (1 - alpha) * z
                        p = q if p is None else alpha * q + (1 - alpha) * p
                        q = 1
                    else:
                        q += 1
                croston_preds[corr] = (z / p) * (1 - alpha / 2) if z is not None else 0.0
            preds["B2_Croston_SBA"] = np.array([croston_preds.get(c, 0.0) for c in corredores])

            # M0 Random Forest
            rf = RandomForestRegressor(**params_rf)
            rf.fit(treino[FEATURES_COLS], treino["d"])
            rf_raw = np.maximum(0.0, rf.predict(teste[FEATURES_COLS]))
            preds["M0_RandomForest"] = np.array(
                [rf_raw[mapa_idx[c]] if c in mapa_idx else 0.0 for c in corredores]
            )

        # M1 XGBoost Pontual
        m1 = xgb.XGBRegressor(objective="reg:squarederror", **params_xgb)
        m1.fit(treino[FEATURES_COLS], treino["d"])
        m1_raw = np.maximum(0.0, m1.predict(teste[FEATURES_COLS]))
        preds["M1_XGB_Pontual"] = np.array(
            [m1_raw[mapa_idx[c]] if c in mapa_idx else 0.0 for c in corredores]
        )

        # M2 XGBoost Quantílico (tau*)
        m2 = xgb.XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=tau_critico, **params_xgb
        )
        m2.fit(treino[FEATURES_COLS], treino["d"])
        m2_raw = np.maximum(0.0, m2.predict(teste[FEATURES_COLS]))
        preds["M2_XGB_Quantil"] = np.array(
            [m2_raw[mapa_idx[c]] if c in mapa_idx else 0.0 for c in corredores]
        )

        # Resolve modelos determinísticos (S = 1)
        for est, y_prev_vec in preds.items():
            for i_c, corr in enumerate(corredores):
                reg_prev.append(
                    {
                        "semana": t0,
                        "corredor": corr,
                        "estrategia": est,
                        "y_real": d_real[i_c],
                        "y_prev": y_prev_vec[i_c],
                    }
                )
            d_prev_df = pd.DataFrame({"s1": y_prev_vec}, index=corredores)
            y_sol, status = resolver_com_ampl(
                ampl, corredores, c_dict, pm_dict, pp_dict, d_prev_df, U_dict, a_dict, B_t, tempos_solve
            )
            registrar_decisao(est, np.array([y_sol[l] for l in corredores]), status)

        cols_s = [f"s{s + 1}" for s in range(S_cenarios)]

        # M3 Estocástico PRINCIPAL: resíduos FORA DA AMOSTRA (26 origens h=1 anteriores < t0)
        hist_oos = erros_oos[
            (erros_oos["origem"] < t0)
            & (erros_oos["origem"] >= t0 - pd.Timedelta(weeks=janela_res_sem))
        ]
        res_oos_por_corr = {c: grp["erro"].values for c, grp in hist_oos.groupby("corredor")}
        mat_cen_oos = np.zeros((len(corredores), S_cenarios))
        for i_c, corr in enumerate(corredores):
            arr_err = res_oos_por_corr[corr]
            assert len(arr_err) == janela_res_sem, (
                f"Esperado {janela_res_sem} erros OOS para {corr} em {t0}, obtido {len(arr_err)}"
            )
            amostra_erros = rng_oos.choice(arr_err, size=S_cenarios, replace=True)
            mat_cen_oos[i_c, :] = np.maximum(0.0, preds["M1_XGB_Pontual"][i_c] + amostra_erros)

        d_cen_oos_df = pd.DataFrame(mat_cen_oos, index=corredores, columns=cols_s)
        y_sol_m3, status_m3 = resolver_com_ampl(
            ampl, corredores, c_dict, pm_dict, pp_dict, d_cen_oos_df, U_dict, a_dict, B_t, tempos_solve
        )
        y_m3 = np.array([y_sol_m3[l] for l in corredores])
        registrar_decisao("M3_Estocastico", y_m3, status_m3)

        # M3 In-Sample (apenas para comparação explícita)
        y_m3_ins, mat_cen_ins = None, None
        if incluir_insample:
            treino["residuo"] = treino["d"] - np.maximum(0.0, m1.predict(treino[FEATURES_COLS]))
            res_ins_por_corr = {c: grp["residuo"].values for c, grp in treino.groupby("corredor")}
            mat_cen_ins = np.zeros((len(corredores), S_cenarios))
            for i_c, corr in enumerate(corredores):
                amostra_erros = rng_ins.choice(
                    res_ins_por_corr.get(corr, np.zeros(1)), size=S_cenarios, replace=True
                )
                mat_cen_ins[i_c, :] = np.maximum(0.0, preds["M1_XGB_Pontual"][i_c] + amostra_erros)
            d_cen_ins_df = pd.DataFrame(mat_cen_ins, index=corredores, columns=cols_s)
            y_sol_ins, status_ins = resolver_com_ampl(
                ampl, corredores, c_dict, pm_dict, pp_dict, d_cen_ins_df, U_dict, a_dict, B_t, tempos_solve
            )
            y_m3_ins = np.array([y_sol_ins[l] for l in corredores])
            registrar_decisao("M3_InSample", y_m3_ins, status_ins)

        # Salva dados detalhados do corredor exemplo (SP_SP) para a Fig. 8
        if salvar_exemplo_corredor is not None and salvar_exemplo_corredor in corredores:
            idx_ex = corredores.index(salvar_exemplo_corredor)
            cen_ex = mat_cen_oos[idx_ex, :]
            linha_ex = {
                "semana": t0,
                "corredor": salvar_exemplo_corredor,
                "d_real": float(d_real[idx_ex]),
                "prev_M1": float(preds["M1_XGB_Pontual"][idx_ex]),
                "prev_M2": float(preds["M2_XGB_Quantil"][idx_ex]),
                "dec_M3_AMPL": float(y_m3[idx_ex]),
                "quantil_emp_tau_cenarios": float(np.quantile(cen_ex, tau_critico)),
                "tau_critico": tau_critico,
                "orcamento_ativo_m3": bool((B_t - np.sum(y_m3)) <= 1e-3),
            }
            if y_m3_ins is not None:
                linha_ex["dec_M3_InSample_AMPL"] = float(y_m3_ins[idx_ex])
                linha_ex["quantil_emp_tau_insample"] = float(
                    np.quantile(mat_cen_ins[idx_ex, :], tau_critico)
                )
            reg_ex_resumo.append(linha_ex)
            for s_i, val_s in enumerate(cen_ex):
                reg_ex_cen.append(
                    {
                        "semana": t0,
                        "corredor": salvar_exemplo_corredor,
                        "cenario": s_i + 1,
                        "demanda_cenario": float(val_s),
                    }
                )

    df_dec = pd.DataFrame(reg_dec)
    orac = df_dec[df_dec["estrategia"] == "Oraculo"][["semana", "custo_total"]].rename(
        columns={"custo_total": "custo_oraculo"}
    )
    df_dec = df_dec.merge(orac, on="semana")
    df_dec["regret_pct"] = (
        (df_dec["custo_total"] - df_dec["custo_oraculo"]) / df_dec["custo_oraculo"] * 100.0
    )

    df_corr = pd.DataFrame(reg_corr) if retornar_corredor else pd.DataFrame()
    return (
        df_dec,
        pd.DataFrame(reg_prev),
        pd.DataFrame(reg_ex_resumo),
        pd.DataFrame(reg_ex_cen),
        df_corr,
    )


# ==============================================================================
# 5. TABELA IV (PREDITIVA) E DIAGNÓSTICO DE CONVERGÊNCIA DE M2 POR PORTE
# ==============================================================================
def calcular_preditiva_e_convergencia_m2(
    df_analitica: pd.DataFrame,
    df_prev_base: pd.DataFrame,
    top30: list,
    seed: int,
    out_dir: str,
):
    params_xgb, _ = obter_params_congelados(seed)
    t_ini = pd.to_datetime("2018-04-02")
    treino_hist = df_analitica[
        (df_analitica["semana"] < t_ini) & (df_analitica["corredor"].isin(top30))
    ].sort_values(["corredor", "semana"])

    diffs_abs, diffs_quad = [], []
    for _, grp in treino_hist.groupby("corredor"):
        y_s = grp["d"].values
        if len(y_s) > 1:
            d_s = np.diff(y_s)
            diffs_abs.extend(np.abs(d_s))
            diffs_quad.extend(d_s ** 2)
    mae_naive_base = float(np.mean(diffs_abs))
    mse_naive_base = float(np.mean(diffs_quad))

    linhas_t1 = []
    for est, grp in df_prev_base[df_prev_base["estrategia"] != "Oraculo"].groupby("estrategia"):
        y_r, y_p = grp["y_real"].values, grp["y_prev"].values
        mae = float(np.mean(np.abs(y_r - y_p)))
        wape = float((np.sum(np.abs(y_r - y_p)) / np.sum(y_r)) * 100.0)
        mase = mae / mae_naive_base
        rmsse = float(np.sqrt(np.mean((y_r - y_p) ** 2)) / np.sqrt(mse_naive_base))
        mask_pos = y_r > 0
        mape_pos = float(np.mean(np.abs((y_r[mask_pos] - y_p[mask_pos]) / y_r[mask_pos])) * 100.0)
        linhas_t1.append(
            {
                "estrategia": est,
                "MAE": mae,
                "WAPE_pct": wape,
                "MASE": mase,
                "RMSSE": rmsse,
                "MAPE_pos_pct": mape_pos,
            }
        )

    df_tab1 = pd.DataFrame(linhas_t1).set_index("estrategia").sort_values("WAPE_pct")
    df_tab1.to_csv(os.path.join(out_dir, "tab1_preditiva_blindada.csv"))

    # Pinball e cobertura de M2 (tau* = 2/3)
    tau_star = 2.0 / 3.0
    df_m2 = df_prev_base[df_prev_base["estrategia"] == "M2_XGB_Quantil"].copy()
    pl_m2 = float(
        np.mean(
            np.maximum(
                tau_star * (df_m2["y_real"] - df_m2["y_prev"]),
                (tau_star - 1.0) * (df_m2["y_real"] - df_m2["y_prev"]),
            )
        )
    )
    cob_m2_unw = float(np.mean(df_m2["y_real"] <= df_m2["y_prev"]) * 100.0)
    cob_m2_vol = float(
        np.average(df_m2["y_real"] <= df_m2["y_prev"], weights=df_m2["y_real"]) * 100.0
    )
    pd.DataFrame(
        [
            {
                "tau_star": round(tau_star, 4),
                "pinball_loss": pl_m2,
                "cobertura_simples_pct": cob_m2_unw,
                "cobertura_ponderada_volume_pct": cob_m2_vol,
            }
        ]
    ).to_csv(os.path.join(out_dir, "diagnostico_m2_pinball_cobertura.csv"), index=False)

    # Diagnóstico de convergência de M2 por porte do corredor (treino vs. teste)
    vol_pre_t30 = treino_hist.groupby("corredor")["d"].sum().sort_values(ascending=False)
    top5_vol = vol_pre_t30.head(5).index.tolist()
    outros25 = vol_pre_t30.iloc[5:].index.tolist()

    df_sub_t30 = df_analitica[df_analitica["corredor"].isin(top30)].copy()
    reg_conv = []
    for t0 in ORIGENS_TESTE:
        tr = df_sub_t30[df_sub_t30["semana"] < t0]
        te = df_sub_t30[df_sub_t30["semana"] == t0]
        m2 = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=tau_star, **params_xgb)
        m2.fit(tr[FEATURES_COLS], tr["d"])
        tr_p = np.maximum(0.0, m2.predict(tr[FEATURES_COLS]))
        te_p = np.maximum(0.0, m2.predict(te[FEATURES_COLS]))

        for grupo_nome, lista_c in [
            ("SP_SP (maior rota)", ["SP_SP"]),
            ("Top 5 volume", top5_vol),
            ("Demais 25 rotas", outros25),
        ]:
            mtr = tr["corredor"].isin(lista_c).values
            mte = te["corredor"].isin(lista_c).values
            reg_conv.append(
                {
                    "grupo": grupo_nome,
                    "cob_treino_pct": float(np.mean(tr["d"].values[mtr] <= tr_p[mtr]) * 100.0),
                    "cob_teste_pct": float(np.mean(te["d"].values[mte] <= te_p[mte]) * 100.0),
                    "vies_medio_treino": float(np.mean(tr_p[mtr] - tr["d"].values[mtr])),
                    "vies_medio_teste": float(np.mean(te_p[mte] - te["d"].values[mte])),
                }
            )

    df_conv = pd.DataFrame(reg_conv).groupby("grupo").mean().reset_index()
    df_conv.to_csv(os.path.join(out_dir, "diagnostico_convergencia_m2_porte.csv"), index=False)
    return df_tab1, df_conv


# ==============================================================================
# 6. EXPERIMENTO 3(a): VALIDAÇÃO SEPARADA (OUT/2017–MAR/2018) E CURVAS POR PORTE
# ==============================================================================
def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, tau: float = 2.0 / 3.0) -> float:
    e = y_true - y_pred
    return float(np.mean(np.maximum(tau * e, (tau - 1.0) * e)))


def executar_experimento_3a_validacao_e_curvas(
    ampl: AMPL,
    df_analitica: pd.DataFrame,
    df_itens_bruto: pd.DataFrame,
    top30: list,
    seed: int,
    out_dir: str,
):
    tau_star = 2.0 / 3.0
    grid_lr = [0.05, 0.10]
    grid_depth = [4, 6]
    grid_ntrees = [200, 500, 1000]
    curva_ntrees = [50, 100, 200, 300, 400, 500, 750, 1000]

    params_xgb_base, _ = obter_params_congelados(seed)
    df_sub_t30 = df_analitica[df_analitica["corredor"].isin(top30)].copy()

    vol_pre = (
        df_sub_t30[df_sub_t30["semana"] < pd.to_datetime("2018-04-02")]
        .groupby("corredor")["d"]
        .sum()
        .sort_values(ascending=False)
    )
    top5_vol = vol_pre.head(5).index.tolist()
    outros25 = vol_pre.iloc[5:].index.tolist()
    grupos_porte = [
        ("SP_SP", ["SP_SP"]),
        ("Top 5", top5_vol),
        ("Demais 25", outros25),
        ("Todos Top-30", top30),
    ]

    reg_val_m1, reg_val_m2, reg_curva_m2 = [], [], []
    for lr in grid_lr:
        for depth in grid_depth:
            print(f"  -> [3a] Validando lr={lr}, max_depth={depth} (26 origens out/2017–mar/2018)...")
            params_max = {
                **params_xgb_base,
                "n_estimators": max(curva_ntrees),
                "max_depth": depth,
                "learning_rate": lr,
            }
            preds_m1_k = {k: [] for k in grid_ntrees}
            preds_m2_k = {k: [] for k in curva_ntrees}
            reais_val, corr_val = [], []

            for t_v in ORIGENS_VAL:
                tr = df_sub_t30[df_sub_t30["semana"] < t_v]
                te = df_sub_t30[df_sub_t30["semana"] == t_v]
                X_tr, y_tr = tr[FEATURES_COLS], tr["d"]
                X_te, y_te = te[FEATURES_COLS], te["d"].values
                reais_val.append(y_te)
                corr_val.append(te["corredor"].values)

                m1_full = xgb.XGBRegressor(objective="reg:squarederror", **params_max).fit(X_tr, y_tr)
                for k in grid_ntrees:
                    preds_m1_k[k].append(np.maximum(0.0, m1_full.predict(X_te, iteration_range=(0, k))))

                m2_full = xgb.XGBRegressor(
                    objective="reg:quantileerror", quantile_alpha=tau_star, **params_max
                ).fit(X_tr, y_tr)
                for k in curva_ntrees:
                    preds_m2_k[k].append(np.maximum(0.0, m2_full.predict(X_te, iteration_range=(0, k))))

            y_all = np.concatenate(reais_val)
            c_all = np.concatenate(corr_val)

            for k in grid_ntrees:
                p1 = np.concatenate(preds_m1_k[k])
                reg_val_m1.append(
                    {
                        "n_estimators": k,
                        "learning_rate": lr,
                        "max_depth": depth,
                        "val_MSE": float(np.mean((y_all - p1) ** 2)),
                        "val_WAPE_pct": float(np.sum(np.abs(y_all - p1)) / np.sum(y_all) * 100.0),
                    }
                )
                p2 = np.concatenate(preds_m2_k[k])
                reg_val_m2.append(
                    {
                        "n_estimators": k,
                        "learning_rate": lr,
                        "max_depth": depth,
                        "val_Pinball": pinball_loss(y_all, p2, tau_star),
                        "val_Cob_Simples_pct": float(np.mean(y_all <= p2) * 100.0),
                        "val_Cob_Vol_pct": float(np.average(y_all <= p2, weights=y_all) * 100.0),
                    }
                )

            for k in curva_ntrees:
                p2 = np.concatenate(preds_m2_k[k])
                for g_nome, g_lista in grupos_porte:
                    msk = np.isin(c_all, g_lista)
                    reg_curva_m2.append(
                        {
                            "learning_rate": lr,
                            "max_depth": depth,
                            "n_estimators": k,
                            "grupo": g_nome,
                            "pinball": pinball_loss(y_all[msk], p2[msk], tau_star),
                            "cob_simples_pct": float(np.mean(y_all[msk] <= p2[msk]) * 100.0),
                            "cob_vol_pct": (
                                float(np.average(y_all[msk] <= p2[msk], weights=y_all[msk]) * 100.0)
                                if np.sum(y_all[msk]) > 0
                                else 100.0
                            ),
                        }
                    )

    df_val_m1 = pd.DataFrame(reg_val_m1).sort_values("val_MSE").reset_index(drop=True)
    df_val_m2 = pd.DataFrame(reg_val_m2).sort_values("val_Pinball").reset_index(drop=True)
    df_curva_m2 = pd.DataFrame(reg_curva_m2)

    df_val_m1.to_csv(os.path.join(out_dir, "exp3a_grade_val_m1.csv"), index=False)
    df_val_m2.to_csv(os.path.join(out_dir, "exp3a_grade_val_m2.csv"), index=False)
    df_curva_m2.to_csv(os.path.join(out_dir, "exp3a_curva_aprendizagem_m2_val.csv"), index=False)

    best_m1 = df_val_m1.iloc[0]
    best_m2 = df_val_m2.iloc[0]
    params_m1_best = {
        **params_xgb_base,
        "n_estimators": int(best_m1["n_estimators"]),
        "learning_rate": float(best_m1["learning_rate"]),
        "max_depth": int(best_m1["max_depth"]),
    }
    params_m2_best = {
        **params_xgb_base,
        "n_estimators": int(best_m2["n_estimators"]),
        "learning_rate": float(best_m2["learning_rate"]),
        "max_depth": int(best_m2["max_depth"]),
    }

    print("  -> [3a] Avaliando M1_Tuned, M2_Tuned e M3_Tuned_OOS no teste (Cenário Base)...")
    erros_oos_m1_tuned = calcular_erros_oos_m1(df_analitica, top30, params_xgb=params_m1_best)

    rng_3a = np.random.default_rng(seed)
    corredores = sorted(top30)
    itens_sub = df_itens_bruto[df_itens_bruto["corredor"].isin(corredores)].copy()
    reg_3a_dec, reg_3a_prev = [], []

    for t0 in ORIGENS_TESTE:
        t0 = pd.to_datetime(t0)
        tr = df_sub_t30[df_sub_t30["semana"] < t0]
        te = df_sub_t30[df_sub_t30["semana"] == t0]
        c_dict = calcular_proxies_custo(itens_sub[itens_sub["semana"] < t0], corredores)["P1"]
        pm_dict = {l: 4.0 * c_dict[l] for l in corredores}
        pp_dict = {l: 0.5 * c_dict[l] for l in corredores}
        max_h = tr.groupby("corredor")["d"].max()
        U_dict = {l: max(10.0, float(max_h.get(l, 10.0)) * 1.5) for l in corredores}
        a_dict = {l: 1.0 for l in corredores}
        B_t = float(1.3 * tr[tr["semana"] >= (t0 - pd.Timedelta(weeks=8))].groupby("semana")["d"].sum().mean())

        te_idx = te.set_index("corredor").reindex(corredores).fillna(0)
        d_real = te_idx["d"].values
        mapa_idx = {c: i for i, c in enumerate(te["corredor"].values)}
        c_vec = np.array([c_dict[l] for l in corredores])
        pm_vec = np.array([pm_dict[l] for l in corredores])
        pp_vec = np.array([pp_dict[l] for l in corredores])

        m1_t = xgb.XGBRegressor(objective="reg:squarederror", **params_m1_best).fit(tr[FEATURES_COLS], tr["d"])
        m2_t = xgb.XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=tau_star, **params_m2_best
        ).fit(tr[FEATURES_COLS], tr["d"])
        p1_raw = np.maximum(0.0, m1_t.predict(te[FEATURES_COLS]))
        p2_raw = np.maximum(0.0, m2_t.predict(te[FEATURES_COLS]))
        p1_vec = np.array([p1_raw[mapa_idx[c]] for c in corredores])
        p2_vec = np.array([p2_raw[mapa_idx[c]] for c in corredores])

        for i_c, corr in enumerate(corredores):
            reg_3a_prev.append(
                {
                    "semana": t0,
                    "corredor": corr,
                    "d_real": float(d_real[i_c]),
                    "prev_M1_Tuned": float(p1_vec[i_c]),
                    "prev_M2_Tuned": float(p2_vec[i_c]),
                }
            )

        for est_nm, vec in [("M1_Tuned", p1_vec), ("M2_Tuned", p2_vec)]:
            y_sol, _ = resolver_com_ampl(
                ampl, corredores, c_dict, pm_dict, pp_dict,
                pd.DataFrame({"s1": vec}, index=corredores), U_dict, a_dict, B_t,
            )
            y_v = np.array([y_sol[l] for l in corredores])
            custo = float(
                np.sum(
                    c_vec * y_v
                    + pm_vec * np.maximum(0.0, d_real - y_v)
                    + pp_vec * np.maximum(0.0, y_v - d_real)
                )
            )
            ns = float(np.sum(np.minimum(y_v, d_real)) / np.sum(d_real))
            reg_3a_dec.append({"semana": t0, "estrategia": est_nm, "custo_total": custo, "nivel_servico": ns})

        hist_t = erros_oos_m1_tuned[
            (erros_oos_m1_tuned["origem"] < t0)
            & (erros_oos_m1_tuned["origem"] >= t0 - pd.Timedelta(weeks=JANELA_RES_OOS_SEM))
        ]
        res_map_t = {c: grp["erro"].values for c, grp in hist_t.groupby("corredor")}
        mat_c = np.zeros((len(corredores), 50))
        for i_c, corr in enumerate(corredores):
            mat_c[i_c, :] = np.maximum(0.0, p1_vec[i_c] + rng_3a.choice(res_map_t[corr], size=50, replace=True))

        y_sol_3, _ = resolver_com_ampl(
            ampl, corredores, c_dict, pm_dict, pp_dict,
            pd.DataFrame(mat_c, index=corredores, columns=[f"s{s + 1}" for s in range(50)]),
            U_dict, a_dict, B_t,
        )
        y_v3 = np.array([y_sol_3[l] for l in corredores])
        custo3 = float(
            np.sum(
                c_vec * y_v3
                + pm_vec * np.maximum(0.0, d_real - y_v3)
                + pp_vec * np.maximum(0.0, y_v3 - d_real)
            )
        )
        ns3 = float(np.sum(np.minimum(y_v3, d_real)) / np.sum(d_real))
        reg_3a_dec.append({"semana": t0, "estrategia": "M3_Tuned_OOS", "custo_total": custo3, "nivel_servico": ns3})

    df_3a_dec = pd.DataFrame(reg_3a_dec)
    df_3a_prev = pd.DataFrame(reg_3a_prev)
    df_3a_dec.to_csv(os.path.join(out_dir, "exp3a_decisoes_teste_base.csv"), index=False)
    df_3a_prev.to_csv(os.path.join(out_dir, "exp3a_previsoes_teste_base.csv"), index=False)

    linhas_ic_3a = [
        bootstrap_blocos_rigoroso(df_3a_dec, a, b, b=2, n_boot=2000, seed=seed)
        for a, b in [
            ("M2_Tuned", "M1_Tuned"),
            ("M3_Tuned_OOS", "M1_Tuned"),
            ("M3_Tuned_OOS", "M2_Tuned"),
        ]
    ]
    pd.DataFrame(linhas_ic_3a).to_csv(os.path.join(out_dir, "exp3a_inferencia_ic.csv"), index=False)

    linhas_porte_3a = []
    for g_nome, g_lista in grupos_porte:
        sub_g = df_3a_prev[df_3a_prev["corredor"].isin(g_lista)]
        yr, yp = sub_g["d_real"].values, sub_g["prev_M2_Tuned"].values
        linhas_porte_3a.append(
            {
                "grupo": g_nome,
                "pinball": pinball_loss(yr, yp, tau_star),
                "cob_simples_pct": float(np.mean(yr <= yp) * 100.0),
                "cob_vol_pct": float(np.average(yr <= yp, weights=yr) * 100.0),
            }
        )
    pd.DataFrame(linhas_porte_3a).to_csv(os.path.join(out_dir, "exp3a_m2_tuned_porte.csv"), index=False)


# ==============================================================================
# 7. GERAÇÃO DAS 11 FIGURAS VETORIAIS (EXATAMENTE COMO NO ARTIGO / COLAB)
# ==============================================================================
def gerar_todas_as_11_figuras(out_dir: str, df_analitica: Optional[pd.DataFrame] = None):
    COL2_W = 7.12

    MESES_PT = {
        1: "Jan", 2: "Fev", 3: "Mar", 4: "Abr", 5: "Mai", 6: "Jun",
        7: "Jul", 8: "Ago", 9: "Set", 10: "Out", 11: "Nov", 12: "Dez",
    }

    def fmt_mes_ano_pt(x, pos=None):
        dt = mdates.num2date(x)
        return f"{MESES_PT[dt.month]}/{dt.strftime('%y')}"

    def fmt_dia_mes_pt(x, pos=None):
        dt = mdates.num2date(x)
        return dt.strftime("%d/%m")

    def fmt_pt(casas=1):
        def _f(x, pos=None):
            if casas == 0:
                return f"{int(round(x))}"
            return f"{x:.{casas}f}".replace(".", ",")
        return FuncFormatter(_f)

    def salvar_fig(fig, nome_base):
        fig.savefig(os.path.join(out_dir, f"{nome_base}.pdf"), format="pdf", bbox_inches="tight")
        fig.savefig(os.path.join(out_dir, f"{nome_base}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Carregamento dos CSVs exportados
    eda_corr = pd.read_csv(os.path.join(out_dir, "eda_corredores.csv"))
    df_sens_res = pd.read_csv(os.path.join(out_dir, "sensibilidade_resumo.csv"))
    df_sens_ic = pd.read_csv(os.path.join(out_dir, "sensibilidade_inferencia_ic.csv"))
    df_dec_base = pd.read_csv(os.path.join(out_dir, "decisoes_base_semanal.csv"), parse_dates=["semana"])
    df_h3_comum = pd.read_csv(os.path.join(out_dir, "h3_estratos_completo.csv"))
    df_grade = pd.read_csv(os.path.join(out_dir, "grade_custo_penalidade.csv"))
    df_sp_res = pd.read_csv(os.path.join(out_dir, "exemplo_sp_sp_resumo.csv"), parse_dates=["semana"])
    df_sp_cen = pd.read_csv(os.path.join(out_dir, "exemplo_sp_sp_cenarios.csv"), parse_dates=["semana"])
    df_cal = pd.read_csv(os.path.join(out_dir, "calibracao_quantis_treino_teste.csv"))
    df_curva_m2 = pd.read_csv(os.path.join(out_dir, "exp3a_curva_aprendizagem_m2_val.csv"))

    # --------------------------------------------------------------------------
    # FIG. 2 DO ARTIGO: fig1_matriz_od_esparsidade (Heatmap com 4 bordas)
    # --------------------------------------------------------------------------
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.5,
            "axes.edgecolor": "black",
            "axes.linewidth": 0.7,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "figure.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    vol_uf = (
        eda_corr.groupby("uf_orig")["vol_total"]
        .sum()
        .add(eda_corr.groupby("uf_dest")["vol_total"].sum(), fill_value=0)
        .sort_values(ascending=False)
    )
    top_ufs = vol_uf.head(8).index.tolist()

    sub_od = eda_corr[eda_corr["uf_orig"].isin(top_ufs) & eda_corr["uf_dest"].isin(top_ufs)]
    mat_vol = (
        sub_od.pivot(index="uf_orig", columns="uf_dest", values="vol_total")
        .reindex(index=top_ufs, columns=top_ufs)
        .fillna(0.0)
    )
    mat_zer = (
        sub_od.pivot(index="uf_orig", columns="uf_dest", values="prop_zeros_pre26s")
        .reindex(index=top_ufs, columns=top_ufs)
        .fillna(1.0)
        * 100.0
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL2_W, 3.15))
    plt.subplots_adjust(wspace=0.28)

    vmax1 = np.log10(mat_vol.values.max() + 1.0)
    ax1.imshow(np.log10(mat_vol.values + 1.0), cmap="Greys", aspect="auto", vmin=0, vmax=vmax1)
    ax1.set_xticks(range(len(top_ufs))); ax1.set_xticklabels(top_ufs)
    ax1.set_yticks(range(len(top_ufs))); ax1.set_yticklabels(top_ufs)
    ax1.set_xlabel("UF de Destino"); ax1.set_ylabel("UF de Origem")
    ax1.set_title("(a) Volume total de itens (escala log)")
    for i in range(len(top_ufs)):
        for j in range(len(top_ufs)):
            v = mat_vol.values[i, j]
            txt = f"{v / 1000:.1f}k".replace(".", ",") if v >= 1000 else f"{int(v)}"
            cor = "white" if np.log10(v + 1.0) > 0.58 * vmax1 else "black"
            ax1.text(
                j, i, txt, ha="center", va="center", fontsize=6.5, color=cor,
                fontweight="bold" if i == j else "normal",
            )

    ax2.imshow(mat_zer.values, cmap="Greys", aspect="auto", vmin=0, vmax=100)
    ax2.set_xticks(range(len(top_ufs))); ax2.set_xticklabels(top_ufs)
    ax2.set_yticks(range(len(top_ufs))); ax2.set_yticklabels(top_ufs)
    ax2.set_xlabel("UF de Destino"); ax2.set_ylabel("UF de Origem")
    ax2.set_title("(b) Semanas com demanda zero (%, pré-teste)")
    for i in range(len(top_ufs)):
        for j in range(len(top_ufs)):
            z = mat_zer.values[i, j]
            cor = "white" if z > 58 else "black"
            ax2.text(
                j, i, f"{z:.0f}%", ha="center", va="center", fontsize=6.5, color=cor,
                fontweight="bold" if i == j else "normal",
            )

    salvar_fig(fig, "fig1_matriz_od_esparsidade")

    # Estilo padrão para gráficos estatísticos (Figs. 4–11 do artigo)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # --------------------------------------------------------------------------
    # FIG. 4 DO ARTIGO: fig2_protocolo_origem_movel
    # --------------------------------------------------------------------------
    if df_analitica is not None:
        serie_sem = df_analitica.groupby("semana", as_index=False)["d"].sum().sort_values("semana")
    else:
        serie_sem = pd.read_csv(
            os.path.join(out_dir, "eda_serie_semanal.csv"), parse_dates=["semana"]
        ).rename(columns={"demanda_total": "d"}).sort_values("semana")

    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    ax.plot(serie_sem["semana"], serie_sem["d"], color="black", lw=1.0, zorder=3)

    t_ini = serie_sem["semana"].min()
    t_2018 = pd.to_datetime("2018-01-01")
    t_teste_ini = pd.to_datetime("2018-04-02")
    t_teste_fim = pd.to_datetime("2018-08-20")

    ax.axvspan(t_ini, t_2018, color="#E5E7EB", alpha=0.65, label="Pré-2018 (seleção Top-30)")
    ax.axvspan(t_2018, t_teste_ini, color="#CBD5E1", alpha=0.65, label="Treino (jan–mar/2018)")
    ax.axvspan(
        t_teste_ini, t_teste_fim, facecolor="#94A3B8", edgecolor="#334155",
        alpha=0.45, hatch="///", lw=0.5, label="Avaliação exploratória (20 sem.)",
    )

    ax.axvline(t_2018, color="#475569", ls=":", lw=0.8)
    ax.axvline(t_teste_ini, color="black", ls="--", lw=0.9)

    pico_idx = serie_sem["d"].idxmax()
    t_pico, v_pico = serie_sem.loc[pico_idx, "semana"], serie_sem.loc[pico_idx, "d"]
    ax.annotate(
        "Pico Black Friday\n(Nov/2017)",
        xy=(t_pico, v_pico),
        xytext=(pd.to_datetime("2017-05-01"), v_pico * 0.90),
        fontsize=6.3, ha="center",
        arrowprops=dict(arrowstyle="->", color="black", lw=0.7),
    )

    ax.set_ylim(0, v_pico * 1.52)
    ax.set_ylabel("Demanda semanal (itens)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_mes_ano_pt))
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", ls=":", lw=0.4, color="#CBD5E1")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=6.0)
    plt.tight_layout(pad=0.2)
    salvar_fig(fig, "fig2_protocolo_origem_movel")

    # --------------------------------------------------------------------------
    # FIG. 5 DO ARTIGO: fig5_forest_plot_pareado (M3 OOS + H3 Malha Comum 141)
    # --------------------------------------------------------------------------
    def pegar_linha(df, cond):
        sub = df[cond]
        assert len(sub) == 1, f"Esperado 1 linha, obtido {len(sub)}"
        return sub.iloc[0]

    CEN_BASE = "Base (P1 | 4c/0,5c | 1,3B)"
    CEN_8C = "Alta Penalidade (8c/0,5c)"
    CEN_10B = "Cap. Restrita (1,0B)"

    itens_fp = [
        ("Base: B1 vs. B0", pegar_linha(df_sens_ic, (df_sens_ic["Cenario"] == CEN_BASE) & (df_sens_ic["comparacao"] == "B1_Naive vs B0_Media"))),
        ("Base: M0 vs. B0", pegar_linha(df_sens_ic, (df_sens_ic["Cenario"] == CEN_BASE) & (df_sens_ic["comparacao"] == "M0_RandomForest vs B0_Media"))),
        ("Base: M1 vs. B0", pegar_linha(df_sens_ic, (df_sens_ic["Cenario"] == CEN_BASE) & (df_sens_ic["comparacao"] == "M1_XGB_Pontual vs B0_Media"))),
        ("Base: M1 vs. B1", pegar_linha(df_sens_ic, (df_sens_ic["Cenario"] == CEN_BASE) & (df_sens_ic["comparacao"] == "M1_XGB_Pontual vs B1_Naive"))),
        ("Base: B2 vs. M1", pegar_linha(df_sens_ic, (df_sens_ic["Cenario"] == CEN_BASE) & (df_sens_ic["comparacao"] == "B2_Croston_SBA vs M1_XGB_Pontual"))),
        ("Base: M2 vs. M1", pegar_linha(df_sens_ic, (df_sens_ic["Cenario"] == CEN_BASE) & (df_sens_ic["comparacao"] == "M2_XGB_Quantil vs M1_XGB_Pontual"))),
        ("Base: M3 vs. M1", pegar_linha(df_sens_ic, (df_sens_ic["Cenario"] == CEN_BASE) & (df_sens_ic["comparacao"] == "M3_Estocastico vs M1_XGB_Pontual"))),
        ("Base: M3 vs. B1", pegar_linha(df_sens_ic, (df_sens_ic["Cenario"] == CEN_BASE) & (df_sens_ic["comparacao"] == "M3_Estocastico vs B1_Naive"))),
        ("8c/0,5c: M3 vs. M1", pegar_linha(df_sens_ic, (df_sens_ic["Cenario"] == CEN_8C) & (df_sens_ic["comparacao"] == "M3_Estocastico vs M1_XGB_Pontual"))),
        ("8c/0,5c: M3 vs. B1", pegar_linha(df_sens_ic, (df_sens_ic["Cenario"] == CEN_8C) & (df_sens_ic["comparacao"] == "M3_Estocastico vs B1_Naive"))),
        ("1,0xB: M3 vs. M1", pegar_linha(df_sens_ic, (df_sens_ic["Cenario"] == CEN_10B) & (df_sens_ic["comparacao"] == "M3_Estocastico vs M1_XGB_Pontual"))),
        ("1,0xB: M3 vs. B1", pegar_linha(df_sens_ic, (df_sens_ic["Cenario"] == CEN_10B) & (df_sens_ic["comparacao"] == "M3_Estocastico vs B1_Naive"))),
        ("H3 Denso: M2 vs. M1", pegar_linha(df_h3_comum, (df_h3_comum["estrato"] == "Denso") & (df_h3_comum["comparacao"] == "M2_XGB_Quantil vs M1_XGB_Pontual"))),
        ("H3 Esparso: M2 vs. M1", pegar_linha(df_h3_comum, (df_h3_comum["estrato"] == "Esparso") & (df_h3_comum["comparacao"] == "M2_XGB_Quantil vs M1_XGB_Pontual"))),
        ("H3 DiD: M2 vs. M1", pegar_linha(df_h3_comum, (df_h3_comum["estrato"] == "DiD (Esparso - Denso)") & (df_h3_comum["comparacao"] == "M2_XGB_Quantil vs M1_XGB_Pontual"))),
        ("H3 DiD: M3 vs. M1", pegar_linha(df_h3_comum, (df_h3_comum["estrato"] == "DiD (Esparso - Denso)") & (df_h3_comum["comparacao"] == "M3_Estocastico vs M1_XGB_Pontual"))),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 4.15), sharey=True)
    y_pos = np.arange(len(itens_fp))[::-1]

    for idx, (_, row) in enumerate(itens_fp):
        y = y_pos[idx]
        sig_c = bool(row["sig_pct"])
        m_c, lo_c, hi_c = row["diff_pct_media"], row["ic95_pct_low"], row["ic95_pct_high"]
        ax1.errorbar(
            m_c, y, xerr=[[m_c - lo_c], [hi_c - m_c]], fmt="o",
            color="black", mfc="black" if sig_c else "white",
            markersize=4.5, elinewidth=1.0, capsize=2.2, zorder=3,
        )
        sig_n = bool(row["sig_ns"])
        m_n, lo_n, hi_n = row["diff_ns_pp"], row["ic95_ns_low"], row["ic95_ns_high"]
        ax2.errorbar(
            m_n, y, xerr=[[m_n - lo_n], [hi_n - m_n]], fmt="o",
            color="black", mfc="black" if sig_n else "white",
            markersize=4.5, elinewidth=1.0, capsize=2.2, zorder=3,
        )

    for ax in (ax1, ax2):
        ax.axvline(0, color="#64748B", ls="--", lw=0.9, zorder=1)
        ax.axhline(y_pos[7] - 0.5, color="#94A3B8", ls=":", lw=0.8)
        ax.axhline(y_pos[11] - 0.5, color="#94A3B8", ls=":", lw=0.8)
        ax.grid(axis="x", ls=":", lw=0.4, color="#CBD5E1")
        ax.xaxis.set_major_formatter(fmt_pt(0))

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([it[0] for it in itens_fp], fontsize=7.0)
    ax1.set_xlabel(r"(a) $\Delta$ Custo proxy (% ou p.p. no DiD) — menor é melhor")
    ax2.set_xlabel(r"(b) $\Delta$ Nível de serviço (p.p.) — maior é melhor")

    handles_fp = [
        Line2D([0], [0], marker="o", color="black", mfc="black", lw=1.0, markersize=4.5, label="IC 95% exclui zero"),
        Line2D([0], [0], marker="o", color="black", mfc="white", lw=1.0, markersize=4.5, label="IC 95% inclui zero"),
    ]
    ax2.legend(handles=handles_fp, loc="lower right", frameon=True, facecolor="white", edgecolor="black", fontsize=6.4)
    plt.tight_layout(pad=0.35)
    salvar_fig(fig, "fig5_forest_plot_pareado")

    # --------------------------------------------------------------------------
    # FIG. 6 DO ARTIGO: fig7_fronteira_custo_servico
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 2.75),
        gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.48},
    )

    ordem_a = [
        ("B0_Media", "B0\nMédia"),
        ("B1_Naive", "B1\nNaïve"),
        ("B2_Croston_SBA", "B2\nCroston"),
        ("M0_RandomForest", "M0\nRF"),
        ("M1_XGB_Pontual", "M1\nXGB-P"),
        ("M2_XGB_Quantil", "M2\nXGB-Q"),
        ("M3_Estocastico", "M3\nEstoc."),
    ]
    base_sub = df_sens_res[df_sens_res["Cenario"] == CEN_BASE].set_index("Estrategia")
    custos_k = [base_sub.loc[k, "Custo_Proxy_Medio"] / 1000.0 for k, _ in ordem_a]
    servs_a = [base_sub.loc[k, "Servico_pct"] for k, _ in ordem_a]
    x_a = np.arange(len(ordem_a))

    cores_bar = ["#D1D5DB", "#9CA3AF", "#9CA3AF", "#6B7280", "#6B7280", "#4B5563", "#111827"]
    bars = ax1.bar(x_a, custos_k, width=0.58, color=cores_bar, edgecolor="black", lw=0.7, zorder=2)
    for b_i, h in zip(bars, custos_k):
        ax1.text(
            b_i.get_x() + b_i.get_width() / 2.0, h + 0.9, f"{h:.1f}".replace(".", ","),
            ha="center", va="bottom", fontsize=6.4,
        )

    ax1.set_xticks(x_a)
    ax1.set_xticklabels([rot for _, rot in ordem_a], fontsize=6.5)
    ax1.set_ylabel("Custo proxy médio (mil)")
    ax1.set_ylim(0, 62.0)
    ax1.yaxis.set_major_formatter(fmt_pt(0))
    ax1.grid(axis="y", ls=":", lw=0.4, color="#CBD5E1")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_visible(True)
    ax1_r.plot(x_a, servs_a, color="black", ls="--", marker="o", mfc="white", markersize=4.2, lw=1.0, zorder=4)
    ax1_r.set_ylabel("Nível de serviço (%)", fontsize=7.5, labelpad=4)
    ax1_r.set_ylim(50, 102)
    ax1_r.yaxis.set_major_formatter(fmt_pt(0))
    ax1.set_title("(a) Cenário base (P1 | 4c/0,5c | 1,3B)", fontsize=8.0, pad=5)

    regimes_b = [
        (CEN_BASE, "Base (4c/0,5c)", "white", "black", 1.0),
        (CEN_8C, "Alta pen. (8c)", "#111827", "black", 1.0),
        (CEN_10B, "Cap. restr. (1,0B)", "#9CA3AF", "black", 1.0),
    ]
    est_marc = [
        ("B1_Naive", "^", "B1 Naïve"),
        ("M1_XGB_Pontual", "s", "M1 XGB-P"),
        ("M2_XGB_Quantil", "D", "M2 XGB-Q"),
        ("M3_Estocastico", "o", "M3 Estoc. (OOS)"),
    ]

    for cen_key, _, fc, ec, lw_m in regimes_b:
        sub_r = df_sens_res[df_sens_res["Cenario"] == cen_key].set_index("Estrategia")
        for est_k, mk, _ in est_marc:
            xv = sub_r.loc[est_k, "Servico_pct"]
            yv = sub_r.loc[est_k, "Custo_Proxy_Medio"] / 1000.0
            ax2.scatter(xv, yv, marker=mk, s=36, facecolor=fc, edgecolor=ec, linewidths=lw_m, zorder=3)

    ax2.set_xlabel("Nível de serviço (%) — maior é melhor")
    ax2.set_ylabel("Custo proxy médio (mil)", labelpad=4)
    ax2.set_xlim(81.5, 97.5)
    ax2.set_ylim(33.5, 56.5)
    ax2.xaxis.set_major_formatter(fmt_pt(1))
    ax2.yaxis.set_major_formatter(fmt_pt(1))
    ax2.grid(True, ls=":", lw=0.4, color="#CBD5E1")
    ax2.set_title("(b) Fronteira custo × serviço por regime", fontsize=8.0, pad=5)

    leg_f2 = [
        Line2D([0], [0], marker="^", color="w", mfc="#6B7280", mec="black", markersize=5.2, label="B1 Naïve"),
        Line2D([0], [0], marker="s", color="w", mfc="#6B7280", mec="black", markersize=5.2, label="M1 XGB-P"),
        Line2D([0], [0], marker="D", color="w", mfc="#6B7280", mec="black", markersize=4.8, label="M2 XGB-Q"),
        Line2D([0], [0], marker="o", color="w", mfc="#6B7280", mec="black", markersize=5.2, label="M3 (OOS)"),
        Line2D([0], [0], marker="o", color="w", mfc="white", mec="black", markersize=5.2, label="Base (4c)"),
        Line2D([0], [0], marker="o", color="w", mfc="#111827", mec="black", markersize=5.2, label="Alta pen. (8c)"),
        Line2D([0], [0], marker="o", color="w", mfc="#9CA3AF", mec="black", markersize=5.2, label="Cap. restr. (1,0B)"),
    ]
    ax2.legend(
        handles=leg_f2, loc="upper right", ncol=2, frameon=True,
        facecolor="white", edgecolor="black", fontsize=5.8, columnspacing=0.7, handletextpad=0.35,
    )
    salvar_fig(fig, "fig7_fronteira_custo_servico")

    # --------------------------------------------------------------------------
    # FIG. 7 DO ARTIGO: fig6_custo_razao_penalidade
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.5, 2.55))

    estilos_grade = [
        ("B1_Naive", "B1 Naïve", "#6B7280", ":", "^", 4.0, 1.1),
        ("M1_XGB_Pontual", "M1 XGB-Pontual", "#374151", "--", "s", 3.8, 1.1),
        ("M2_XGB_Quantil", "M2 XGB-Quantil", "#4B5563", "-.", "D", 3.6, 1.1),
        ("M3_InSample", "M3 (in-sample)", "#9CA3AF", ":", "v", 3.6, 1.0),
        ("M3_Estocastico", "M3 Estoc. (OOS)", "#000000", "-", "o", 4.2, 1.5),
    ]
    for est, lbl, cor, ls, mk, ms, lw in estilos_grade:
        sub = df_grade[df_grade["estrategia"] == est].sort_values("razao_pm_pp")
        ax.plot(
            sub["razao_pm_pp"], sub["custo_proxy_medio"] / 1000.0,
            label=lbl, color=cor, ls=ls, marker=mk, markersize=ms,
            mfc="white" if est in ("B1_Naive", "M3_InSample") else cor, lw=lw,
        )

    ax.axvline(8.0, color="#64748B", ls=":", lw=0.85)
    ax.text(8.25, 48.2, "Base (8:1)", fontsize=6.5, color="#334155", va="top")

    ax.set_xticks([2.5, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0])
    ax.xaxis.set_major_formatter(fmt_pt(1))
    ax.yaxis.set_major_formatter(fmt_pt(0))
    ax.set_xlabel(r"Razão de penalidade $p^-/p^+$ ($p^+ = 0{,}5c$)")
    ax.set_ylabel("Custo proxy médio semanal (mil)")
    ax.set_ylim(24.5, 51.5)
    ax.grid(True, ls=":", lw=0.4, color="#CBD5E1")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=6.0)
    plt.tight_layout(pad=0.2)
    salvar_fig(fig, "fig6_custo_razao_penalidade")

    # --------------------------------------------------------------------------
    # FIG. 8 DO ARTIGO: fig3_mecanismo_jornaleiro_spsp (SP_SP em 11/06/2018)
    # --------------------------------------------------------------------------
    alvo_sem = pd.to_datetime("2018-06-11")
    row_sp = df_sp_res[df_sp_res["semana"] == alvo_sem].iloc[0]
    cen_sp = df_sp_cen[df_sp_cen["semana"] == alvo_sem]["demanda_cenario"].values

    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    counts, _, _ = ax.hist(
        cen_sp, bins=12, color="#CBD5E1", edgecolor="#475569", lw=0.6,
        alpha=0.85, label="50 cenários SAA (resíduos OOS)",
    )

    v_m2 = row_sp["prev_M2"]
    v_m1 = row_sp["prev_M1"]
    v_ins = row_sp["dec_M3_InSample_AMPL"]
    v_m3 = row_sp["dec_M3_AMPL"]
    v_real = row_sp["d_real"]

    ax.axvline(v_m2, color="#6B7280", ls=":", lw=1.2, label=f"M2 Quantílico ({v_m2:.0f})")
    ax.axvline(v_m1, color="#475569", ls="-.", lw=1.2, label=f"M1 Pontual ({v_m1:.0f})")
    ax.axvline(v_ins, color="#94A3B8", ls=":", lw=1.1, label=f"M3 in-sample ({v_ins:.0f})")
    ax.axvline(v_m3, color="#000000", ls="-", lw=1.7, label=f"M3 OOS / AMPL ({v_m3:.0f})")
    ax.axvline(v_real, color="#1E293B", ls="--", lw=1.2, label=f"Demanda real ({v_real:.0f})")

    ax.set_ylim(0, max(counts) * 1.80)
    ax.set_xlabel("Demanda semanal em SP_SP (itens)")
    ax.set_ylabel("Frequência (em 50 cenários)")
    ax.xaxis.set_major_formatter(fmt_pt(0))
    ax.yaxis.set_major_formatter(fmt_pt(0))
    ax.grid(axis="y", ls=":", lw=0.4, color="#CBD5E1")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=5.8)
    plt.tight_layout(pad=0.2)
    salvar_fig(fig, "fig3_mecanismo_jornaleiro_spsp")

    # --------------------------------------------------------------------------
    # FIG. 9 DO ARTIGO: fig4_calibracao_quantis
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    taus_pct = df_cal["tau"].values * 100.0

    ax.plot([0, 100], [0, 100], color="#94A3B8", ls=":", lw=0.9, label="Calibração ideal")
    ax.plot(
        taus_pct, df_cal["cob_M2_treino"], color="#4B5563", ls="--", marker="o",
        mfc="white", markersize=4.2, lw=1.1, label="M2 Quantil (treino)",
    )
    ax.plot(
        taus_pct, df_cal["cob_M2_teste"], color="#4B5563", ls="-", marker="o",
        mfc="#4B5563", markersize=4.2, lw=1.2, label="M2 Quantil (teste)",
    )
    ax.plot(
        taus_pct, df_cal["cob_M1res_ins_teste"], color="#9CA3AF", ls=":", marker="s",
        mfc="white", markersize=4.2, lw=1.1, label="M1+res. in-sample (teste)",
    )
    ax.plot(
        taus_pct, df_cal["cob_M1res_oos_teste"], color="#000000", ls="-", marker="s",
        mfc="#000000", markersize=4.4, lw=1.5, label="M1+res. OOS 26s (teste)",
    )

    ax.set_xticks([10.0, 50.0, 66.67, 90.0])
    ax.set_xticklabels(["10", "50", "66,7", "90"])
    ax.set_xlim(4, 96)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(fmt_pt(0))
    ax.set_xlabel(r"Quantil nominal alvo $\tau$ (%)")
    ax.set_ylabel("Cobertura empírica simples (%)")
    ax.grid(True, ls=":", lw=0.4, color="#CBD5E1")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=5.9)
    plt.tight_layout(pad=0.2)
    salvar_fig(fig, "fig4_calibracao_quantis")

    # --------------------------------------------------------------------------
    # FIG. 10 DO ARTIGO: fig_curva_aprendizagem_m2 (Experimento 3a)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"wspace": 0.28})

    sub_lr05 = df_curva_m2[(df_curva_m2["learning_rate"] == 0.05) & (df_curva_m2["max_depth"] == 4)]
    sub_lr10 = df_curva_m2[(df_curva_m2["learning_rate"] == 0.10) & (df_curva_m2["max_depth"] == 4)]

    grupos_plot = [
        ("SP_SP", "SP_SP (maior rota)", "#000000", "o"),
        ("Top 5", "Top 5 volume", "#4B5563", "s"),
        ("Todos Top-30", "Todos Top-30", "#6B7280", "^"),
        ("Demais 25", "Demais 25 rotas", "#9CA3AF", "D"),
    ]

    for g_key, g_lbl, cor, mk in grupos_plot:
        g05 = sub_lr05[sub_lr05["grupo"] == g_key].sort_values("n_estimators")
        g10 = sub_lr10[sub_lr10["grupo"] == g_key].sort_values("n_estimators")

        ax1.plot(
            g05["n_estimators"], g05["pinball"], color=cor, ls="--", marker=mk,
            mfc="white", markersize=3.6, lw=1.0,
        )
        ax1.plot(
            g10["n_estimators"], g10["pinball"], color=cor, ls="-", marker=mk,
            mfc=cor, markersize=3.6, lw=1.25, label=g_lbl,
        )

        ax2.plot(
            g05["n_estimators"], g05["cob_simples_pct"], color=cor, ls="--", marker=mk,
            mfc="white", markersize=3.6, lw=1.0,
        )
        ax2.plot(
            g10["n_estimators"], g10["cob_simples_pct"], color=cor, ls="-", marker=mk,
            mfc=cor, markersize=3.6, lw=1.25,
        )

    ax1.set_yscale("log")
    ax1.set_ylim(2.2, 320)
    ax1.set_yticks([3, 10, 30, 100, 250])
    ax1.set_yticklabels(["3", "10", "30", "100", "250"])
    ax1.set_xlabel("Número de árvores (n_estimators)")
    ax1.set_ylabel(r"Perda pinball em $\tau^*=66{,}7\%$ (escala log)")
    ax1.set_title("(a) Convergência da perda pinball (validação)", fontsize=8.0, pad=5)
    ax1.grid(True, which="major", ls=":", lw=0.4, color="#CBD5E1")

    ax2.axhline(66.67, color="#334155", ls=":", lw=0.95)
    ax2.text(985, 68.5, r"Alvo $\tau^*=66{,}7\%$", ha="right", va="bottom", fontsize=6.2, color="#334155")
    ax2.set_ylim(-3, 78)
    ax2.yaxis.set_major_formatter(fmt_pt(0))
    ax2.set_xlabel("Número de árvores (n_estimators)")
    ax2.set_ylabel("Cobertura empírica simples (%)")
    ax2.set_title("(b) Cobertura simples por porte (validação)", fontsize=8.0, pad=5)
    ax2.grid(True, ls=":", lw=0.4, color="#CBD5E1")

    leg_curva = [
        Line2D([0], [0], color="#000000", marker="o", lw=1.2, markersize=3.8, label="SP_SP"),
        Line2D([0], [0], color="#4B5563", marker="s", lw=1.2, markersize=3.8, label="Top 5"),
        Line2D([0], [0], color="#6B7280", marker="^", lw=1.2, markersize=3.8, label="Top-30"),
        Line2D([0], [0], color="#9CA3AF", marker="D", lw=1.2, markersize=3.8, label="Demais 25"),
        Line2D([0], [0], color="black", ls="-", lw=1.2, label="lr = 0,10 (melhor val.)"),
        Line2D([0], [0], color="black", ls="--", lw=1.0, label="lr = 0,05 (congelada)"),
    ]
    ax2.legend(
        handles=leg_curva, loc="lower right", ncol=2, frameon=True,
        facecolor="white", edgecolor="black", fontsize=5.7, columnspacing=0.7,
    )
    salvar_fig(fig, "fig_curva_aprendizagem_m2")

    # --------------------------------------------------------------------------
    # FIG. 11 DO ARTIGO (APÊNDICE A): figA1_custo_semanal_apendice
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.16, 2.45))

    est_ap = [
        ("Oraculo", "Oráculo (ex post)", "#9CA3AF", ":", None, 1.2),
        ("B1_Naive", "B1 Naïve", "#6B7280", "--", "^", 1.1),
        ("M1_XGB_Pontual", "M1 XGB-Pontual", "#374151", "-.", "s", 1.1),
        ("M3_Estocastico", "M3 Estocástico (OOS)", "#000000", "-", "o", 1.5),
    ]
    for est, lbl, cor, ls, mk, lw in est_ap:
        sub = df_dec_base[df_dec_base["estrategia"] == est].sort_values("semana")
        ax.plot(
            sub["semana"], sub["custo_total"] / 1000.0, label=lbl, color=cor, ls=ls,
            marker=mk, markersize=3.6 if mk else 0,
            mfc="white" if est == "B1_Naive" else cor, lw=lw,
        )

    semanas_unicas = sorted(df_dec_base["semana"].unique())
    ax.set_xticks(semanas_unicas[::2])
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_dia_mes_pt))
    ax.yaxis.set_major_formatter(fmt_pt(0))
    ax.set_xlabel("Origem semanal de avaliação (2018)")
    ax.set_ylabel("Custo proxy semanal (mil)")
    ax.set_ylim(11, 63.5)
    ax.grid(True, ls=":", lw=0.4, color="#CBD5E1")
    ax.legend(loc="upper right", ncol=4, frameon=True, facecolor="white", edgecolor="black", fontsize=6.4)
    plt.tight_layout(pad=0.25)
    salvar_fig(fig, "figA1_custo_semanal_apendice")

    # --------------------------------------------------------------------------
    # DIAGRAMAS ESQUEMÁTICOS (FIGS. 1 E 3 DO ARTIGO)
    # --------------------------------------------------------------------------
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # FIG. 1 DO ARTIGO: fig_linha_tempo_decisao
    fig, ax = plt.subplots(figsize=(7.16, 2.35))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.05)
    ax.axis("off")

    etapas = [
        {
            "x": 0.12, "w": 2.15,
            "titulo": "1. Histórico Passado",
            "sub": r"($t < t_0$)",
            "corpo": "Demanda observada,\nproxies de custo $c_l$ e\najuste dos modelos.",
            "fc": "#F1F5F9", "ec": "#475569", "hc": "#1E293B",
            "tick": r"$t < t_0$",
        },
        {
            "x": 2.70, "w": 2.15,
            "titulo": "2. Decisão Antecipada",
            "sub": r"(Segunda-feira $t_0$)",
            "corpo": "Define-se a reserva $y_l$\npor corredor, sujeita\na $B_{t_0}$ e $U_l$.",
            "fc": "#EFF6FF", "ec": "#1D4ED8", "hc": "#1E3A8A",
            "tick": r"Início ($t_0$)",
        },
        {
            "x": 5.20, "w": 2.15,
            "titulo": "3. Realização",
            "sub": r"(Semana $[t_0,\, t_0+6]$)",
            "corpo": "Pedidos chegam e\nconcretizam a demanda\nreal $d_{l,t_0}$ por rota.",
            "fc": "#ECFDF5", "ec": "#047857", "hc": "#065F46",
            "tick": r"Durante a semana",
        },
        {
            "x": 7.70, "w": 2.18,
            "titulo": "4. Apuração Ex Post",
            "sub": "(Fim da semana)",
            "corpo": "Falta $u_l^- = (d_l - y_l)^+$\nExcesso $u_l^+ = (y_l - d_l)^+$\nCusto e nível de serviço.",
            "fc": "#FFFBEB", "ec": "#B45309", "hc": "#78350F",
            "tick": "Fechamento",
        },
    ]

    y_box, h_box = 0.88, 1.65
    for idx, e in enumerate(etapas):
        box = FancyBboxPatch(
            (e["x"], y_box), e["w"], h_box,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=e["fc"], edgecolor=e["ec"], linewidth=1.25, zorder=2,
        )
        ax.add_patch(box)

        cx = e["x"] + e["w"] / 2.0
        ax.text(cx, y_box + h_box - 0.24, e["titulo"], ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=e["hc"], zorder=3)
        ax.text(cx, y_box + h_box - 0.50, e["sub"], ha="center", va="center",
                fontsize=7.3, style="italic", color=e["ec"], zorder=3)
        ax.plot([e["x"] + 0.15, e["x"] + e["w"] - 0.15],
                [y_box + h_box - 0.68, y_box + h_box - 0.68],
                color=e["ec"], linewidth=0.6, alpha=0.45, zorder=3)
        ax.text(cx, y_box + 0.48, e["corpo"], ha="center", va="center",
                fontsize=7.3, color="#1F2937", linespacing=1.35, zorder=3)

        if idx < len(etapas) - 1:
            x_ini = e["x"] + e["w"] + 0.05
            x_fim = etapas[idx + 1]["x"] - 0.05
            ax.annotate(
                "", xy=(x_fim, y_box + h_box / 2.0), xytext=(x_ini, y_box + h_box / 2.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32",
                                color="#334155", lw=1.15),
                zorder=4,
            )

    x_bar = 2.485
    ax.plot([x_bar, x_bar], [0.62, 2.72], linestyle="--", color="#DC2626", lw=1.15, zorder=5)
    ax.text(x_bar, 2.86, "Barreira causal (apenas dados passados)",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color="#B91C1C")

    y_axis = 0.42
    ax.annotate(
        "", xy=(9.92, y_axis), xytext=(0.10, y_axis),
        arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.35",
                        color="#64748B", lw=1.0),
        zorder=1,
    )
    for e in etapas:
        cx = e["x"] + e["w"] / 2.0
        ax.plot(cx, y_axis, marker="o", markersize=4.5, color=e["ec"], zorder=3)
        ax.text(cx, 0.16, e["tick"], ha="center", va="center", fontsize=7.2, color="#334155")

    plt.tight_layout(pad=0.15)
    salvar_fig(fig, "fig_linha_tempo_decisao")

    # FIG. 3 DO ARTIGO: fig_pipeline_completo
    fig, ax = plt.subplots(figsize=(7.16, 2.20))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 3.05)
    ax.axis("off")

    blocos = [
        {
            "x": 0.12, "w": 1.82,
            "num": "Etapa 1", "titulo": "Dados Brutos",
            "corpo": "6 tabelas Olist\n(97.585 pedidos\nelegíveis)",
            "fc": "#F1F5F9", "ec": "#475569", "hc": "#1E293B",
        },
        {
            "x": 2.22, "w": 1.82,
            "num": "Etapa 2", "titulo": "Grade Semanal",
            "corpo": "416 corredores\n× 106 semanas\n(zeros explícitos)",
            "fc": "#F1F5F9", "ec": "#475569", "hc": "#1E293B",
        },
        {
            "x": 4.32, "w": 1.82,
            "num": "Etapa 3", "titulo": "Atributos Causais",
            "corpo": "12 variáveis\n(shift(1) + ffill)\nCanary Test = 0",
            "fc": "#EFF6FF", "ec": "#1D4ED8", "hc": "#1E3A8A",
        },
        {
            "x": 6.42, "w": 1.82,
            "num": "Etapa 4", "titulo": "Previsão (t < t₀)",
            "corpo": "6 famílias (B0–M2)\n+ 50 cenários\nde resíduos (M3)",
            "fc": "#EFF6FF", "ec": "#1D4ED8", "hc": "#1E3A8A",
        },
        {
            "x": 8.52, "w": 1.88,
            "num": "Etapa 5", "titulo": "Otimização AMPL",
            "corpo": "LP (HiGHS) com\nproxies cₗ, Bₜ₀, Uₗ\n→ reservas yₗ*",
            "fc": "#ECFDF5", "ec": "#047857", "hc": "#065F46",
        },
        {
            "x": 10.68, "w": 1.86,
            "num": "Etapa 6", "titulo": "Avaliação Ex Post",
            "corpo": "Demanda real dₗ,ₜ₀\nCusto, serviço e\nblock bootstrap",
            "fc": "#FFFBEB", "ec": "#B45309", "hc": "#78350F",
        },
    ]

    y_box, h_box = 0.85, 1.65
    loop_box = FancyBboxPatch(
        (4.18, 0.30), 8.42, 2.55,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#F8FAFC", edgecolor="#94A3B8", linestyle="--", linewidth=1.0, zorder=1,
    )
    ax.add_patch(loop_box)
    ax.text(8.39, 2.71, "Laço de origem móvel semanal (20 origens consecutivas: Abr–Ago/2018, h = 1)",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color="#334155", zorder=2)
    ax.text(2.08, 2.71, "ETL e preparação (offline)",
            ha="center", va="center", fontsize=7.4, style="italic", color="#475569", zorder=2)

    for idx, b in enumerate(blocos):
        box = FancyBboxPatch(
            (b["x"], y_box), b["w"], h_box,
            boxstyle="round,pad=0.03,rounding_size=0.10",
            facecolor=b["fc"], edgecolor=b["ec"], linewidth=1.2, zorder=3,
        )
        ax.add_patch(box)

        cx = b["x"] + b["w"] / 2.0
        ax.text(cx, y_box + h_box - 0.21, b["num"], ha="center", va="center",
                fontsize=6.8, fontweight="bold", color=b["ec"], zorder=4)
        ax.text(cx, y_box + h_box - 0.45, b["titulo"], ha="center", va="center",
                fontsize=7.6, fontweight="bold", color=b["hc"], zorder=4)
        ax.plot([b["x"] + 0.14, b["x"] + b["w"] - 0.14],
                [y_box + h_box - 0.63, y_box + h_box - 0.63],
                color=b["ec"], linewidth=0.55, alpha=0.45, zorder=4)
        ax.text(cx, y_box + 0.47, b["corpo"], ha="center", va="center",
                fontsize=6.9, color="#1F2937", linespacing=1.35, zorder=4)

        if idx < len(blocos) - 1:
            x_ini = b["x"] + b["w"] + 0.03
            x_fim = blocos[idx + 1]["x"] - 0.03
            ax.annotate(
                "", xy=(x_fim, y_box + h_box / 2.0), xytext=(x_ini, y_box + h_box / 2.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.28",
                                color="#334155", lw=1.1),
                zorder=5,
            )

    ax.annotate(
        "", xy=(5.23, 0.78), xytext=(11.55, 0.78),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.18,head_length=0.28",
            connectionstyle="arc3,rad=-0.07",
            color="#64748B", lw=1.0, linestyle=":",
        ),
        zorder=4,
    )
    ax.text(8.39, 0.46, "Avança uma semana (t₀ ← t₀ + 7 dias) e expande a janela de treino",
            ha="center", va="center", fontsize=6.9, style="italic", color="#475569", zorder=4)

    plt.tight_layout(pad=0.12)
    salvar_fig(fig, "fig_pipeline_completo")


# ==============================================================================
# 8. ORQUESTRAÇÃO PRINCIPAL (CLI)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Pipeline Reprodutível PFC2 (UFG / EMC)")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória fixa (padrão: 42)")
    parser.add_argument("--data-dir", type=str, default=None, help="Diretório local dos CSVs da Olist")
    parser.add_argument("--out-dir", type=str, default="artigo_outputs", help="Diretório de saída")
    parser.add_argument(
        "--check-determinism",
        action="store_true",
        help="Reexecuta o cenário base ao final para verificar diferença 0,00 bit a bit",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(args.seed)
    params_xgb, _ = obter_params_congelados(args.seed)

    ampl = AMPL()
    env_info = registrar_ambiente(ampl, args.out_dir)
    print("=== AMBIENTE AUDITADO ===")
    for k, v in env_info.items():
        print(f"  {k}: {v}")

    # 1. ETL, Features causais, Canary Test e Estatísticas Descritivas
    dfs = carregar_dados_olist(args.data_dir)
    df_grade, df_itens_bruto, orders_valid = executar_etl_blindado(dfs)
    df_analitica = criar_features_sem_vazamento(df_grade, df_itens_bruto)
    executar_canary_test(df_grade, df_itens_bruto)
    print("PASSOU NO TESTE CAUSAL (CANARY TEST): 0 vazamento de t >= t0 nas 12 features!")

    # Seleção Top-30 estritamente < 2018-01-01
    hist_pre = df_analitica[df_analitica["semana"] < pd.to_datetime(DATA_CORTE_PRE_TESTE)]
    top30 = sorted(hist_pre.groupby("corredor")["d"].sum().nlargest(30).index.tolist())

    exportar_estatisticas_descritivas(dfs, df_grade, df_itens_bruto, orders_valid, top30, args.out_dir)

    # Exportação EDA
    eda_sem = (
        df_grade.groupby("semana")
        .agg(demanda_total=("d", "sum"), corredores_ativos=("d", lambda s: (s > 0).sum()))
        .reset_index()
    )
    eda_sem.to_csv(os.path.join(args.out_dir, "eda_serie_semanal.csv"), index=False)

    t_ini_teste = pd.to_datetime("2018-04-02")
    hist_26s = df_analitica[
        (df_analitica["semana"] >= (t_ini_teste - pd.Timedelta(weeks=26)))
        & (df_analitica["semana"] < t_ini_teste)
    ]
    eda_corr = (
        df_grade.groupby("corredor")
        .agg(vol_total=("d", "sum"), prop_zeros_total=("d", lambda s: (s == 0).mean()))
        .reset_index()
    )
    eda_corr[["uf_orig", "uf_dest"]] = eda_corr["corredor"].str.split("_", expand=True)
    eda_corr["is_intra"] = eda_corr["uf_orig"] == eda_corr["uf_dest"]
    eda_corr["is_top30"] = eda_corr["corredor"].isin(top30)
    prop_z_26s = hist_26s.groupby("corredor")["d"].apply(lambda s: (s == 0).mean()).rename("prop_zeros_pre26s")
    eda_corr = eda_corr.merge(prop_z_26s, on="corredor", how="left")
    eda_corr.to_csv(os.path.join(args.out_dir, "eda_corredores.csv"), index=False)

    # 2. Resíduos OOS (h=1) de M1 no Top-30
    print("1/7 Calculando erros h=1 fora da amostra do M1 (Top-30, 03/07/2017 a 13/08/2018)...")
    erros_oos_top30 = calcular_erros_oos_m1(df_analitica, top30, params_xgb=params_xgb)
    erros_oos_top30.to_csv(os.path.join(args.out_dir, "erros_oos_m1_top30.csv"), index=False)

    # 3. Cenário Base + Sensibilidades (Tabelas V e VI)
    print("2/7 Rodando cenário Base e Sensibilidades (M3 OOS + M3 In-Sample comparação)...")
    tempos_solve = {"S1_det": [], "S50_est": []}
    cenarios_sens = [
        ("Base (P1 | 4c/0,5c | 1,3B)", "P1", 4.0, 0.5, 1.3, True),
        ("Proxy P2 (Peso/Vol)", "P2", 4.0, 0.5, 1.3, False),
        ("Proxy P3 (kg*km)", "P3", 4.0, 0.5, 1.3, False),
        ("Alta Penalidade (8c/0,5c)", "P1", 8.0, 0.5, 1.3, False),
        ("Cap. Restrita (1,0B)", "P1", 4.0, 0.5, 1.0, False),
    ]

    dfs_sens_sem, linhas_sens_res, linhas_sens_ic = [], [], []
    df_dec_base, df_prev_base = None, None

    for nome_cen, prx, mf, me, fo, inc_all in cenarios_sens:
        df_d, df_p, df_ex_r, df_ex_c, _ = rodar_cenario_completo(
            ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, top30,
            erros_oos=erros_oos_top30, proxy=prx, mult_falta=mf, mult_excesso=me,
            fator_orc=fo, S_cenarios=50, incluir_todos_baselines=inc_all,
            incluir_insample=True,
            salvar_exemplo_corredor="SP_SP" if inc_all else None,
            seed=args.seed, tempos_solve=tempos_solve,
        )
        df_d["cenario"] = nome_cen
        dfs_sens_sem.append(df_d)

        if inc_all:
            df_dec_base, df_prev_base = df_d.copy(), df_p.copy()
            df_ex_r.to_csv(os.path.join(args.out_dir, "exemplo_sp_sp_resumo.csv"), index=False)
            df_ex_c.to_csv(os.path.join(args.out_dir, "exemplo_sp_sp_cenarios.csv"), index=False)

        custo_orac_med = df_d[df_d["estrategia"] == "Oraculo"]["custo_total"].mean()
        for est, grp in df_d.groupby("estrategia"):
            c_med = grp["custo_total"].mean()
            linhas_sens_res.append(
                {
                    "Cenario": nome_cen,
                    "Estrategia": est,
                    "Custo_Proxy_Medio": c_med,
                    "Regret_Media_Razoes_pct": grp["regret_pct"].mean(),
                    "Regret_Razao_Medias_pct": (c_med - custo_orac_med) / custo_orac_med * 100.0,
                    "Servico_pct": grp["nivel_servico"].mean() * 100.0,
                    "Cap_Ativa_sem": int(grp["orcamento_ativo"].sum()),
                }
            )

        if inc_all:
            pares_cen = [
                ("B1_Naive", "B0_Media"),
                ("M0_RandomForest", "B0_Media"),
                ("M1_XGB_Pontual", "B0_Media"),
                ("M1_XGB_Pontual", "B1_Naive"),
                ("B2_Croston_SBA", "M1_XGB_Pontual"),
                ("M2_XGB_Quantil", "M1_XGB_Pontual"),
                ("M2_XGB_Quantil", "B1_Naive"),
                ("M3_Estocastico", "M1_XGB_Pontual"),
                ("M3_Estocastico", "B1_Naive"),
                ("M3_InSample", "M1_XGB_Pontual"),
                ("M3_InSample", "B1_Naive"),
                ("M3_Estocastico", "M3_InSample"),
            ]
        else:
            pares_cen = [
                ("M3_Estocastico", "B1_Naive"),
                ("M3_Estocastico", "M1_XGB_Pontual"),
                ("M3_InSample", "M1_XGB_Pontual"),
                ("M3_InSample", "B1_Naive"),
                ("M3_Estocastico", "M3_InSample"),
                ("M2_XGB_Quantil", "M1_XGB_Pontual"),
                ("M2_XGB_Quantil", "B1_Naive"),
            ]

        for a, b in pares_cen:
            r_ic = bootstrap_blocos_rigoroso(df_d, a, b, b=2, n_boot=2000, seed=args.seed)
            r_ic["Cenario"] = nome_cen
            linhas_sens_ic.append(r_ic)

    pd.concat(dfs_sens_sem, ignore_index=True).to_csv(
        os.path.join(args.out_dir, "sensibilidade_semanal.csv"), index=False
    )
    pd.DataFrame(linhas_sens_res).to_csv(
        os.path.join(args.out_dir, "sensibilidade_resumo.csv"), index=False
    )
    pd.DataFrame(linhas_sens_ic).to_csv(
        os.path.join(args.out_dir, "sensibilidade_inferencia_ic.csv"), index=False
    )
    df_dec_base.to_csv(os.path.join(args.out_dir, "decisoes_base_semanal.csv"), index=False)
    df_prev_base.to_csv(os.path.join(args.out_dir, "previsoes_base_semanal.csv"), index=False)

    # 4. Tabela IV (preditiva) + Pinball/cobertura + Diagnóstico de convergência de M2
    print("3/7 Calculando Tabela IV (preditiva) e diagnóstico de convergência de M2 por porte...")
    calcular_preditiva_e_convergencia_m2(df_analitica, df_prev_base, top30, args.seed, args.out_dir)

    # 5. Calibração quantílica (M2 vs. M1+resíduos OOS vs. M1+resíduos in-sample — Fig. 9)
    print("4/7 Rodando diagnóstico de calibração quantílica (M2, M1+OOS e M1+in-sample)...")
    taus_diag = [0.10, 0.50, 2.0 / 3.0, 0.90]
    df_sub_t30 = df_analitica[df_analitica["corredor"].isin(top30)].copy()

    reg_cal = []
    for t0 in ORIGENS_TESTE:
        t0 = pd.to_datetime(t0)
        treino = df_sub_t30[df_sub_t30["semana"] < t0].copy()
        teste = df_sub_t30[df_sub_t30["semana"] == t0].copy()

        m1 = xgb.XGBRegressor(objective="reg:squarederror", **params_xgb)
        m1.fit(treino[FEATURES_COLS], treino["d"])
        tr_pred_m1 = np.maximum(0.0, m1.predict(treino[FEATURES_COLS]))
        te_pred_m1 = np.maximum(0.0, m1.predict(teste[FEATURES_COLS]))
        treino["res_m1"] = treino["d"] - tr_pred_m1

        hist_oos = erros_oos_top30[
            (erros_oos_top30["origem"] < t0)
            & (erros_oos_top30["origem"] >= t0 - pd.Timedelta(weeks=JANELA_RES_OOS_SEM))
        ]

        for tau in taus_diag:
            m2 = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=tau, **params_xgb)
            m2.fit(treino[FEATURES_COLS], treino["d"])
            tr_pred_m2 = np.maximum(0.0, m2.predict(treino[FEATURES_COLS]))
            te_pred_m2 = np.maximum(0.0, m2.predict(teste[FEATURES_COLS]))

            q_oos_map = hist_oos.groupby("corredor")["erro"].quantile(tau)
            te_pred_m1res_oos = np.maximum(0.0, te_pred_m1 + teste["corredor"].map(q_oos_map).values)

            q_ins_map = treino.groupby("corredor")["res_m1"].quantile(tau)
            tr_pred_m1res_ins = np.maximum(0.0, tr_pred_m1 + treino["corredor"].map(q_ins_map).values)
            te_pred_m1res_ins = np.maximum(0.0, te_pred_m1 + teste["corredor"].map(q_ins_map).values)

            d_te = teste["d"].values
            reg_cal.append(
                {
                    "semana": t0,
                    "tau": round(tau, 4),
                    "cob_M2_treino": float(np.mean(treino["d"].values <= tr_pred_m2) * 100.0),
                    "cob_M2_teste": float(np.mean(d_te <= te_pred_m2) * 100.0),
                    "cob_M2_teste_vol": float(np.average(d_te <= te_pred_m2, weights=d_te) * 100.0),
                    "cob_M1res_oos_teste": float(np.mean(d_te <= te_pred_m1res_oos) * 100.0),
                    "cob_M1res_oos_teste_vol": float(np.average(d_te <= te_pred_m1res_oos, weights=d_te) * 100.0),
                    "cob_M1res_ins_treino": float(np.mean(treino["d"].values <= tr_pred_m1res_ins) * 100.0),
                    "cob_M1res_ins_teste": float(np.mean(d_te <= te_pred_m1res_ins) * 100.0),
                    "cob_M1res_ins_teste_vol": float(np.average(d_te <= te_pred_m1res_ins, weights=d_te) * 100.0),
                }
            )

    pd.DataFrame(reg_cal).groupby("tau").mean(numeric_only=True).reset_index().to_csv(
        os.path.join(args.out_dir, "calibracao_quantis_treino_teste.csv"), index=False
    )

    # 6. Estratificação H3 em MALHA COMUM (141 corredores) + malhas separadas (complementar)
    print("5/7 Rodando estratificação H3 em MALHA COMUM (141 corredores) + malhas separadas...")
    t_corte_h3 = ORIGENS_TESTE.min()
    hist_ativo = df_analitica[
        (df_analitica["semana"] >= (t_corte_h3 - pd.Timedelta(weeks=26)))
        & (df_analitica["semana"] < t_corte_h3)
    ]
    stats_h3 = hist_ativo.groupby("corredor").agg(prop_zeros=("d", lambda s: (s == 0).mean())).reset_index()
    ativos_h3 = stats_h3[stats_h3["prop_zeros"] <= 0.70].copy()
    limiar_h3 = ativos_h3["prop_zeros"].median()

    corr_ativos_141 = sorted(ativos_h3["corredor"].tolist())
    corr_densos = sorted(ativos_h3[ativos_h3["prop_zeros"] <= limiar_h3]["corredor"].tolist())
    corr_esparsos = sorted(ativos_h3[ativos_h3["prop_zeros"] > limiar_h3]["corredor"].tolist())

    # (6A) Principal: malha comum (141 corredores)
    erros_oos_141 = calcular_erros_oos_m1(df_analitica, corr_ativos_141, params_xgb=params_xgb)
    df_dec_141, _, _, _, df_corr_141 = rodar_cenario_completo(
        ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, corr_ativos_141,
        erros_oos=erros_oos_141, incluir_todos_baselines=False, incluir_insample=True,
        retornar_corredor=True, seed=args.seed,
    )
    df_corr_141["estrato"] = np.where(df_corr_141["corredor"].isin(corr_densos), "Denso", "Esparso")
    df_corr_141.to_csv(os.path.join(args.out_dir, "h3_malha_comum_corredor_semana.csv"), index=False)

    chk_tot = df_corr_141.groupby(["semana", "estrategia"])["custo"].sum().reset_index()
    chk_mrg = chk_tot.merge(df_dec_141[["semana", "estrategia", "custo_total"]], on=["semana", "estrategia"])
    assert np.allclose(chk_mrg["custo"], chk_mrg["custo_total"], atol=1e-6), "Erro na agregação por estrato!"

    df_h3_agg = (
        df_corr_141.groupby(["estrato", "semana", "estrategia"], as_index=False)
        .agg(custo_total=("custo", "sum"), atendido=("atendido", "sum"), d_total=("d", "sum"))
    )
    df_h3_agg["nivel_servico"] = np.where(
        df_h3_agg["d_total"] > 0, df_h3_agg["atendido"] / df_h3_agg["d_total"], 1.0
    )

    df_denso_comum = df_h3_agg[df_h3_agg["estrato"] == "Denso"].copy()
    df_esparso_comum = df_h3_agg[df_h3_agg["estrato"] == "Esparso"].copy()

    linhas_h3_comum = []
    for est_n in ["M2_XGB_Quantil", "M3_Estocastico", "M3_InSample"]:
        r_d = bootstrap_blocos_rigoroso(df_denso_comum, est_n, "M1_XGB_Pontual", b=2, n_boot=2000, seed=args.seed)
        r_d["estrato"], r_d["n_corredores"] = "Denso", len(corr_densos)
        r_e = bootstrap_blocos_rigoroso(df_esparso_comum, est_n, "M1_XGB_Pontual", b=2, n_boot=2000, seed=args.seed)
        r_e["estrato"], r_e["n_corredores"] = "Esparso", len(corr_esparsos)
        r_did = did_estratos(
            df_denso_comum, df_esparso_comum, est_n, "M1_XGB_Pontual",
            n_total_corredores=len(corr_ativos_141), b=2, n_boot=2000, seed=args.seed,
        )
        linhas_h3_comum.extend([r_d, r_e, r_did])

    df_h3_completo = pd.DataFrame(linhas_h3_comum)
    df_h3_completo["esquema"] = "Malha Comum (141)"
    df_h3_completo.to_csv(os.path.join(args.out_dir, "h3_estratos_completo.csv"), index=False)

    # (6B) Complementar: malhas separadas
    erros_oos_den = calcular_erros_oos_m1(df_analitica, corr_densos, params_xgb=params_xgb)
    erros_oos_esp = calcular_erros_oos_m1(df_analitica, corr_esparsos, params_xgb=params_xgb)
    df_denso_sep, _, _, _, _ = rodar_cenario_completo(
        ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, corr_densos,
        erros_oos=erros_oos_den, incluir_todos_baselines=False, incluir_insample=False, seed=args.seed,
    )
    df_esparso_sep, _, _, _, _ = rodar_cenario_completo(
        ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, corr_esparsos,
        erros_oos=erros_oos_esp, incluir_todos_baselines=False, incluir_insample=False, seed=args.seed,
    )

    linhas_h3_sep = []
    for est_n in ["M2_XGB_Quantil", "M3_Estocastico"]:
        r_d = bootstrap_blocos_rigoroso(df_denso_sep, est_n, "M1_XGB_Pontual", b=2, n_boot=2000, seed=args.seed)
        r_d["estrato"], r_d["n_corredores"] = "Denso", len(corr_densos)
        r_e = bootstrap_blocos_rigoroso(df_esparso_sep, est_n, "M1_XGB_Pontual", b=2, n_boot=2000, seed=args.seed)
        r_e["estrato"], r_e["n_corredores"] = "Esparso", len(corr_esparsos)
        r_did = did_estratos(
            df_denso_sep, df_esparso_sep, est_n, "M1_XGB_Pontual",
            n_total_corredores=len(corr_ativos_141), b=2, n_boot=2000, seed=args.seed,
        )
        linhas_h3_sep.extend([r_d, r_e, r_did])

    df_h3_sep = pd.DataFrame(linhas_h3_sep)
    df_h3_sep["esquema"] = "Malhas Separadas (Complementar)"
    df_h3_sep.to_csv(os.path.join(args.out_dir, "h3_estratos_separados_complementar.csv"), index=False)

    # 7. Grade Custo Proxy x Razão de Penalidade p-/p+ (Fig. 7)
    print("6/7 Rodando grade Custo Proxy x Razão de Penalidade p-/p+ (2,5 a 16)...")
    razoes_pen = [2.5, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
    linhas_grade = []
    for r_pen in razoes_pen:
        mf = r_pen * 0.5
        tau_r = (mf - 1.0) / (mf + 0.5)
        df_g, _, _, _, _ = rodar_cenario_completo(
            ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, top30,
            erros_oos=erros_oos_top30, proxy="P1", mult_falta=mf, mult_excesso=0.5,
            fator_orc=1.3, S_cenarios=50, incluir_todos_baselines=False, incluir_insample=True,
            seed=args.seed,
        )
        for est in ["B1_Naive", "M1_XGB_Pontual", "M2_XGB_Quantil", "M3_Estocastico", "M3_InSample"]:
            sub = df_g[df_g["estrategia"] == est]
            linhas_grade.append(
                {
                    "razao_pm_pp": r_pen,
                    "mult_falta": mf,
                    "tau_critico": round(tau_r, 4),
                    "estrategia": est,
                    "custo_proxy_medio": float(sub["custo_total"].mean()),
                    "servico_pct": float(sub["nivel_servico"].mean() * 100.0),
                }
            )

    pd.DataFrame(linhas_grade).to_csv(
        os.path.join(args.out_dir, "grade_custo_penalidade.csv"), index=False
    )

    # 8. Experimento 3(a): Validação separada (out/2017–mar/2018) + Curvas de aprendizagem (Fig. 10)
    print("7/7 Rodando Experimento 3(a) (validação separada, curvas por porte e modelos ajustados)...")
    executar_experimento_3a_validacao_e_curvas(
        ampl, df_analitica, df_itens_bruto, top30, args.seed, args.out_dir
    )

    # Registro dos tempos de solução AMPL/HiGHS
    linhas_t = []
    for k, vals in tempos_solve.items():
        arr = np.array(vals) * 1000.0
        linhas_t.append(
            {
                "tipo": k,
                "n_resolucoes": len(arr),
                "media_ms": round(float(arr.mean()), 2),
                "mediana_ms": round(float(np.median(arr)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "max_ms": round(float(arr.max()), 2),
            }
        )
    pd.DataFrame(linhas_t).to_csv(os.path.join(args.out_dir, "tempos_solver_ampl.csv"), index=False)

    # Verificação opcional de determinismo exato (n_jobs=1)
    if args.check_determinism:
        print("Verificando determinismo bit a bit no cenário base (n_jobs=1)...")
        d_chk, p_chk, _, _, _ = rodar_cenario_completo(
            ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, top30,
            erros_oos=erros_oos_top30, proxy="P1", mult_falta=4.0, mult_excesso=0.5,
            fator_orc=1.3, S_cenarios=50, incluir_todos_baselines=True, incluir_insample=True,
            seed=args.seed,
        )
        diff_c = float((df_dec_base["custo_total"] - d_chk["custo_total"]).abs().max())
        diff_p = float((df_prev_base["y_prev"] - p_chk["y_prev"]).abs().max())
        print(f"Máxima diferença absoluta (n_jobs=1): custo={diff_c:.2e} | prev={diff_p:.2e}")
        assert diff_c == 0.0 and diff_p == 0.0, "Divergência detectada no teste de determinismo!"

    # 9. Geração das 11 figuras vetoriais (.pdf e .png)
    gerar_todas_as_11_figuras(args.out_dir, df_analitica=df_analitica)
    print(f"\nPipeline concluído! Todos os CSVs e as 11 figuras vetoriais foram salvos em '{args.out_dir}/'.")


if __name__ == "__main__":
    main()