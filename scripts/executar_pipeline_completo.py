#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline Reprodutível Ponta a Ponta — PFC2 (UFG / EMC)
Previsão de Demanda e Otimização Linear na Reserva de Capacidade Logística
com Dados da Olist (AMPL + HiGHS).

Fiel integralmente às formulações, tabelas (I–VIII) e 10 figuras vetoriais
do artigo e do notebook de referência, com determinismo exato (n_jobs=1).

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
from matplotlib.patches import FancyBboxPatch, Patch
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
ORIGENS_TESTE = pd.date_range("2018-04-02", "2018-08-13", freq="W-MON")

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
        freeze_txt = subprocess.check_output([sys.executable, "-m", "pip", "freeze"]).decode("utf-8")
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
    # Tabela I: tamanho das 6 tabelas brutas
    tab_bruta = pd.DataFrame(
        [
            {"tabela": k, "registros": len(v), "colunas": v.shape[1]}
            for k, v in dfs.items()
        ]
    )
    tab_bruta.to_csv(os.path.join(out_dir, "tab_olist_bruta.csv"), index=False)

    # Tabela II: resumo descritivo da base filtrada e da grade semanal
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
# 4. BACKTESTING SEMANAL (h = 1), BLOCK BOOTSTRAP E DiD
# ==============================================================================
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
    proxy: str = "P1",
    mult_falta: float = 4.0,
    mult_excesso: float = 0.5,
    fator_orc: float = 1.3,
    S_cenarios: int = 50,
    incluir_todos_baselines: bool = True,
    salvar_exemplo_corredor: Optional[str] = None,
    seed: int = 42,
    tempos_solve: Optional[dict] = None,
):
    params_xgb, params_rf = obter_params_congelados(seed)
    rng = np.random.default_rng(seed)
    corredores = sorted(corredores_alvo)
    tau_critico = (mult_falta - 1.0) / (mult_falta + mult_excesso)

    df_sub = df_analitica[df_analitica["corredor"].isin(corredores)].copy()
    itens_sub = df_itens_bruto[df_itens_bruto["corredor"].isin(corredores)].copy()

    reg_dec, reg_prev, reg_ex_resumo, reg_ex_cen = [], [], [], []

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

        c_vec = np.array([c_dict[l] for l in corredores])
        pm_vec = np.array([pm_dict[l] for l in corredores])
        pp_vec = np.array([pp_dict[l] for l in corredores])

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
            y_vec = np.array([y_sol[l] for l in corredores])

            custo = float(
                np.sum(
                    c_vec * y_vec
                    + pm_vec * np.maximum(0.0, d_real - y_vec)
                    + pp_vec * np.maximum(0.0, y_vec - d_real)
                )
            )
            ns = float(np.sum(np.minimum(y_vec, d_real)) / np.sum(d_real)) if np.sum(d_real) > 0 else 1.0
            reg_dec.append(
                {
                    "semana": t0,
                    "estrategia": est,
                    "custo_total": custo,
                    "nivel_servico": ns,
                    "orcamento_ativo": bool((B_t - np.sum(y_vec)) <= 1e-3),
                    "status_solver": status,
                }
            )

        # M3 Estocástico (S = 50 cenários via reamostragem de resíduos in-sample de M1)
        treino["residuo"] = treino["d"] - np.maximum(0.0, m1.predict(treino[FEATURES_COLS]))
        res_por_corr = {c: grp["residuo"].values for c, grp in treino.groupby("corredor")}
        mat_cen = np.zeros((len(corredores), S_cenarios))
        for i_c, corr in enumerate(corredores):
            amostra_erros = rng.choice(
                res_por_corr.get(corr, np.zeros(1)), size=S_cenarios, replace=True
            )
            mat_cen[i_c, :] = np.maximum(0.0, preds["M1_XGB_Pontual"][i_c] + amostra_erros)

        cols_s = [f"s{s + 1}" for s in range(S_cenarios)]
        d_cen_df = pd.DataFrame(mat_cen, index=corredores, columns=cols_s)
        y_sol_m3, status_m3 = resolver_com_ampl(
            ampl, corredores, c_dict, pm_dict, pp_dict, d_cen_df, U_dict, a_dict, B_t, tempos_solve
        )
        y_m3 = np.array([y_sol_m3[l] for l in corredores])

        custo_m3 = float(
            np.sum(
                c_vec * y_m3
                + pm_vec * np.maximum(0.0, d_real - y_m3)
                + pp_vec * np.maximum(0.0, y_m3 - d_real)
            )
        )
        ns_m3 = float(np.sum(np.minimum(y_m3, d_real)) / np.sum(d_real)) if np.sum(d_real) > 0 else 1.0
        reg_dec.append(
            {
                "semana": t0,
                "estrategia": "M3_Estocastico",
                "custo_total": custo_m3,
                "nivel_servico": ns_m3,
                "orcamento_ativo": bool((B_t - np.sum(y_m3)) <= 1e-3),
                "status_solver": status_m3,
            }
        )

        # Salva exemplo SP_SP para a Fig. 8 (Mecanismo do Jornaleiro)
        if salvar_exemplo_corredor is not None and salvar_exemplo_corredor in corredores:
            idx_ex = corredores.index(salvar_exemplo_corredor)
            cen_ex = mat_cen[idx_ex, :]
            reg_ex_resumo.append(
                {
                    "semana": t0,
                    "corredor": salvar_exemplo_corredor,
                    "d_real": d_real[idx_ex],
                    "prev_M1": preds["M1_XGB_Pontual"][idx_ex],
                    "prev_M2": preds["M2_XGB_Quantil"][idx_ex],
                    "dec_M3_AMPL": y_m3[idx_ex],
                    "quantil_emp_tau_cenarios": float(np.quantile(cen_ex, tau_critico)),
                    "tau_critico": tau_critico,
                    "orcamento_ativo_m3": bool((B_t - np.sum(y_m3)) <= 1e-3),
                }
            )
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
    df_dec["regret_pct"] = (df_dec["custo_total"] - df_dec["custo_oraculo"]) / df_dec["custo_oraculo"] * 100.0

    return df_dec, pd.DataFrame(reg_prev), pd.DataFrame(reg_ex_resumo), pd.DataFrame(reg_ex_cen)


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
    cob_m2_vol = float(np.average(df_m2["y_real"] <= df_m2["y_prev"], weights=df_m2["y_real"]) * 100.0)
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
# 6. GERAÇÃO DAS 10 FIGURAS VETORIAIS (EXATAMENTE COMO NO ARTIGO / COLAB)
# ==============================================================================
def gerar_todas_as_10_figuras(out_dir: str):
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
            "figure.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    COL1_W = 3.48  # ~8,8 cm (1 coluna IEEE)
    COL2_W = 7.12  # ~18,1 cm (2 colunas IEEE)

    MESES_PT = {
        1: "Jan", 2: "Fev", 3: "Mar", 4: "Abr", 5: "Mai", 6: "Jun",
        7: "Jul", 8: "Ago", 9: "Set", 10: "Out", 11: "Nov", 12: "Dez",
    }

    def fmt_mes_ano_pt(x, pos=None):
        dt = mdates.num2date(x)
        return f"{MESES_PT[dt.month]}/{dt.strftime('%y')}"

    eda_sem = pd.read_csv(os.path.join(out_dir, "eda_serie_semanal.csv"), parse_dates=["semana"])
    eda_corr = pd.read_csv(os.path.join(out_dir, "eda_corredores.csv"))
    dec_base = pd.read_csv(os.path.join(out_dir, "decisoes_base_semanal.csv"), parse_dates=["semana"])
    sens_res = pd.read_csv(os.path.join(out_dir, "sensibilidade_resumo.csv"))
    sens_ic = pd.read_csv(os.path.join(out_dir, "sensibilidade_inferencia_ic.csv"))
    cal_df = pd.read_csv(os.path.join(out_dir, "calibracao_quantis_treino_teste.csv"))
    h3_df = pd.read_csv(os.path.join(out_dir, "h3_estratos_completo.csv"))
    grade_df = pd.read_csv(os.path.join(out_dir, "grade_custo_penalidade.csv"))
    ex_sp_res = pd.read_csv(os.path.join(out_dir, "exemplo_sp_sp_resumo.csv"), parse_dates=["semana"])
    ex_sp_cen = pd.read_csv(os.path.join(out_dir, "exemplo_sp_sp_cenarios.csv"), parse_dates=["semana"])

    # --------------------------------------------------------------------------
    # FIG. 2 DO ARTIGO: fig1_matriz_od_esparsidade (8 principais UFs orig+dest)
    # --------------------------------------------------------------------------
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
            ax1.text(j, i, txt, ha="center", va="center", fontsize=6.5, color=cor,
                     fontweight="bold" if i == j else "normal")

    ax2.imshow(mat_zer.values, cmap="Greys", aspect="auto", vmin=0, vmax=100)
    ax2.set_xticks(range(len(top_ufs))); ax2.set_xticklabels(top_ufs)
    ax2.set_yticks(range(len(top_ufs))); ax2.set_yticklabels(top_ufs)
    ax2.set_xlabel("UF de Destino"); ax2.set_ylabel("UF de Origem")
    ax2.set_title("(b) Semanas com demanda zero (%, pré-teste)")
    for i in range(len(top_ufs)):
        for j in range(len(top_ufs)):
            z = mat_zer.values[i, j]
            cor = "white" if z > 58 else "black"
            ax2.text(j, i, f"{z:.0f}%", ha="center", va="center", fontsize=6.5, color=cor,
                     fontweight="bold" if i == j else "normal")

    fig.savefig(os.path.join(out_dir, "fig1_matriz_od_esparsidade.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig1_matriz_od_esparsidade.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # FIG. 4 DO ARTIGO: fig2_protocolo_origem_movel (Meses PT-BR)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(COL2_W, 2.85))
    d_sel = pd.to_datetime("2018-01-01")
    d_ini_teste = pd.to_datetime("2018-04-02")
    d_fim_teste = pd.to_datetime("2018-08-13")

    ax.axvspan(eda_sem["semana"].min(), d_sel, color="#efefef", alpha=0.9,
               label="Histórico p/ seleção Top-30 (< 01/01/2018)")
    ax.axvspan(d_sel, d_ini_teste, color="#dcdcdc", alpha=0.85,
               label="Expansão de treino (Jan–Mar/2018)")
    ax.axvspan(d_ini_teste, d_fim_teste + pd.Timedelta(days=6), facecolor="#c8c8c8",
               edgecolor="#555555", hatch="///", alpha=0.45,
               label="20 origens h=1 (Abr–Ago/2018; rodadas exploratórias + teste)")

    ax.plot(eda_sem["semana"], eda_sem["demanda_total"], color="black", linewidth=1.35,
            label="Demanda semanal agregada (416 corredores)")
    ax.axvline(d_sel, color="#444444", linestyle="--", linewidth=0.9)
    ax.axvline(d_ini_teste, color="black", linestyle="-", linewidth=1.1)

    bf_row = eda_sem.loc[eda_sem["demanda_total"].idxmax()]
    ax.annotate(
        "Pico Black Friday\n(Nov/2017)",
        xy=(bf_row["semana"], bf_row["demanda_total"]),
        xytext=(bf_row["semana"] + pd.Timedelta(weeks=6), bf_row["demanda_total"] * 0.88),
        arrowprops=dict(arrowstyle="->", color="black", lw=0.85),
        fontsize=7.2,
    )

    ax.set_ylabel("Itens pedidos / semana")
    ax.set_xlabel("Semana ISO (segunda-feira)")
    ax.set_ylim(0, eda_sem["demanda_total"].max() * 1.52)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_mes_ano_pt))
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=6.9)
    fig.savefig(os.path.join(out_dir, "fig2_protocolo_origem_movel.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig2_protocolo_origem_movel.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # FIG. 8 DO ARTIGO: fig3_mecanismo_jornaleiro_spsp
    # --------------------------------------------------------------------------
    cand = ex_sp_res[
        (~ex_sp_res["orcamento_ativo_m3"])
        & (ex_sp_res["prev_M2"] < ex_sp_res["prev_M1"])
        & (ex_sp_res["prev_M1"] < ex_sp_res["dec_M3_AMPL"])
    ]
    row_ex = cand.iloc[len(cand) // 2] if len(cand) > 0 else ex_sp_res.iloc[len(ex_sp_res) // 2]
    sem_ex = row_ex["semana"]
    cen_vals = ex_sp_cen[ex_sp_cen["semana"] == sem_ex]["demanda_cenario"].values

    fig, ax = plt.subplots(figsize=(COL1_W, 2.75))
    counts, _, _ = ax.hist(
        cen_vals, bins=12, color="#d0d0d0", edgecolor="black",
        linewidth=0.7, alpha=0.9, label="50 cenários M3 (M1 + resíduos)",
    )
    ax.axvline(row_ex["prev_M2"], color="#666666", linestyle=":", linewidth=1.6,
               label=f"M2 quantílico ({row_ex['prev_M2']:.0f})")
    ax.axvline(row_ex["prev_M1"], color="#333333", linestyle="--", linewidth=1.4,
               label=f"M1 pontual ({row_ex['prev_M1']:.0f})")
    ax.axvline(row_ex["dec_M3_AMPL"], color="black", linestyle="-", linewidth=1.8,
               label=f"M3 AMPL / $q_{{\\tau^*}}$ ({row_ex['dec_M3_AMPL']:.0f})")
    ax.axvline(row_ex["d_real"], color="black", linestyle="-.", linewidth=1.4,
               label=f"Demanda real ({row_ex['d_real']:.0f})")

    ax.set_ylim(0, max(counts) * 1.68)
    ax.set_xlabel("Demanda / capacidade reservada (itens)")
    ax.set_ylabel("Frequência de cenários")
    ax.set_title(f"Corredor SP_SP — semana {sem_ex.strftime('%d/%m/%Y')}")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=6.2)
    fig.savefig(os.path.join(out_dir, "fig3_mecanismo_jornaleiro_spsp.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig3_mecanismo_jornaleiro_spsp.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # FIG. 9 DO ARTIGO: fig4_calibracao_quantis
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(COL1_W, 2.75))
    taus_pct = cal_df["tau"].values * 100.0

    ax.plot([0, 100], [0, 100], color="#888888", linestyle=":", linewidth=1.0,
            label="Calibração ideal ($y=x$)")
    ax.plot(taus_pct, cal_df["cob_M2_treino"], color="#666666", linestyle="--", marker="s",
            markersize=4.5, markerfacecolor="white", linewidth=1.1, label="M2 direto (treino)")
    ax.plot(taus_pct, cal_df["cob_M2_teste"], color="black", linestyle="-", marker="s",
            markersize=4.8, markerfacecolor="black", linewidth=1.5, label="M2 direto (teste)")
    ax.plot(taus_pct, cal_df["cob_M1res_treino"], color="#666666", linestyle="-.", marker="o",
            markersize=4.5, markerfacecolor="white", linewidth=1.1, label="M1 + resíduos (treino)")
    ax.plot(taus_pct, cal_df["cob_M1res_teste"], color="black", linestyle="--", marker="o",
            markersize=4.8, markerfacecolor="white", linewidth=1.5, label="M1 + resíduos (teste)")

    ax.set_xlabel("Quantil nominal $\\tau$ (%)")
    ax.set_ylabel("Cobertura empírica (%)")
    ax.set_xlim(5, 95); ax.set_ylim(0, 102)
    ax.set_xticks([10, 50, 66.7, 90]); ax.set_xticklabels(["10", "50", "66,7", "90"])
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=6.6)
    fig.savefig(os.path.join(out_dir, "fig4_calibracao_quantis.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig4_calibracao_quantis.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # FIG. 5 DO ARTIGO: fig5_forest_plot_pareado (16 comparações: Base+Sens+H3)
    # --------------------------------------------------------------------------
    rows_fp = []

    def add_from_sens(cenario_match, comp_match, rotulo, grupo):
        r = sens_ic[(sens_ic["Cenario"] == cenario_match) & (sens_ic["comparacao"] == comp_match)].iloc[0]
        rows_fp.append(
            {
                "grupo": grupo,
                "rotulo": rotulo,
                "c_est": r["diff_pct_media"], "c_lo": r["ic95_pct_low"], "c_hi": r["ic95_pct_high"], "c_sig": r["sig_pct"],
                "s_est": r["diff_ns_pp"], "s_lo": r["ic95_ns_low"], "s_hi": r["ic95_ns_high"], "s_sig": r["sig_ns"],
            }
        )

    base_nm = "Base (P1 | 4c/0,5c | 1,3B)"
    add_from_sens(base_nm, "B1_Naive vs B0_Media", "Base: B1 vs. B0", "Base")
    add_from_sens(base_nm, "M0_RandomForest vs B0_Media", "Base: M0 (RF) vs. B0", "Base")
    add_from_sens(base_nm, "M1_XGB_Pontual vs B0_Media", "Base: M1 vs. B0", "Base")
    add_from_sens(base_nm, "M1_XGB_Pontual vs B1_Naive", "Base: M1 vs. B1", "Base")
    add_from_sens(base_nm, "B2_Croston_SBA vs M1_XGB_Pontual", "Base: B2 vs. M1", "Base")
    add_from_sens(base_nm, "M2_XGB_Quantil vs M1_XGB_Pontual", "Base: M2 vs. M1", "Base")
    add_from_sens(base_nm, "M3_Estocastico vs M1_XGB_Pontual", "Base: M3 vs. M1", "Base")
    add_from_sens(base_nm, "M3_Estocastico vs B1_Naive", "Base: M3 vs. B1", "Base")

    add_from_sens("Alta Penalidade (8c/0,5c)", "M2_XGB_Quantil vs M1_XGB_Pontual", "8c/0,5c: M2 vs. M1", "Sens")
    add_from_sens("Alta Penalidade (8c/0,5c)", "M3_Estocastico vs M1_XGB_Pontual", "8c/0,5c: M3 vs. M1", "Sens")
    add_from_sens("Alta Penalidade (8c/0,5c)", "M3_Estocastico vs B1_Naive", "8c/0,5c: M3 vs. B1", "Sens")
    add_from_sens("Cap. Restrita (1,0B)", "M3_Estocastico vs M1_XGB_Pontual", "1,0xB: M3 vs. M1", "Sens")
    add_from_sens("Cap. Restrita (1,0B)", "M3_Estocastico vs B1_Naive", "1,0xB: M3 vs. B1", "Sens")

    for est_nm, rot_h3 in [
        ("Denso", "H3 Denso: M2 vs. M1"),
        ("Esparso", "H3 Esparso: M2 vs. M1"),
        ("DiD (Esparso - Denso)", "H3 DiD (Esp. - Den.): M2 vs. M1"),
    ]:
        r = h3_df[
            (h3_df["estrato"] == est_nm)
            & (h3_df["comparacao"] == "M2_XGB_Quantil vs M1_XGB_Pontual")
        ].iloc[0]
        rows_fp.append(
            {
                "grupo": "H3",
                "rotulo": rot_h3,
                "c_est": r["diff_pct_media"], "c_lo": r["ic95_pct_low"], "c_hi": r["ic95_pct_high"], "c_sig": r["sig_pct"],
                "s_est": r["diff_ns_pp"], "s_lo": r["ic95_ns_low"], "s_hi": r["ic95_ns_high"], "s_sig": r["sig_ns"],
            }
        )

    fp_df = pd.DataFrame(rows_fp)
    y_pos = np.arange(len(fp_df))[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL2_W, 5.2), sharey=True)
    plt.subplots_adjust(wspace=0.08)

    for ax, est_col, lo_col, hi_col, sig_col, xlabel, title in [
        (ax1, "c_est", "c_lo", "c_hi", "c_sig", "$\\Delta$ Custo proxy (%, ou p.p. no DiD) [IC 95%]", "(a) Diferença relativa de custo proxy"),
        (ax2, "s_est", "s_lo", "s_hi", "s_sig", "$\\Delta$ Nível de serviço (p.p.) [IC 95%]", "(b) Diferença de nível de serviço"),
    ]:
        ax.axvline(0, color="#666666", linestyle="--", linewidth=0.9, zorder=1)
        for idx, row in fp_df.iterrows():
            y = y_pos[idx]
            sig = bool(row[sig_col])
            xerr = [[row[est_col] - row[lo_col]], [row[hi_col] - row[est_col]]]
            ax.errorbar(
                row[est_col], y, xerr=xerr, fmt="o",
                color="black" if sig else "#666666",
                markerfacecolor="black" if sig else "white",
                markeredgecolor="black" if sig else "#555555",
                markersize=4.5, elinewidth=1.25 if sig else 0.9, capsize=2.3, zorder=3,
            )
        ax.axhline(y_pos[7] - 0.5, color="#bbbbbb", linestyle="-", linewidth=0.7)
        ax.axhline(y_pos[12] - 0.5, color="#bbbbbb", linestyle="-", linewidth=0.7)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="x", linestyle=":", alpha=0.55)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(fp_df["rotulo"], fontsize=7.5)
    leg_fp = [
        Line2D([0], [0], color="black", marker="o", markerfacecolor="black", markersize=4.5, lw=1.2, label="IC 95% exclui zero"),
        Line2D([0], [0], color="#666666", marker="o", markerfacecolor="white", markeredgecolor="#555555", markersize=4.5, lw=0.9, label="IC 95% inclui zero"),
    ]
    ax2.legend(handles=leg_fp, loc="lower right", frameon=True, facecolor="white", edgecolor="black", fontsize=7.2)

    fig.savefig(os.path.join(out_dir, "fig5_forest_plot_pareado.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig5_forest_plot_pareado.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # FIG. 7 DO ARTIGO: fig6_custo_razao_penalidade
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(COL1_W, 2.75))
    estilos_g = {
        "B1_Naive": ("#777777", ":", "^", "white", "B1 Naive (reta)"),
        "M1_XGB_Pontual": ("#444444", "--", "o", "white", "M1 XGB Pontual (reta)"),
        "M2_XGB_Quantil": ("#333333", "-.", "s", "white", "M2 XGB Quantílico"),
        "M3_Estocastico": ("black", "-", "D", "black", "M3 Estocástico (S=50)"),
    }
    for est, (cor, ls, mk, mfc, lab) in estilos_g.items():
        sub = grade_df[grade_df["estrategia"] == est].sort_values("razao_pm_pp")
        ax.plot(
            sub["razao_pm_pp"], sub["custo_proxy_medio"] / 1000.0,
            color=cor, linestyle=ls, marker=mk, markerfacecolor=mfc, markeredgecolor=cor,
            markersize=4.2, linewidth=1.35 if est == "M3_Estocastico" else 1.15, label=lab,
        )

    ax.axvline(8.0, color="#999999", linestyle=":", linewidth=0.9)
    ax.text(8.2, 26.8, "Base\n(8:1)", fontsize=7.0, color="#444444")
    ax.set_xlabel("Razão de penalidade $p^- / p^+$ ($p^+ = 0{,}5c$)")
    ax.set_ylabel("Custo proxy médio semanal (mil)")
    ax.set_xticks([2.5, 4, 6, 8, 10, 12, 14, 16])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ",")))
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=6.7)
    fig.savefig(os.path.join(out_dir, "fig6_custo_razao_penalidade.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig6_custo_razao_penalidade.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # FIG. 6 DO ARTIGO: fig7_fronteira_custo_servico (Vírgula decimal PT-BR)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL2_W, 3.05))
    plt.subplots_adjust(wspace=0.46)

    ordem_b = [
        "B0_Media", "B1_Naive", "B2_Croston_SBA", "M0_RandomForest",
        "M1_XGB_Pontual", "M2_XGB_Quantil", "M3_Estocastico",
    ]
    rot_b = ["B0", "B1", "B2", "M0", "M1", "M2", "M3"]
    sub_b = sens_res[sens_res["Cenario"] == base_nm].set_index("Estrategia").reindex(ordem_b)

    xb = np.arange(len(ordem_b))
    bars = ax1.bar(
        xb, sub_b["Custo_Proxy_Medio"] / 1000.0, width=0.56,
        color=["#d0d0d0"] * 6 + ["#555555"], edgecolor="black", linewidth=0.8,
    )
    ax1.set_xticks(xb); ax1.set_xticklabels(rot_b)
    ax1.set_ylabel("Custo proxy médio (mil)")
    ax1.set_ylim(0, 64)
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.set_title("(a) Cenário base (com M3 incluído)")
    for b_i in bars:
        h = b_i.get_height()
        ax1.annotate(
            f"{h:.1f}".replace(".", ","),
            xy=(b_i.get_x() + b_i.get_width() / 2.0, h),
            xytext=(0, 2.5), textcoords="offset points", ha="center", fontsize=6.8,
        )

    ax1_r = ax1.twinx()
    ax1_r.plot(
        xb, sub_b["Servico_pct"], color="black", linestyle="--", marker="o",
        markerfacecolor="white", markersize=4.5, linewidth=1.2, label="Serviço (%)",
    )
    ax1_r.set_ylabel("Nível de serviço (%)")
    ax1_r.set_ylim(45, 105)
    ax1_r.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="black", fontsize=7.0)

    cenos_front = [
        (base_nm, "o"),
        ("Alta Penalidade (8c/0,5c)", "^"),
        ("Cap. Restrita (1,0B)", "s"),
    ]
    est_front = [
        ("B1_Naive", "white", "black"),
        ("M1_XGB_Pontual", "#cccccc", "black"),
        ("M2_XGB_Quantil", "#888888", "black"),
        ("M3_Estocastico", "black", "black"),
    ]
    for cen_nm, mk in cenos_front:
        sub_c = sens_res[sens_res["Cenario"] == cen_nm].set_index("Estrategia")
        for est_nm, mfc, mec in est_front:
            x_val = sub_c.loc[est_nm, "Servico_pct"]
            y_val = sub_c.loc[est_nm, "Custo_Proxy_Medio"] / 1000.0
            ax2.scatter(x_val, y_val, s=48, marker=mk, facecolor=mfc, edgecolor=mec, linewidth=1.0, zorder=4)
            if est_nm == "M3_Estocastico":
                dx, dy = (4, -8) if "Base" in cen_nm else (4, -4)
                ax2.annotate("M3", xy=(x_val, y_val), xytext=(dx, dy),
                             textcoords="offset points", fontsize=6.8, fontweight="bold")

    ax2.set_xlabel("Nível de serviço (%)")
    ax2.set_ylabel("Custo proxy médio (mil)")
    ax2.set_xlim(82.0, 93.2); ax2.set_ylim(34.0, 55.5)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.set_title("(b) Fronteira custo proxy $\\times$ serviço (3 regimes)")

    leg_f2 = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="black", markersize=5.5, label="Base (4c/1,3B)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="white", markeredgecolor="black", markersize=5.5, label="Alta pen. (8c)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="white", markeredgecolor="black", markersize=5.5, label="Cap. restrita (1,0B)"),
        Patch(facecolor="white", edgecolor="black", label="B1 Naive"),
        Patch(facecolor="#cccccc", edgecolor="black", label="M1 Pontual"),
        Patch(facecolor="#888888", edgecolor="black", label="M2 Quantil"),
        Patch(facecolor="black", edgecolor="black", label="M3 Estocástico"),
    ]
    ax2.legend(
        handles=leg_f2, loc="upper left", ncol=2, frameon=True,
        facecolor="white", edgecolor="black", fontsize=6.0,
        columnspacing=0.8, labelspacing=0.25, borderpad=0.35,
    )
    fig.savefig(os.path.join(out_dir, "fig7_fronteira_custo_servico.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig7_fronteira_custo_servico.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # FIG. 10 DO ARTIGO (APÊNDICE A): figA1_custo_semanal_apendice
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(COL2_W, 2.7))
    estilos_ap = [
        ("Oraculo", "#888888", ":", None, 1.1, "Oráculo ex post"),
        ("B1_Naive", "#666666", "--", "^", 1.1, "B1 Naive"),
        ("M1_XGB_Pontual", "#444444", "-.", "o", 1.1, "M1 XGB Pontual"),
        ("M3_Estocastico", "black", "-", "D", 1.4, "M3 Estocástico (S=50)"),
    ]
    for est, cor, ls, mk, lw, lab in estilos_ap:
        sub = dec_base[dec_base["estrategia"] == est].sort_values("semana")
        ax.plot(
            sub["semana"], sub["custo_total"] / 1000.0,
            color=cor, linestyle=ls, marker=mk, markersize=3.8,
            markerfacecolor="black" if est == "M3_Estocastico" else "white",
            linewidth=lw, label=lab,
        )

    ax.set_xlabel("Origem semanal $t_0$ (Abr–Ago/2018)")
    ax.set_ylabel("Custo proxy semanal (mil)")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.set_ylim(11, 63.5)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="black", fontsize=7.5)
    fig.savefig(os.path.join(out_dir, "figA1_custo_semanal_apendice.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "figA1_custo_semanal_apendice.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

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
    fig.savefig(os.path.join(out_dir, "fig_linha_tempo_decisao.pdf"), format="pdf", bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig_linha_tempo_decisao.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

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
    fig.savefig(os.path.join(out_dir, "fig_pipeline_completo.pdf"), format="pdf", bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig_pipeline_completo.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 7. ORQUESTRAÇÃO PRINCIPAL (CLI)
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

    ampl = AMPL()
    env_info = registrar_ambiente(ampl, args.out_dir)
    print("=== AMBIENTE AUDITADO ===")
    for k, v in env_info.items():
        print(f"  {k}: {v}")

    # 1. ETL, Features causais e Canary Test
    dfs = carregar_dados_olist(args.data_dir)
    df_grade, df_itens_bruto, orders_valid = executar_etl_blindado(dfs)
    df_analitica = criar_features_sem_vazamento(df_grade, df_itens_bruto)
    executar_canary_test(df_grade, df_itens_bruto)
    print("PASSOU NO TESTE CAUSAL (CANARY TEST): 0 vazamento de t >= t0 nas 12 features!")

    # Seleção Top-30 estritamente < 2018-01-01
    hist_pre = df_analitica[df_analitica["semana"] < pd.to_datetime(DATA_CORTE_PRE_TESTE)]
    top30 = sorted(hist_pre.groupby("corredor")["d"].sum().nlargest(30).index.tolist())

    # Estatísticas descritivas (Tabelas I e II)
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

    # 2. Cenário Base + Sensibilidades (Tabelas V e VI)
    print("1/5 Rodando cenário Base e Sensibilidades com inferência pareada (IC 95%)...")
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
        df_d, df_p, df_ex_r, df_ex_c = rodar_cenario_completo(
            ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, top30,
            proxy=prx, mult_falta=mf, mult_excesso=me, fator_orc=fo, S_cenarios=50,
            incluir_todos_baselines=inc_all,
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
                ("M2_XGB_Quantil", "M1_XGB_Pontual"),
                ("M3_Estocastico", "M1_XGB_Pontual"),
                ("M3_Estocastico", "B1_Naive"),
                ("B2_Croston_SBA", "M1_XGB_Pontual"),
            ]
        else:
            pares_cen = [
                ("M3_Estocastico", "B1_Naive"),
                ("M3_Estocastico", "M1_XGB_Pontual"),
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

    # 3. Tabela IV (preditiva) + Pinball/cobertura + Diagnóstico de convergência de M2
    print("2/5 Calculando Tabela IV (preditiva) e diagnóstico de convergência de M2...")
    calcular_preditiva_e_convergencia_m2(df_analitica, df_prev_base, top30, args.seed, args.out_dir)

    # 4. Calibração quantílica treino vs. teste (Fig. 9)
    print("3/5 Rodando diagnóstico de calibração quantílica no TREINO e no TESTE...")
    params_xgb, _ = obter_params_congelados(args.seed)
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

        for tau in taus_diag:
            m2 = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=tau, **params_xgb)
            m2.fit(treino[FEATURES_COLS], treino["d"])
            tr_pred_m2 = np.maximum(0.0, m2.predict(treino[FEATURES_COLS]))
            te_pred_m2 = np.maximum(0.0, m2.predict(teste[FEATURES_COLS]))

            q_res_map = treino.groupby("corredor")["res_m1"].quantile(tau)
            tr_pred_m1res = np.maximum(0.0, tr_pred_m1 + treino["corredor"].map(q_res_map).values)
            te_pred_m1res = np.maximum(0.0, te_pred_m1 + teste["corredor"].map(q_res_map).values)

            reg_cal.append(
                {
                    "semana": t0,
                    "tau": round(tau, 4),
                    "cob_M2_treino": float(np.mean(treino["d"].values <= tr_pred_m2) * 100.0),
                    "cob_M2_teste": float(np.mean(teste["d"].values <= te_pred_m2) * 100.0),
                    "cob_M1res_treino": float(np.mean(treino["d"].values <= tr_pred_m1res) * 100.0),
                    "cob_M1res_teste": float(np.mean(teste["d"].values <= te_pred_m1res) * 100.0),
                }
            )

    pd.DataFrame(reg_cal).groupby("tau").mean(numeric_only=True).reset_index().to_csv(
        os.path.join(args.out_dir, "calibracao_quantis_treino_teste.csv"), index=False
    )

    # 5. Estratificação H3 completa com DiD (Tabela VII)
    print("4/5 Rodando estratificação H3 completa (Denso, Esparso e DiD)...")
    t_corte_h3 = ORIGENS_TESTE.min()
    hist_ativo = df_analitica[
        (df_analitica["semana"] >= (t_corte_h3 - pd.Timedelta(weeks=26)))
        & (df_analitica["semana"] < t_corte_h3)
    ]
    stats_h3 = hist_ativo.groupby("corredor").agg(prop_zeros=("d", lambda s: (s == 0).mean())).reset_index()
    ativos_h3 = stats_h3[stats_h3["prop_zeros"] <= 0.70].copy()
    limiar_h3 = ativos_h3["prop_zeros"].median()

    corr_densos = ativos_h3[ativos_h3["prop_zeros"] <= limiar_h3]["corredor"].tolist()
    corr_esparsos = ativos_h3[ativos_h3["prop_zeros"] > limiar_h3]["corredor"].tolist()

    df_denso, _, _, _ = rodar_cenario_completo(
        ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, corr_densos,
        incluir_todos_baselines=False, seed=args.seed,
    )
    df_esparso, _, _, _ = rodar_cenario_completo(
        ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, corr_esparsos,
        incluir_todos_baselines=False, seed=args.seed,
    )

    linhas_h3 = []
    for est_n in ["M2_XGB_Quantil", "M3_Estocastico"]:
        r_d = bootstrap_blocos_rigoroso(df_denso, est_n, "M1_XGB_Pontual", b=2, n_boot=2000, seed=args.seed)
        r_d["estrato"], r_d["n_corredores"] = "Denso", len(corr_densos)
        r_e = bootstrap_blocos_rigoroso(df_esparso, est_n, "M1_XGB_Pontual", b=2, n_boot=2000, seed=args.seed)
        r_e["estrato"], r_e["n_corredores"] = "Esparso", len(corr_esparsos)
        r_did = did_estratos(
            df_denso, df_esparso, est_n, "M1_XGB_Pontual",
            n_total_corredores=len(corr_densos) + len(corr_esparsos),
            b=2, n_boot=2000, seed=args.seed,
        )
        linhas_h3.extend([r_d, r_e, r_did])

    pd.DataFrame(linhas_h3).to_csv(os.path.join(args.out_dir, "h3_estratos_completo.csv"), index=False)

    # 6. Grade Custo Proxy x Razão de Penalidade p-/p+ (Fig. 7)
    print("5/5 Rodando grade Custo Proxy x Razão de Penalidade p-/p+ (2,5 a 16)...")
    razoes_pen = [2.5, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
    linhas_grade = []
    for r_pen in razoes_pen:
        mf = r_pen * 0.5
        tau_r = (mf - 1.0) / (mf + 0.5)
        df_g, _, _, _ = rodar_cenario_completo(
            ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, top30,
            proxy="P1", mult_falta=mf, mult_excesso=0.5, fator_orc=1.3,
            S_cenarios=50, incluir_todos_baselines=False, seed=args.seed,
        )
        for est in ["B1_Naive", "M1_XGB_Pontual", "M2_XGB_Quantil", "M3_Estocastico"]:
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
        d_chk, p_chk, _, _ = rodar_cenario_completo(
            ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, top30,
            proxy="P1", mult_falta=4.0, mult_excesso=0.5, fator_orc=1.3,
            S_cenarios=50, incluir_todos_baselines=True, seed=args.seed,
        )
        diff_c = float((df_dec_base["custo_total"] - d_chk["custo_total"]).abs().max())
        diff_p = float((df_prev_base["y_prev"] - p_chk["y_prev"]).abs().max())
        print(f"Máxima diferença absoluta (n_jobs=1): custo={diff_c:.2e} | prev={diff_p:.2e}")
        assert diff_c == 0.0 and diff_p == 0.0, "Divergência detectada no teste de determinismo!"

    # 7. Geração das 10 figuras vetoriais (.pdf e .png)
    gerar_todas_as_10_figuras(args.out_dir)
    print(f"\nPipeline concluído! Todos os CSVs e as 10 figuras vetoriais foram salvos em '{args.out_dir}/'.")


if __name__ == "__main__":
    main()