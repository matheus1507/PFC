#### 3. `scripts/executar_pipeline_completo.py`

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline Reprodutível Ponta a Ponta — PFC2 (UFG / EMC)
Previsão de Demanda e Alocação Logística sob Incerteza (AMPL + HiGHS).
Execução fora do Colab:
    python scripts/executar_pipeline_completo.py --seed 42
"""

import argparse
import os
import platform
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")  # Compatível com ambientes headless / servidor sem display
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import amplpy
from amplpy import AMPL

warnings.filterwarnings("ignore", category=FutureWarning)

# ==============================================================================
# CONFIGURAÇÃO GLOBAL E HIPERPARÂMETROS CONGELADOS (n_jobs=1 -> determinismo exato)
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

param c  {CORREDORES} >= 0;
param pm {CORREDORES} >= 0;
param pp {CORREDORES} >= 0;
param U  {CORREDORES} >= 0;
param a  {CORREDORES} >= 0;
param B  >= 0;
param d  {CORREDORES, CENARIOS} >= 0;

var y {l in CORREDORES} >= 0, <= U[l];
var u {l in CORREDORES, s in CENARIOS} >= 0;
var v {l in CORREDORES, s in CENARIOS} >= 0;

minimize Custo_Total:
    sum {l in CORREDORES} c[l] * y[l]
  + (1.0 / card(CENARIOS)) * sum {l in CORREDORES, s in CENARIOS} (pm[l] * u[l,s] + pp[l] * v[l,s]);

subject to Capacidade_Agregada:
    sum {l in CORREDORES} a[l] * y[l] <= B;

subject to Balanco_Falta {l in CORREDORES, s in CENARIOS}:
    u[l,s] >= d[l,s] - y[l];

subject to Balanco_Excesso {l in CORREDORES, s in CENARIOS}:
    v[l,s] >= y[l] - d[l,s];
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
        "min_samples_leaf": 5,
        "random_state": seed,
        "n_jobs": 1,
    }
    return params_xgb, params_rf


# ==============================================================================
# 1. CARREGAMENTO DE DADOS E AMBIENTE
# ==============================================================================
def carregar_dados_olist(data_dir: str | None = None) -> dict:
    if data_dir is None:
        import kagglehub
        data_dir = kagglehub.dataset_download("olistbr/brazilian-ecommerce")

    arquivos = {
        "orders": "olist_orders_dataset.csv",
        "items": "olist_order_items_dataset.csv",
        "sellers": "olist_sellers_dataset.csv",
        "customers": "olist_customers_dataset.csv",
        "products": "olist_products_dataset.csv",
        "geolocation": "olist_geolocation_dataset.csv",
    }
    return {k: pd.read_csv(os.path.join(data_dir, v)) for k, v in arquivos.items()}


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
    return env_info


# ==============================================================================
# 2. ETL BLINDADO, ENGENHARIA DE ATRIBUTOS E CANARY TEST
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

    mask_hist = df_itens["semana"] < pd.to_datetime(data_corte)
    vol_raw = (
        df_itens["product_length_cm"]
        * df_itens["product_height_cm"]
        * df_itens["product_width_cm"]
    )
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
    df_grade["d"] = df_grade["d"].fillna(0.0)
    assert df_grade["d"].sum() == obs["d"].sum(), "Erro na conservação de itens!"
    return df_grade, df_itens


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

    primeiras = df.groupby("corredor").head(1)
    assert primeiras["lag1"].isna().all(), "Erro: lag1 vazou entre corredores!"
    assert primeiras["mm4"].isna().all(), "Erro: mm4 vazou entre corredores!"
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


# ==============================================================================
# 3. BASELINES, OTIMIZAÇÃO AMPL/HiGHS E BACKTESTING SEMANAL (h = 1)
# ==============================================================================
def prever_croston_sba(serie: np.ndarray, alpha: float = 0.15) -> float:
    pos_idx = np.where(serie > 0)[0]
    if len(pos_idx) == 0:
        return 0.0
    z = float(serie[pos_idx[0]])
    p = float(pos_idx[0] + 1)
    ultimo_pos = pos_idx[0]
    for idx in pos_idx[1:]:
        intervalo = float(idx - ultimo_pos)
        z = alpha * float(serie[idx]) + (1.0 - alpha) * z
        p = alpha * intervalo + (1.0 - alpha) * p
        ultimo_pos = idx
    return max(0.0, (1.0 - alpha / 2.0) * (z / max(p, 1e-6)))


def construir_parametros_custo(
    df_analitica: pd.DataFrame,
    df_itens_bruto: pd.DataFrame,
    corredores: list[str],
    proxy: str = "P1",
    mult_falta: float = 4.0,
    mult_excesso: float = 0.5,
):
    itens_hist = df_itens_bruto[
        df_itens_bruto["semana"] < pd.to_datetime(DATA_CORTE_PRE_TESTE)
    ].copy()
    frete_med_global = itens_hist["freight_value"].median()
    frete_corr = itens_hist.groupby("corredor")["freight_value"].median()

    if proxy == "P1":
        c_series = pd.Series(corredores, index=corredores).map(frete_corr).fillna(frete_med_global)
    elif proxy == "P2":
        itens_hist["peso_cub"] = np.maximum(
            itens_hist["peso_kg"], itens_hist["volume_cm3"] / 6000.0
        )
        p2_raw = itens_hist.groupby("corredor")["peso_cub"].median()
        c_p1 = pd.Series(corredores, index=corredores).map(frete_corr).fillna(frete_med_global)
        c_p2 = pd.Series(corredores, index=corredores).map(p2_raw).fillna(itens_hist["peso_cub"].median())
        c_series = c_p2 * (c_p1.mean() / c_p2.mean())
    elif proxy == "P3":
        itens_hist["kg_km"] = itens_hist["peso_kg"] * itens_hist["dist_km"]
        p3_raw = itens_hist.groupby("corredor")["kg_km"].median()
        c_p1 = pd.Series(corredores, index=corredores).map(frete_corr).fillna(frete_med_global)
        c_p3 = pd.Series(corredores, index=corredores).map(p3_raw).fillna(itens_hist["kg_km"].median())
        c_series = c_p3 * (c_p1.mean() / c_p3.mean())
    else:
        raise ValueError(f"Proxy desconhecida: {proxy}")

    hist_dem = df_analitica[df_analitica["semana"] < pd.to_datetime(DATA_CORTE_PRE_TESTE)]
    max_hist = hist_dem.groupby("corredor")["d"].max()

    c_dict = {l: float(c_series.loc[l]) for l in corredores}
    pm_dict = {l: float(mult_falta * c_series.loc[l]) for l in corredores}
    pp_dict = {l: float(mult_excesso * c_series.loc[l]) for l in corredores}
    U_dict = {l: float(max(1.0, 2.5 * max_hist.get(l, 1.0))) for l in corredores}
    a_dict = {l: 1.0 for l in corredores}
    return c_dict, pm_dict, pp_dict, U_dict, a_dict


def resolver_com_ampl(
    ampl: AMPL,
    corredores: list[str],
    c_dict: dict,
    pm_dict: dict,
    pp_dict: dict,
    d_df: pd.DataFrame,
    U_dict: dict,
    a_dict: dict,
    B_val: float,
    tempos_solve: dict | None = None,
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

    t0 = time.perf_counter()
    ampl.solve()
    dt = time.perf_counter() - t0

    if tempos_solve is not None:
        chave = "S1_det" if len(d_df.columns) == 1 else "S50_est"
        tempos_solve[chave].append(dt)

    return ampl.var["y"].to_dict()


def rodar_cenario_completo(
    ampl: AMPL,
    df_analitica: pd.DataFrame,
    df_itens_bruto: pd.DataFrame,
    origens: pd.DatetimeIndex,
    corredores: list[str],
    proxy: str = "P1",
    mult_falta: float = 4.0,
    mult_excesso: float = 0.5,
    fator_orc: float = 1.3,
    S_cenarios: int = 50,
    incluir_todos_baselines: bool = True,
    seed: int = 42,
    tempos_solve: dict | None = None,
    capturar_sp_sp: bool = False,
):
    params_xgb, params_rf = obter_params_congelados(seed)
    c_dict, pm_dict, pp_dict, U_dict, a_dict = construir_parametros_custo(
        df_analitica, df_itens_bruto, corredores, proxy, mult_falta, mult_excesso
    )
    tau_star = mult_falta / (mult_falta + mult_excesso)

    sub_analitica = df_analitica[df_analitica["corredor"].isin(corredores)].copy()
    registros_dec = []
    registros_prev = []
    sp_resumo = []
    sp_cenarios = []

    for idx_sem, t0 in enumerate(origens):
        df_tr = sub_analitica[sub_analitica["semana"] < t0].sort_values(["corredor", "semana"])
        df_te = sub_analitica[sub_analitica["semana"] == t0].sort_values("corredor").reset_index(drop=True)

        d_real = dict(zip(df_te["corredor"], df_te["d"]))
        prev_b1 = dict(zip(df_te["corredor"], df_te["lag1"]))
        B_val = float(fator_orc * sum(a_dict[l] * prev_b1[l] for l in corredores))

        # Modelos preditivos
        X_tr, y_tr = df_tr[FEATURES_COLS], df_tr["d"].values
        X_te = df_te[FEATURES_COLS]

        m1 = xgb.XGBRegressor(objective="reg:squarederror", **params_xgb)
        m1.fit(X_tr, y_tr)
        pred_m1_vec = np.maximum(0.0, m1.predict(X_te))
        prev_m1 = dict(zip(corredores, pred_m1_vec))

        m2 = xgb.XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=tau_star, **params_xgb
        )
        m2.fit(X_tr, y_tr)
        pred_m2_vec = np.maximum(0.0, m2.predict(X_te))
        prev_m2 = dict(zip(corredores, pred_m2_vec))

        estrategias_det = {
            "B1_Naive": prev_b1,
            "M1_XGB_Pontual": prev_m1,
            "M2_XGB_Quantil": prev_m2,
            "Oraculo": d_real,
        }

        if incluir_todos_baselines:
            prev_b0 = df_tr.groupby("corredor")["d"].mean().reindex(corredores).to_dict()
            prev_b2 = {}
            for l in corredores:
                s_l = df_tr.loc[df_tr["corredor"] == l, "d"].values
                prev_b2[l] = prever_croston_sba(s_l, alpha=0.15)

            m0 = RandomForestRegressor(**params_rf)
            m0.fit(X_tr, y_tr)
            prev_m0 = dict(zip(corredores, np.maximum(0.0, m0.predict(X_te))))

            estrategias_det["B0_Media"] = prev_b0
            estrategias_det["B2_Croston_SBA"] = prev_b2
            estrategias_det["M0_RandomForest"] = prev_m0

        for est_nome, prev_map in estrategias_det.items():
            for l in corredores:
                registros_prev.append(
                    {
                        "semana": t0,
                        "corredor": l,
                        "estrategia": est_nome,
                        "d_real": d_real[l],
                        "y_prev": prev_map[l],
                    }
                )

            d_df_1 = pd.DataFrame({"c0": [prev_map[l] for l in corredores]}, index=corredores)
            y_sol = resolver_com_ampl(
                ampl, corredores, c_dict, pm_dict, pp_dict, d_df_1, U_dict, a_dict, B_val, tempos_solve
            )
            custo_sem = sum(
                c_dict[l] * y_sol[l]
                + pm_dict[l] * max(0.0, d_real[l] - y_sol[l])
                + pp_dict[l] * max(0.0, y_sol[l] - d_real[l])
                for l in corredores
            )
            dem_tot = sum(d_real.values())
            atend_tot = sum(min(d_real[l], y_sol[l]) for l in corredores)
            servico_sem = 100.0 * atend_tot / dem_tot if dem_tot > 0 else 100.0
            cap_usada = sum(a_dict[l] * y_sol[l] for l in corredores)

            registros_dec.append(
                {
                    "semana": t0,
                    "estrategia": est_nome,
                    "custo_total": custo_sem,
                    "servico_pct": servico_sem,
                    "orcamento_ativo": cap_usada >= (B_val - 1e-4),
                }
            )

        # M3 Estocástico (S=50 cenários via bootstrap empírico de resíduos in-sample de M1)
        df_tr_res = df_tr[["corredor", "d"]].copy()
        df_tr_res["res"] = df_tr_res["d"].values - np.maximum(0.0, m1.predict(X_tr))
        rng = np.random.default_rng(seed + idx_sem)

        cen_cols = [f"s{s}" for s in range(S_cenarios)]
        mat_cen = np.zeros((len(corredores), S_cenarios))
        for i_l, l in enumerate(corredores):
            res_l = df_tr_res.loc[df_tr_res["corredor"] == l, "res"].values
            amostras = rng.choice(res_l, size=S_cenarios, replace=True)
            mat_cen[i_l, :] = np.maximum(0.0, prev_m1[l] + amostras)

        d_df_s = pd.DataFrame(mat_cen, index=corredores, columns=cen_cols)
        y_sol_m3 = resolver_com_ampl(
            ampl, corredores, c_dict, pm_dict, pp_dict, d_df_s, U_dict, a_dict, B_val, tempos_solve
        )
        custo_m3 = sum(
            c_dict[l] * y_sol_m3[l]
            + pm_dict[l] * max(0.0, d_real[l] - y_sol_m3[l])
            + pp_dict[l] * max(0.0, y_sol_m3[l] - d_real[l])
            for l in corredores
        )
        dem_tot = sum(d_real.values())
        atend_m3 = sum(min(d_real[l], y_sol_m3[l]) for l in corredores)
        servico_m3 = 100.0 * atend_m3 / dem_tot if dem_tot > 0 else 100.0
        cap_m3 = sum(a_dict[l] * y_sol_m3[l] for l in corredores)
        orc_ativo_m3 = cap_m3 >= (B_val - 1e-4)

        registros_dec.append(
            {
                "semana": t0,
                "estrategia": "M3_Estocastico",
                "custo_total": custo_m3,
                "servico_pct": servico_m3,
                "orcamento_ativo": orc_ativo_m3,
            }
        )

        if capturar_sp_sp and "SP_SP" in corredores:
            idx_sp = corredores.index("SP_SP")
            cen_sp = mat_cen[idx_sp, :]
            sp_resumo.append(
                {
                    "semana": t0,
                    "d_real": d_real["SP_SP"],
                    "prev_M1": prev_m1["SP_SP"],
                    "prev_M2": prev_m2["SP_SP"],
                    "dec_M3_AMPL": y_sol_m3["SP_SP"],
                    "quantil_emp_tau_cenarios": float(np.quantile(cen_sp, tau_star)),
                    "orcamento_ativo_m3": orc_ativo_m3,
                }
            )
            for val_c in cen_sp:
                sp_cenarios.append({"semana": t0, "demanda_cenario": float(val_c)})

    return (
        pd.DataFrame(registros_dec),
        pd.DataFrame(registros_prev),
        pd.DataFrame(sp_resumo),
        pd.DataFrame(sp_cenarios),
    )


# ==============================================================================
# 4. MÉTRICAS PREDITIVAS, INFERÊNCIA PAREADA (MOVING-BLOCK BOOTSTRAP) E H3
# ==============================================================================
def calcular_tabela1_preditiva(
    df_prev: pd.DataFrame, df_analitica: pd.DataFrame, corredores: list[str]
) -> pd.DataFrame:
    hist_pre = df_analitica[
        df_analitica["corredor"].isin(corredores)
        & (df_analitica["semana"] < pd.to_datetime(DATA_CORTE_PRE_TESTE))
    ].sort_values(["corredor", "semana"])

    escala_naive = {}
    for l, grp in hist_pre.groupby("corredor"):
        diffs = np.abs(np.diff(grp["d"].values))
        escala_naive[l] = float(np.mean(diffs)) if len(diffs) > 0 else 1.0

    modelos = [
        "B1_Naive", "M0_RandomForest", "B2_Croston_SBA",
        "M1_XGB_Pontual", "M2_XGB_Quantil", "B0_Media",
    ]
    linhas = []
    for mod in modelos:
        sub = df_prev[df_prev["estrategia"] == mod].copy()
        err = sub["d_real"].values - sub["y_prev"].values
        mae = float(np.mean(np.abs(err)))
        wape = float(100.0 * np.sum(np.abs(err)) / np.sum(sub["d_real"].values))

        escala_vec = sub["corredor"].map(escala_naive).values
        mase = float(np.mean(np.abs(err) / escala_vec))
        rmsse = float(np.sqrt(np.mean((err / escala_vec) ** 2)))

        pos = sub[sub["d_real"] > 0]
        mape_pos = float(
            100.0 * np.mean(np.abs(pos["d_real"].values - pos["y_prev"].values) / pos["d_real"].values)
        )
        linhas.append(
            {
                "estrategia": mod,
                "MAE": round(mae, 3),
                "WAPE_pct": round(wape, 3),
                "MASE": round(mase, 3),
                "RMSSE": round(rmsse, 3),
                "MAPE_pos_pct": round(mape_pos, 3),
            }
        )
    return pd.DataFrame(linhas)


def moving_block_bootstrap_pareado(
    df_dec: pd.DataFrame,
    est_a: str,
    est_b: str,
    block_size: int = 2,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    piv_c = df_dec.pivot(index="semana", columns="estrategia", values="custo_total").sort_index()
    piv_s = df_dec.pivot(index="semana", columns="estrategia", values="servico_pct").sort_index()

    ca, cb = piv_c[est_a].values, piv_c[est_b].values
    sa, sb = piv_s[est_a].values, piv_s[est_b].values

    diff_pct = float(100.0 * (np.mean(ca) - np.mean(cb)) / np.mean(cb))
    diff_ns = float(np.mean(sa) - np.mean(sb))

    n = len(ca)
    n_blocos = int(np.ceil(n / block_size))
    rng = np.random.default_rng(seed)

    boot_pct = np.zeros(n_boot)
    boot_ns = np.zeros(n_boot)
    for b_i in range(n_boot):
        starts = rng.integers(0, n - block_size + 1, size=n_blocos)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        boot_pct[b_i] = 100.0 * (np.mean(ca[idx]) - np.mean(cb[idx])) / np.mean(cb[idx])
        boot_ns[b_i] = np.mean(sa[idx]) - np.mean(sb[idx])

    lo_p, hi_p = np.percentile(boot_pct, [2.5, 97.5])
    lo_s, hi_s = np.percentile(boot_ns, [2.5, 97.5])
    return {
        "comparacao": f"{est_a} vs {est_b}",
        "diff_pct_media": round(diff_pct, 2),
        "ic95_pct_low": round(float(lo_p), 2),
        "ic95_pct_high": round(float(hi_p), 2),
        "sig_pct": bool((lo_p > 0) or (hi_p < 0)),
        "diff_ns_pp": round(diff_ns, 2),
        "ic95_ns_low": round(float(lo_s), 2),
        "ic95_ns_high": round(float(hi_s), 2),
        "sig_ns": bool((lo_s > 0) or (hi_s < 0)),
    }


def resumir_cenario(df_dec: pd.DataFrame, nome_cenario: str) -> pd.DataFrame:
    piv_c = df_dec.pivot(index="semana", columns="estrategia", values="custo_total")
    c_ora = piv_c["Oraculo"].values
    linhas = []
    for est, grp in df_dec.groupby("estrategia", sort=False):
        c_est = piv_c[est].values
        reg_razoes = 0.0 if est == "Oraculo" else float(100.0 * np.mean((c_est - c_ora) / c_ora))
        reg_medias = (
            0.0
            if est == "Oraculo"
            else float(100.0 * (np.mean(c_est) - np.mean(c_ora)) / np.mean(c_ora))
        )
        linhas.append(
            {
                "Cenario": nome_cenario,
                "Estrategia": est,
                "Custo_Proxy_Medio": round(float(grp["custo_total"].mean()), 2),
                "Regret_Media_Razoes_pct": round(reg_razoes, 2),
                "Regret_Razao_Medias_pct": round(reg_medias, 2),
                "Servico_pct": round(float(grp["servico_pct"].mean()), 2),
                "Cap_Ativa_sem": int(grp["orcamento_ativo"].sum()),
            }
        )
    return pd.DataFrame(linhas)


# ==============================================================================
# 5. GERAÇÃO AUTOMÁTICA DAS 8 FIGURAS VETORIAIS (PADRÃO IEEE / ESCALA DE CINZA)
# ==============================================================================
def gerar_figuras_ieee(out_dir: str):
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
    COL1_W, COL2_W = 3.48, 7.12
    MESES_PT = {
        1: "Jan", 2: "Fev", 3: "Mar", 4: "Abr", 5: "Mai", 6: "Jun",
        7: "Jul", 8: "Ago", 9: "Set", 10: "Out", 11: "Nov", 12: "Dez",
    }

    def fmt_mes_ano_pt(x, pos=None):
        dt = mdates.num2date(x)
        return f"{MESES_PT[dt.month]}/{dt.strftime('%y')}"

    eda_sem = pd.read_csv(os.path.join(out_dir, "eda_serie_semanal.csv"), parse_dates=["semana"])
    eda_corr = pd.read_csv(os.path.join(out_dir, "eda_corredores.csv"))
    sens_res = pd.read_csv(os.path.join(out_dir, "sensibilidade_resumo.csv"))
    inf_par = pd.read_csv(os.path.join(out_dir, "inferencia_pareada.csv"))
    cal_df = pd.read_csv(os.path.join(out_dir, "calibracao_quantis.csv"))
    grade_pen = pd.read_csv(os.path.join(out_dir, "grade_penalidade.csv"))
    ex_sp_res = pd.read_csv(os.path.join(out_dir, "exemplo_sp_sp_resumo.csv"), parse_dates=["semana"])
    ex_sp_cen = pd.read_csv(os.path.join(out_dir, "exemplo_sp_sp_cenarios.csv"), parse_dates=["semana"])
    dec_base = pd.read_csv(os.path.join(out_dir, "decisoes_base_semanal.csv"), parse_dates=["semana"])

    # Fig. 1: Matriz OD Top-8 UFs (volume e esparsidade)
    top_ufs = (
        eda_corr.groupby("uf_orig")["vol_total"].sum().nlargest(8).index.tolist()
    )
    mat_vol = np.zeros((8, 8))
    mat_esp = np.full((8, 8), np.nan)
    for i, uo in enumerate(top_ufs):
        for j, ud in enumerate(top_ufs):
            row = eda_corr[(eda_corr["uf_orig"] == uo) & (eda_corr["uf_dest"] == ud)]
            if not row.empty:
                mat_vol[i, j] = row["vol_total"].values[0]
                mat_esp[i, j] = 100.0 * row["prop_zeros_total"].values[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL2_W, 2.95))
    plt.subplots_adjust(wspace=0.28)
    im1 = ax1.imshow(np.log1p(mat_vol), cmap="Greys", aspect="auto")
    ax1.set_xticks(range(8)); ax1.set_xticklabels(top_ufs)
    ax1.set_yticks(range(8)); ax1.set_yticklabels(top_ufs)
    ax1.set_xlabel("UF Destino"); ax1.set_ylabel("UF Origem")
    ax1.set_title("(a) Volume total (itens)")
    for i in range(8):
        for j in range(8):
            v = mat_vol[i, j]
            txt = f"{v/1000:.1f}k".replace(".", ",") if v >= 1000 else f"{int(v)}"
            cor_txt = "white" if np.log1p(v) > np.log1p(mat_vol).max() * 0.62 else "black"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=6.4, color=cor_txt)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="log(1 + itens)")

    im2 = ax2.imshow(mat_esp, cmap="Greys", vmin=0, vmax=100, aspect="auto")
    ax2.set_xticks(range(8)); ax2.set_xticklabels(top_ufs)
    ax2.set_yticks(range(8)); ax2.set_yticklabels(top_ufs)
    ax2.set_xlabel("UF Destino"); ax2.set_ylabel("UF Origem")
    ax2.set_title("(b) Semanas com demanda nula (%)")
    for i in range(8):
        for j in range(8):
            e = mat_esp[i, j]
            txt = "—" if np.isnan(e) else f"{int(round(e))}"
            cor_txt = "white" if (not np.isnan(e) and e > 62) else "black"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=6.4, color=cor_txt)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="% semanas zero")

    fig.savefig(os.path.join(out_dir, "fig1_matriz_od_esparsidade.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig1_matriz_od_esparsidade.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig. 2: Protocolo de origem móvel e trajetória do marketplace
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
    ax.set_ylim(0, eda_sem["demanda_total"].max() * 1.22)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_mes_ano_pt))
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=6.9)
    fig.savefig(os.path.join(out_dir, "fig2_protocolo_origem_movel.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig2_protocolo_origem_movel.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig. 5 (Fig. 3 no texto): Forest plot pareado
    selecao_fp = [
        ("Base (P1 | 4c/0,5c | 1,3B)", "M1_XGB_Pontual vs B1_Naive", "Base: M1 vs. B1"),
        ("Base (P1 | 4c/0,5c | 1,3B)", "M2_XGB_Quantil vs M1_XGB_Pontual", "Base: M2 vs. M1"),
        ("Base (P1 | 4c/0,5c | 1,3B)", "M3_Estocastico vs M1_XGB_Pontual", "Base: M3 vs. M1"),
        ("Base (P1 | 4c/0,5c | 1,3B)", "M3_Estocastico vs B1_Naive", "Base: M3 vs. B1"),
        ("Alta Penalidade (8c/0,5c)", "M2_XGB_Quantil vs M1_XGB_Pontual", "8c: M2 vs. M1"),
        ("Alta Penalidade (8c/0,5c)", "M3_Estocastico vs M1_XGB_Pontual", "8c: M3 vs. M1"),
        ("Alta Penalidade (8c/0,5c)", "M3_Estocastico vs B1_Naive", "8c: M3 vs. B1"),
        ("Cap. Restrita (1,0B)", "M3_Estocastico vs M1_XGB_Pontual", "1,0xB: M3 vs. M1"),
        ("Cap. Restrita (1,0B)", "M3_Estocastico vs B1_Naive", "1,0xB: M3 vs. B1"),
    ]
    rows_fp = []
    for cen, comp, lbl in selecao_fp:
        r = inf_par[(inf_par["Cenario"] == cen) & (inf_par["comparacao"] == comp)].iloc[0]
        rows_fp.append((lbl, r))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL2_W, 3.1), sharey=True)
    plt.subplots_adjust(wspace=0.14)
    y_pos = np.arange(len(rows_fp))[::-1]
    for idx, (lbl, r) in enumerate(rows_fp):
        yp = y_pos[idx]
        mk1 = "s" if r["sig_pct"] else "o"
        mfc1 = "black" if r["sig_pct"] else "white"
        ax1.errorbar(
            r["diff_pct_media"], yp,
            xerr=[[r["diff_pct_media"] - r["ic95_pct_low"]], [r["ic95_pct_high"] - r["diff_pct_media"]]],
            fmt=mk1, color="black", markerfacecolor=mfc1, markersize=5.0, capsize=2.8, linewidth=1.1,
        )
        mk2 = "s" if r["sig_ns"] else "o"
        mfc2 = "black" if r["sig_ns"] else "white"
        ax2.errorbar(
            r["diff_ns_pp"], yp,
            xerr=[[r["diff_ns_pp"] - r["ic95_ns_low"]], [r["ic95_ns_high"] - r["diff_ns_pp"]]],
            fmt=mk2, color="black", markerfacecolor=mfc2, markersize=5.0, capsize=2.8, linewidth=1.1,
        )
    ax1.axvline(0, color="black", linestyle="--", linewidth=0.9)
    ax2.axvline(0, color="black", linestyle="--", linewidth=0.9)
    ax1.set_yticks(y_pos); ax1.set_yticklabels([x[0] for x in rows_fp])
    ax1.set_xlabel("Diferença de custo proxy (Δ%, IC 95%)")
    ax2.set_xlabel("Diferença de serviço (Δ p.p., IC 95%)")
    ax1.set_title("(a) Custo proxy (menor = melhor)")
    ax2.set_title("(b) Nível de serviço (maior = melhor)")
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    ax2.grid(axis="x", linestyle=":", alpha=0.55)
    fig.savefig(os.path.join(out_dir, "fig5_forest_plot_pareado.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig5_forest_plot_pareado.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig. 7 (Fig. 4 no texto): Fronteira custo proxy x serviço
    base_nm = "Base (P1 | 4c/0,5c | 1,3B)"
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
                ax2.annotate("M3", xy=(x_val, y_val), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, fontweight="bold")

    ax2.set_xlabel("Nível de serviço (%)")
    ax2.set_ylabel("Custo proxy médio (mil)")
    ax2.set_xlim(82.0, 93.2); ax2.set_ylim(34.0, 51.5)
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
    ax2.legend(handles=leg_f2, loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="black", fontsize=6.3, columnspacing=0.8)
    fig.savefig(os.path.join(out_dir, "fig7_fronteira_custo_servico.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig7_fronteira_custo_servico.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig. 6 (Fig. 5 no texto): Custo proxy x razão de penalidade p-/p+
    fig, ax = plt.subplots(figsize=(COL1_W, 2.75))
    ax.plot(grade_pen["razao_pm_pp"], grade_pen["B1_Naive"] / 1000.0, "--o", color="#555555", markerfacecolor="white", markersize=4, label="B1_Naive")
    ax.plot(grade_pen["razao_pm_pp"], grade_pen["M1_XGB_Pontual"] / 1000.0, ":s", color="#333333", markerfacecolor="#cccccc", markersize=4, label="M1_XGB_Pontual")
    ax.plot(grade_pen["razao_pm_pp"], grade_pen["M2_XGB_Quantil"] / 1000.0, "-.^", color="#666666", markerfacecolor="#888888", markersize=4.5, label="M2_XGB_Quantil")
    ax.plot(grade_pen["razao_pm_pp"], grade_pen["M3_Estocastico"] / 1000.0, "-D", color="black", markerfacecolor="black", markersize=4, linewidth=1.5, label="M3_Estocastico")
    ax.axvline(8.0, color="#777777", linestyle=":", linewidth=0.9)
    ax.set_xlabel("Razão de penalidade $p^- / p^+$")
    ax.set_ylabel("Custo proxy médio (mil)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ",")))
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=6.6)
    fig.savefig(os.path.join(out_dir, "fig6_custo_razao_penalidade.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig6_custo_razao_penalidade.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig. 3 (Fig. 6 no texto): Mecanismo do jornaleiro em SP_SP
    cand = ex_sp_res[
        (~ex_sp_res["orcamento_ativo_m3"])
        & (ex_sp_res["prev_M2"] < ex_sp_res["prev_M1"])
        & (ex_sp_res["prev_M1"] < ex_sp_res["dec_M3_AMPL"])
    ]
    row_ex = cand.iloc[len(cand) // 2]
    sem_ex = row_ex["semana"]
    cen_vals = ex_sp_cen[ex_sp_cen["semana"] == sem_ex]["demanda_cenario"].values

    fig, ax = plt.subplots(figsize=(COL1_W, 2.75))
    counts, _, _ = ax.hist(
        cen_vals, bins=12, color="#d0d0d0", edgecolor="black",
        linewidth=0.7, alpha=0.9, label="50 cenários M3 (M1 + resíduos)",
    )
    ax.axvline(row_ex["prev_M2"], color="#666666", linestyle=":", linewidth=1.6, label=f"M2 quantílico ({row_ex['prev_M2']:.0f})")
    ax.axvline(row_ex["prev_M1"], color="#333333", linestyle="--", linewidth=1.4, label=f"M1 pontual ({row_ex['prev_M1']:.0f})")
    ax.axvline(row_ex["dec_M3_AMPL"], color="black", linestyle="-", linewidth=1.8, label=f"M3 AMPL / $q_{{\\tau^*}}$ ({row_ex['dec_M3_AMPL']:.0f})")
    ax.axvline(row_ex["d_real"], color="black", linestyle="-.", linewidth=1.4, label=f"Demanda real ({row_ex['d_real']:.0f})")
    ax.set_ylim(0, max(counts) * 1.48)
    ax.set_xlabel("Demanda / capacidade reservada (itens)")
    ax.set_ylabel("Frequência de cenários")
    ax.set_title(f"Corredor SP_SP — semana {sem_ex.strftime('%d/%m/%Y')}")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=6.2)
    fig.savefig(os.path.join(out_dir, "fig3_mecanismo_jornaleiro_spsp.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig3_mecanismo_jornaleiro_spsp.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig. 4 (Fig. 7 no texto): Curva de calibração dos quantis
    fig, ax = plt.subplots(figsize=(COL1_W, 2.75))
    taus_pct = cal_df["tau"].values * 100.0
    ax.plot([10, 90], [10, 90], "--", color="#888888", linewidth=0.9, label="Calibração ideal")
    ax.plot(taus_pct, cal_df["cob_M2_treino"], ":o", color="#555555", markerfacecolor="white", markersize=4, label="M2 direto (treino)")
    ax.plot(taus_pct, cal_df["cob_M2_teste"], "-o", color="#555555", markerfacecolor="#888888", markersize=4.5, label="M2 direto (teste)")
    ax.plot(taus_pct, cal_df["cob_M1res_treino"], ":s", color="black", markerfacecolor="white", markersize=4, label="M1 + resíduos (treino)")
    ax.plot(taus_pct, cal_df["cob_M1res_teste"], "-s", color="black", markerfacecolor="black", markersize=4.5, label="M1 + resíduos (teste)")
    ax.set_xlabel("Quantil nominal τ (%)")
    ax.set_ylabel("Cobertura empírica (%)")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=6.2)
    fig.savefig(os.path.join(out_dir, "fig4_calibracao_quantis.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig4_calibracao_quantis.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig. A1 (Apêndice): Trajetória semanal do custo proxy
    piv_dec = dec_base.pivot(index="semana", columns="estrategia", values="custo_total").sort_index()
    fig, ax = plt.subplots(figsize=(COL2_W, 2.7))
    ax.plot(piv_dec.index, piv_dec["Oraculo"] / 1000.0, "--", color="#777777", linewidth=1.1, label="Oráculo")
    ax.plot(piv_dec.index, piv_dec["B1_Naive"] / 1000.0, ":o", color="#444444", markerfacecolor="white", markersize=3.8, label="B1_Naive")
    ax.plot(piv_dec.index, piv_dec["M1_XGB_Pontual"] / 1000.0, "-.^", color="#333333", markerfacecolor="#cccccc", markersize=4, label="M1_XGB_Pontual")
    ax.plot(piv_dec.index, piv_dec["M3_Estocastico"] / 1000.0, "-s", color="black", markerfacecolor="black", markersize=3.8, linewidth=1.35, label="M3_Estocastico")
    ax.set_ylabel("Custo proxy realizado (mil)")
    ax.set_xlabel("Origem de avaliação (segunda-feira, 2018)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="upper left", ncol=4, frameon=True, facecolor="white", edgecolor="black", fontsize=7.0)
    fig.savefig(os.path.join(out_dir, "figA1_custo_semanal_apendice.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "figA1_custo_semanal_apendice.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 6. ORQUESTRAÇÃO PRINCIPAL (CLI)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Pipeline Reprodutível PFC2 (UFG/EMC)")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória fixa (padrão: 42)")
    parser.add_argument("--data-dir", type=str, default=None, help="Diretório local dos CSVs da Olist")
    parser.add_argument("--out-dir", type=str, default="artigo_outputs", help="Diretório de saída")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(args.seed)

    ampl = AMPL()
    env_info = registrar_ambiente(ampl, args.out_dir)
    print("=== AMBIENTE AUDITADO ===")
    for k, v in env_info.items():
        print(f"  {k}: {v}")

    dfs = carregar_dados_olist(args.data_dir)
    df_grade, df_itens_bruto = executar_etl_blindado(dfs)
    df_analitica = criar_features_sem_vazamento(df_grade, df_itens_bruto)
    executar_canary_test(df_grade, df_itens_bruto)
    print("Canary Test causal aprovado: 0 vazamento temporal nas 12 features.")

    # Exportação EDA
    eda_sem = (
        df_grade.groupby("semana")
        .agg(demanda_total=("d", "sum"), corredores_ativos=("d", lambda s: (s > 0).sum()))
        .reset_index()
    )
    eda_sem.to_csv(os.path.join(args.out_dir, "eda_serie_semanal.csv"), index=False)

    hist_pre = df_analitica[df_analitica["semana"] < pd.to_datetime(DATA_CORTE_PRE_TESTE)]
    top30 = sorted(hist_pre.groupby("corredor")["d"].sum().nlargest(30).index.tolist())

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

    # Cenário Base + Sensibilidades
    tempos_solve = {"S1_det": [], "S50_est": []}
    cenarios_cfg = [
        ("Base (P1 | 4c/0,5c | 1,3B)", "P1", 4.0, 0.5, 1.3, True, True),
        ("Proxy P2 (Peso/Vol)", "P2", 4.0, 0.5, 1.3, False, False),
        ("Proxy P3 (kg*km)", "P3", 4.0, 0.5, 1.3, False, False),
        ("Alta Penalidade (8c/0,5c)", "P1", 8.0, 0.5, 1.3, False, False),
        ("Cap. Restrita (1,0B)", "P1", 4.0, 0.5, 1.0, False, False),
    ]

    resumos_all = []
    inf_all = []
    for nome_c, px, mf, me, fo, inc_all, cap_sp in cenarios_cfg:
        d_c, p_c, sp_r, sp_c = rodar_cenario_completo(
            ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, top30,
            proxy=px, mult_falta=mf, mult_excesso=me, fator_orc=fo,
            S_cenarios=50, incluir_todos_baselines=inc_all, seed=args.seed,
            tempos_solve=tempos_solve, capturar_sp_sp=cap_sp,
        )
        resumos_all.append(resumir_cenario(d_c, nome_c))

        if inc_all:
            d_c.to_csv(os.path.join(args.out_dir, "decisoes_base_semanal.csv"), index=False)
            p_c.to_csv(os.path.join(args.out_dir, "previsoes_base_semanal.csv"), index=False)
            sp_r.to_csv(os.path.join(args.out_dir, "exemplo_sp_sp_resumo.csv"), index=False)
            sp_c.to_csv(os.path.join(args.out_dir, "exemplo_sp_sp_cenarios.csv"), index=False)

            tab1 = calcular_tabela1_preditiva(p_c, df_analitica, top30)
            tab1.to_csv(os.path.join(args.out_dir, "tabela1_preditiva.csv"), index=False)

            pares = [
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
            pares = [
                ("M3_Estocastico", "B1_Naive"),
                ("M3_Estocastico", "M1_XGB_Pontual"),
                ("M2_XGB_Quantil", "M1_XGB_Pontual"),
                ("M2_XGB_Quantil", "B1_Naive"),
            ]

        for ea, eb in pares:
            res_p = moving_block_bootstrap_pareado(d_c, ea, eb, block_size=2, n_boot=2000, seed=args.seed)
            res_p["Cenario"] = nome_c
            inf_all.append(res_p)

    pd.concat(resumos_all, ignore_index=True).to_csv(
        os.path.join(args.out_dir, "sensibilidade_resumo.csv"), index=False
    )
    pd.DataFrame(inf_all).to_csv(
        os.path.join(args.out_dir, "inferencia_pareada.csv"), index=False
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
    pd.DataFrame(linhas_t).to_csv(
        os.path.join(args.out_dir, "tempos_solver_ampl.csv"), index=False
    )

    # Estratificação H3 (corredores ativos <= 70% zeros nas 26s pré-teste)
    ativos_h3 = eda_corr[eda_corr["prop_zeros_pre26s"] <= 0.70].copy()
    med_esp = float(ativos_h3["prop_zeros_pre26s"].median())
    corr_densos = sorted(ativos_h3[ativos_h3["prop_zeros_pre26s"] <= med_esp]["corredor"].tolist())
    corr_esparsos = sorted(ativos_h3[ativos_h3["prop_zeros_pre26s"] > med_esp]["corredor"].tolist())

    d_den, _, _, _ = rodar_cenario_completo(
        ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, corr_densos,
        proxy="P1", mult_falta=4.0, mult_excesso=0.5, fator_orc=1.3,
        S_cenarios=50, incluir_todos_baselines=False, seed=args.seed,
    )
    d_esp, _, _, _ = rodar_cenario_completo(
        ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, corr_esparsos,
        proxy="P1", mult_falta=4.0, mult_excesso=0.5, fator_orc=1.3,
        S_cenarios=50, incluir_todos_baselines=False, seed=args.seed,
    )
    h3_rows = []
    for est_h in ["M2_XGB_Quantil", "M3_Estocastico"]:
        r_d = moving_block_bootstrap_pareado(d_den, est_h, "M1_XGB_Pontual", seed=args.seed)
        r_d["estrato"] = "Denso"; r_d["n_corredores"] = len(corr_densos)
        r_e = moving_block_bootstrap_pareado(d_esp, est_h, "M1_XGB_Pontual", seed=args.seed)
        r_e["estrato"] = "Esparso"; r_e["n_corredores"] = len(corr_esparsos)
        h3_rows.extend([r_d, r_e])
    pd.DataFrame(h3_rows).to_csv(os.path.join(args.out_dir, "estratificacao_h3.csv"), index=False)

    # Curva de calibração quantílica (treino vs. teste)
    params_xgb, _ = obter_params_congelados(args.seed)
    sub_top = df_analitica[df_analitica["corredor"].isin(top30)].copy()
    cal_rows = []
    for tau in [0.10, 0.50, 2.0 / 3.0, 0.90]:
        cob_m2_tr, cob_m2_te, cob_res_tr, cob_res_te = [], [], [], []
        for t0 in ORIGENS_TESTE:
            tr = sub_top[sub_top["semana"] < t0]
            te = sub_top[sub_top["semana"] == t0]
            m1_c = xgb.XGBRegressor(objective="reg:squarederror", **params_xgb).fit(tr[FEATURES_COLS], tr["d"])
            m2_c = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=tau, **params_xgb).fit(tr[FEATURES_COLS], tr["d"])

            p2_tr = np.maximum(0.0, m2_c.predict(tr[FEATURES_COLS]))
            p2_te = np.maximum(0.0, m2_c.predict(te[FEATURES_COLS]))
            cob_m2_tr.append(100.0 * np.mean(tr["d"].values <= p2_tr))
            cob_m2_te.append(100.0 * np.mean(te["d"].values <= p2_te))

            tr_res = tr[["corredor", "d"]].copy()
            tr_res["res"] = tr_res["d"].values - np.maximum(0.0, m1_c.predict(tr[FEATURES_COLS]))
            q_cor = tr_res.groupby("corredor")["res"].quantile(tau)
            p1_tr = np.maximum(0.0, m1_c.predict(tr[FEATURES_COLS]) + tr["corredor"].map(q_cor).values)
            p1_te = np.maximum(0.0, m1_c.predict(te[FEATURES_COLS]) + te["corredor"].map(q_cor).values)
            cob_res_tr.append(100.0 * np.mean(tr["d"].values <= p1_tr))
            cob_res_te.append(100.0 * np.mean(te["d"].values <= p1_te))

        cal_rows.append(
            {
                "tau": round(tau, 4),
                "cob_M2_treino": round(float(np.mean(cob_m2_tr)), 2),
                "cob_M2_teste": round(float(np.mean(cob_m2_te)), 2),
                "cob_M1res_treino": round(float(np.mean(cob_res_tr)), 2),
                "cob_M1res_teste": round(float(np.mean(cob_res_te)), 2),
            }
        )
    pd.DataFrame(cal_rows).to_csv(os.path.join(args.out_dir, "calibracao_quantis.csv"), index=False)

    # Grade Custo x Razão de Penalidade p-/p+ (2,5 a 16,0)
    grade_rows = []
    for rz in [2.5, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]:
        mf_g = rz * 0.5
        d_g, _, _, _ = rodar_cenario_completo(
            ampl, df_analitica, df_itens_bruto, ORIGENS_TESTE, top30,
            proxy="P1", mult_falta=mf_g, mult_excesso=0.5, fator_orc=1.3,
            S_cenarios=50, incluir_todos_baselines=False, seed=args.seed,
        )
        med_g = d_g.groupby("estrategia")["custo_total"].mean()
        grade_rows.append(
            {
                "razao_pm_pp": rz,
                "B1_Naive": round(float(med_g["B1_Naive"]), 2),
                "M1_XGB_Pontual": round(float(med_g["M1_XGB_Pontual"]), 2),
                "M2_XGB_Quantil": round(float(med_g["M2_XGB_Quantil"]), 2),
                "M3_Estocastico": round(float(med_g["M3_Estocastico"]), 2),
            }
        )
    pd.DataFrame(grade_rows).to_csv(os.path.join(args.out_dir, "grade_penalidade.csv"), index=False)

    # Geração das 8 figuras vetoriais a partir dos CSVs salvos
    gerar_figuras_ieee(args.out_dir)
    print(f"Pipeline concluído com sucesso! Artefatos salvos em '{args.out_dir}/'.")


if __name__ == "__main__":
    main()
