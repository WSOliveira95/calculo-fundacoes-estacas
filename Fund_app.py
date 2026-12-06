"""
Aplicativo Streamlit — Cálculo de Fundações Profundas (Estacas)
Capacidade geotécnica (Décourt-Quaresma + Aoki-Velloso)
Dimensionamento estrutural (Alonso 2019 / NBR 6118 / NBR 6122)
Detalhamento executivo (estribos, cobrimento, ancoragem), análise metro a metro (>= 5 MPa),
análise executiva com Nível d'Água (NA) e exportação completa de tabelas e gráficos.
"""

import io
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ─────────────────────────────────────────────
# CONFIGURAÇÃO DA PÁGINA
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Fundações — Estacas & Detalhamento",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CONSTANTES / TABELAS DE PARÂMETROS
# ─────────────────────────────────────────────

SOLOS_AV = {
    "Areia": {"K": 1000, "alpha": 0.014},
    "Areia argilosa": {"K": 600, "alpha": 0.030},
    "Areia argilo-siltosa": {"K": 500, "alpha": 0.028},
    "Areia silto-argilosa": {"K": 700, "alpha": 0.024},
    "Areia siltosa": {"K": 800, "alpha": 0.020},
    "Argila": {"K": 200, "alpha": 0.060},
    "Argila arenosa": {"K": 350, "alpha": 0.024},
    "Argila areno-siltosa": {"K": 300, "alpha": 0.028},
    "Argila silto-arenosa": {"K": 330, "alpha": 0.030},
    "Argila siltosa": {"K": 220, "alpha": 0.040},
    "Silte": {"K": 400, "alpha": 0.030},
    "Silte areno-argiloso": {"K": 450, "alpha": 0.028},
    "Silte arenoso": {"K": 550, "alpha": 0.022},
    "Silte argilo-arenoso": {"K": 250, "alpha": 0.030},
    "Silte argiloso": {"K": 230, "alpha": 0.034},
}

SOLOS_DC = {
    "Argila": 120,
    "Argila arenosa": 120,
    "Argila areno-siltosa": 120,
    "Argila silto-arenosa": 120,
    "Argila siltosa": 120,
    "Silte": 200,
    "Silte argiloso": 200,
    "Silte argilo-arenoso": 200,
    "Silte areno-argiloso": 250,
    "Silte arenoso": 250,
    "Areia": 400,
    "Areia argilosa": 400,
    "Areia argilo-siltosa": 400,
    "Areia silto-argilosa": 400,
    "Areia siltosa": 400,
}

FATORES_AV = {
    "Hélice contínua": {"F1": 3.0, "F2": 3.8},
    "Escavada com lama bentonítica": {"F1": 3.5, "F2": 4.5},
    "Escavada grande diâmetro": {"F1": 3.5, "F2": 7.0},
    "Escavada pequeno diâmetro": {"F1": 3.0, "F2": 6.0},
    "Franki - fuste apiloado": {"F1": 2.3, "F2": 3.0},
    "Franki - fuste vibrado": {"F1": 2.3, "F2": 3.2},
    "Metálica": {"F1": 1.75, "F2": 3.5},
    "Pré-moldada cravada": {"F1": 2.5, "F2": 3.5},
    "Pré-moldada prensada": {"F1": 1.2, "F2": 2.3},
    "Raiz": {"F1": 2.2, "F2": 2.4},
    "Strauss": {"F1": 4.2, "F2": 3.9},
}

ALFA_DC = {
    "Hélice contínua": 0.3,
    "Escavada com lama bentonítica": 0.6,
    "Escavada grande diâmetro": 0.6,
    "Escavada pequeno diâmetro": 0.6,
    "Franki - fuste apiloado": 1.0,
    "Franki - fuste vibrado": 1.0,
    "Metálica": 1.0,
    "Pré-moldada cravada": 1.0,
    "Pré-moldada prensada": 1.0,
    "Raiz": 0.6,
    "Strauss": 0.6,
}

BETA_DC = {
    "Hélice contínua": 1.0,
    "Escavada com lama bentonítica": 0.75,
    "Escavada grande diâmetro": 0.65,
    "Escavada pequeno diâmetro": 0.65,
    "Franki - fuste apiloado": 1.0,
    "Franki - fuste vibrado": 1.0,
    "Metálica": 1.0,
    "Pré-moldada cravada": 1.0,
    "Pré-moldada prensada": 1.0,
    "Raiz": 1.5,
    "Strauss": 0.65,
}

COEF_ESTRUTURAIS = {
    "Hélice contínua": {"fck_rec": 20, "gf": 1.4, "gs": 1.15, "gc": 1.8, "cob_mm": 50, "taxa_min": 0.005, "n_min": 5, "phi_min": 10.0},
    "Escavada com lama bentonítica": {"fck_rec": 20, "gf": 1.4, "gs": 1.15, "gc": 1.8, "cob_mm": 50, "taxa_min": 0.005, "n_min": 6, "phi_min": 12.5},
    "Escavada grande diâmetro": {"fck_rec": 20, "gf": 1.4, "gs": 1.15, "gc": 1.8, "cob_mm": 50, "taxa_min": 0.005, "n_min": 6, "phi_min": 12.5},
    "Escavada pequeno diâmetro": {"fck_rec": 20, "gf": 1.4, "gs": 1.15, "gc": 1.8, "cob_mm": 45, "taxa_min": 0.005, "n_min": 5, "phi_min": 10.0},
    "Franki - fuste apiloado": {"fck_rec": 20, "gf": 1.4, "gs": 1.15, "gc": 1.8, "cob_mm": 50, "taxa_min": 0.005, "n_min": 5, "phi_min": 10.0},
    "Franki - fuste vibrado": {"fck_rec": 20, "gf": 1.4, "gs": 1.15, "gc": 1.8, "cob_mm": 50, "taxa_min": 0.005, "n_min": 5, "phi_min": 10.0},
    "Metálica": {"fck_rec": 25, "gf": 1.4, "gs": 1.15, "gc": 1.4, "cob_mm": 30, "taxa_min": 0.004, "n_min": 4, "phi_min": 10.0},
    "Pré-moldada cravada": {"fck_rec": 35, "gf": 1.4, "gs": 1.15, "gc": 1.4, "cob_mm": 30, "taxa_min": 0.004, "n_min": 4, "phi_min": 8.0},
    "Pré-moldada prensada": {"fck_rec": 35, "gf": 1.4, "gs": 1.15, "gc": 1.3, "cob_mm": 30, "taxa_min": 0.004, "n_min": 4, "phi_min": 8.0},
    "Raiz": {"fck_rec": 25, "gf": 1.4, "gs": 1.15, "gc": 1.6, "cob_mm": 35, "taxa_min": 0.005, "n_min": 5, "phi_min": 10.0},
    "Strauss": {"fck_rec": 15, "gf": 1.4, "gs": 1.15, "gc": 1.9, "cob_mm": 45, "taxa_min": 0.005, "n_min": 5, "phi_min": 10.0},
}

LISTA_SOLOS = list(SOLOS_AV.keys())
LISTA_ESTACAS = list(FATORES_AV.keys())

# ─────────────────────────────────────────────
# FUNÇÕES AUXILIARES DE EXPORTAÇÃO
# ─────────────────────────────────────────────

def render_download_chart(fig: go.Figure, filename_base: str, key_prefix: str):
    """Renderiza botões de download do gráfico (PNG se kaleido disponível + HTML interativo)."""
    col_d1, col_d2, _ = st.columns([1.3, 1.5, 4])
    with col_d1:
        try:
            img_bytes = fig.to_image(format="png", width=1100, height=550, scale=2)
            st.download_button(
                label="🖼️ Baixar Gráfico (PNG)",
                data=img_bytes,
                file_name=f"{filename_base}.png",
                mime="image/png",
                key=f"{key_prefix}_png",
                use_container_width=True,
            )
        except Exception:
            html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
            st.download_button(
                label="🌐 Baixar Gráfico (HTML)",
                data=html_bytes,
                file_name=f"{filename_base}.html",
                mime="text/html",
                key=f"{key_prefix}_html_fallback",
                use_container_width=True,
            )
    with col_d2:
        html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
        st.download_button(
            label="📊 Gráfico Interativo (HTML)",
            data=html_bytes,
            file_name=f"{filename_base}.html",
            mime="text/html",
            key=f"{key_prefix}_html",
            use_container_width=True,
        )


def to_excel_bytes(sheets: dict) -> bytes:
    """Converte um dicionário {nome_aba: DataFrame} em bytes de arquivo .xlsx."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            if df is not None and not df.empty:
                df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
    return output.getvalue()


# ─────────────────────────────────────────────
# FUNÇÕES DE CÁLCULO GEOTÉCNICO E ESTRUTURAL
# ─────────────────────────────────────────────

def area_ponta(diam_cm: float) -> float:
    r = diam_cm / 200.0
    return math.pi * r * r


def perimetro(diam_cm: float) -> float:
    return math.pi * (diam_cm / 100.0)


def calcular_capacidade(
    df_spt: pd.DataFrame,
    diam_cm: float,
    tipo_estaca: str,
    fs: float = 3.0,
    fck_estaca: float = 25.0,
) -> pd.DataFrame:
    Ap = area_ponta(diam_cm)
    U = perimetro(diam_cm)
    F1 = FATORES_AV[tipo_estaca]["F1"]
    F2 = FATORES_AV[tipo_estaca]["F2"]
    alfa_dc = ALFA_DC.get(tipo_estaca, 0.3)
    beta_dc = BETA_DC.get(tipo_estaca, 1.0)

    R_estaca = (Ap * fck_estaca * 1000.0) / 1.4

    resultados = []
    RL_acum_dc = 0.0
    RL_acum_av = 0.0

    for i, row in df_spt.iterrows():
        prof = float(row["Prof (m)"])
        N = float(row["SPT"])
        solo = str(row["Solo"])

        # Décourt-Quaresma
        K_dc = SOLOS_DC.get(solo, 200)
        qp = N * K_dc
        Rp_dc = qp * Ap
        qs = 10.0 * (N / 3.0 + 1.0)
        delta_h = prof if i == 0 else prof - float(df_spt.iloc[i - 1]["Prof (m)"])
        if delta_h <= 0:
            delta_h = 1.0
        RL_camada = qs * U * delta_h * beta_dc
        RL_acum_dc += RL_camada

        Qtot_dc = alfa_dc * Rp_dc + RL_acum_dc
        Qadm_dc = Qtot_dc / fs if fs > 0 else 0.0

        # Aoki-Velloso
        params = SOLOS_AV.get(solo, {"K": 230, "alpha": 0.034})
        K_av = params["K"]
        alpha_av = params["alpha"]

        Rp_av = (K_av * N * Ap) / F1
        fs_av = (alpha_av * K_av * N) / F2
        RL_camada_av = fs_av * U * delta_h
        RL_acum_av += RL_camada_av
        Qtot_av = Rp_av + RL_acum_av
        Qadm_av = Qtot_av / fs if fs > 0 else 0.0

        Q_calc = min(Qadm_dc, Qadm_av, R_estaca) if N > 0 else 0.0

        resultados.append({
            "Prof (m)": prof,
            "SPT": N,
            "Solo": solo,
            "Rp_DC (kN)": round(Rp_dc, 1),
            "RL_DC (kN)": round(RL_acum_dc, 1),
            "Qtot_DC (kN)": round(Qtot_dc, 1),
            "Qadm_DC (kN)": round(Qadm_dc, 1),
            "Rp_AV (kN)": round(Rp_av, 1),
            "RL_AV (kN)": round(RL_acum_av, 1),
            "Qtot_AV (kN)": round(Qtot_av, 1),
            "Qadm_AV (kN)": round(Qadm_av, 1),
            "Q_calc (kN)": round(Q_calc, 1),
            "R_estaca (kN)": round(R_estaca, 1),
        })

    return pd.DataFrame(resultados)


def dimensionar_compressao(
    N_kN: float,
    diam_m: float,
    fck: float,
    fyk: float,
    gf: float,
    gc: float,
    gs: float,
    Es: float,
    h_cm: float,
    diam_barra_mm: float,
    taxa_min_exec: float = 0.005,
    n_barras_min_exec: int = 5,
) -> dict:
    """Dimensionamento à compressão axial com verificação de armadura mínima executiva."""
    Ac = math.pi * (diam_m ** 2) / 4.0
    Nd = gf * N_kN
    amp = max(1.10, 1.0 + 6.0 / h_cm)
    Nd_amp = Nd * amp

    fcd = fck / gc
    fyd = min(fyk / gs, 0.002 * Es)

    R_concreto = 0.85 * Ac * fcd * 1000.0
    As_calc = abs((Nd_amp - R_concreto) / (fyd * 1000.0))
    As_min = taxa_min_exec * Ac
    As_adot = max(As_calc, As_min)
    As_cm2 = As_adot * 10000.0

    area_barra = math.pi * (diam_barra_mm / 10.0) ** 2 / 4.0
    n_barras_area = math.ceil(As_cm2 / area_barra) if area_barra > 0 else 0
    n_barras = max(n_barras_area, n_barras_min_exec)
    As_forn = n_barras * area_barra

    tensao_media = (N_kN / Ac) / 1000.0 if Ac > 0 else 0.0

    return {
        "Ac_m2": Ac,
        "Nd_kN": Nd,
        "amp": amp,
        "Nd_amp_kN": Nd_amp,
        "fcd_MPa": fcd,
        "fyd_MPa": fyd,
        "R_concreto_kN": R_concreto,
        "As_calc_m2": As_calc,
        "As_min_m2": As_min,
        "As_adot_cm2": As_cm2,
        "n_barras_area": n_barras_area,
        "n_barras_min_exec": n_barras_min_exec,
        "n_barras": n_barras,
        "As_forn_cm2": As_forn,
        "tensao_media_MPa": tensao_media,
        "ok_aco": As_forn >= As_cm2 - 1e-6,
        "precisa_armadura_tensao": tensao_media >= 5.0,
    }


def dimensionar_tracao(
    Ntk_kN: float,
    fck: float,
    eta_b: float,
    Es: float,
    omega: float,
    phi_fiss_mm: float,
    diam_barra_mm: float,
    n_barras_min_exec: int = 5,
) -> dict:
    if fck <= 20:
        ftk = fck / 10.0
    else:
        ftk = 0.06 * fck + 0.7

    denom = 2.0 * eta_b - 0.75
    if denom <= 0 or phi_fiss_mm <= 0:
        sigma_s = 0.0
    else:
        sigma_s = math.sqrt(omega * denom * Es * ftk / (3.0 * phi_fiss_mm))

    As_nec_cm2 = (Ntk_kN * 10.0) / sigma_s if sigma_s > 0 else 0.0
    area_barra = math.pi * (diam_barra_mm / 10.0) ** 2 / 4.0
    n_barras_area = math.ceil(As_nec_cm2 / area_barra) if area_barra > 0 else 0
    n_barras = max(n_barras_area, n_barras_min_exec) if Ntk_kN > 0 else 0
    As_forn = n_barras * area_barra
    tensao_efet = (Ntk_kN * 10.0) / As_forn if As_forn > 0 else 0.0

    return {
        "ftk_MPa": ftk,
        "sigma_s_MPa": sigma_s,
        "As_nec_cm2": As_nec_cm2,
        "n_barras": n_barras,
        "As_forn_cm2": As_forn,
        "tensao_efet_MPa": tensao_efet,
        "ok_tensao": tensao_efet <= sigma_s + 1e-6 if (sigma_s > 0 and Ntk_kN > 0) else True,
        "ok_area": As_forn >= As_nec_cm2 - 1e-6,
    }


def calcular_detalhamento_executivo(
    diam_cm: float,
    fck: float,
    fyk: float,
    gs: float,
    gc: float,
    n_barras: int,
    diam_barra_mm: float,
    cob_mm: float,
    phi_estribo_mm: float,
    tipo_estribo: str,
    As_nec_cm2: float,
    As_forn_cm2: float,
    tem_tracao: bool = False,
) -> dict:
    """
    Calcula o detalhamento executivo da estaca (NBR 6118:2023 / NBR 6122:2022):
    - Cobrimento nominal e diâmetro do núcleo da gaiola
    - Espaçamento livre entre barras longitudinais
    - Estribos / helicoidal (diâmetro mínimo, espaçamento máximo e comprimento total)
    - Comprimento de ancoragem no bloco de coroamento (lb e lb,nec)
    """
    fyd = fyk / gs  # MPa
    fctm = 0.3 * (fck ** (2.0 / 3.0)) if fck <= 50 else 2.12 * math.log(1.0 + 0.11 * fck)
    fctk_inf = 0.7 * fctm
    fctd = fctk_inf / gc  # MPa

    # 1. Geometria da seção e espaçamento entre barras
    diam_mm = diam_cm * 10.0
    diam_eixo_estribo_mm = diam_mm - 2.0 * cob_mm - phi_estribo_mm
    diam_circ_barras_mm = diam_mm - 2.0 * cob_mm - 2.0 * phi_estribo_mm - diam_barra_mm

    perim_barras_mm = math.pi * max(diam_circ_barras_mm, 50.0)
    espac_centro_mm = perim_barras_mm / n_barras if n_barras > 0 else 0.0
    espac_livre_mm = espac_centro_mm - diam_barra_mm
    ok_espacamento = espac_livre_mm >= 30.0

    # 2. Estribos / Helicoidal (NBR 6118 item 18.4.3 / NBR 6122)
    phi_est_min = max(5.0, math.ceil(diam_barra_mm / 4.0))
    ok_phi_estribo = phi_estribo_mm >= phi_est_min

    s_max_mm = min(200.0, diam_mm, 12.0 * diam_barra_mm)
    s_topo_mm = min(150.0, s_max_mm * 0.75)
    comp_volta_m = (math.pi * max(diam_eixo_estribo_mm, 100.0) + 150.0) / 1000.0

    # 3. Ancoragem no Bloco de Coroamento (NBR 6118 item 9.4.2)
    eta1 = 2.25
    eta2 = 1.0
    eta3 = 1.0 if diam_barra_mm <= 32.0 else (132.0 - diam_barra_mm) / 100.0
    fbd = eta1 * eta2 * eta3 * fctd  # MPa

    lb_mm = (diam_barra_mm / 4.0) * (fyd / fbd) if fbd > 0 else 40.0 * diam_barra_mm
    relacao_aco = min(1.0, As_nec_cm2 / As_forn_cm2) if As_forn_cm2 > 0 else 1.0
    lb_min_mm = max(0.3 * lb_mm, 10.0 * diam_barra_mm, 100.0)
    lb_nec_mm = max(1.0 * lb_mm * relacao_aco, lb_min_mm)
    lb_exec_cm = math.ceil((lb_nec_mm / 10.0) / 5.0) * 5

    return {
        "cob_mm": cob_mm,
        "diam_nucleo_cm": round(diam_eixo_estribo_mm / 10.0, 1),
        "espac_livre_mm": round(espac_livre_mm, 1),
        "ok_espacamento": ok_espacamento,
        "phi_estribo_mm": phi_estribo_mm,
        "phi_est_min": phi_est_min,
        "ok_phi_estribo": ok_phi_estribo,
        "tipo_estribo": tipo_estribo,
        "s_max_cm": round(s_max_mm / 10.0, 1),
        "s_topo_cm": round(s_topo_mm / 10.0, 1),
        "comp_volta_m": round(comp_volta_m, 2),
        "fbd_MPa": round(fbd, 2),
        "lb_cm": round(lb_mm / 10.0, 1),
        "lb_nec_cm": round(lb_nec_mm / 10.0, 1),
        "lb_exec_cm": lb_exec_cm,
        "observacao_ancoragem": (
            "Espera reta vertical no bloco de coroamento (respeitar altura útil do bloco ≥ lb,exec + 5 cm)."
            if not tem_tracao
            else "Estaca tracionada: usar espera reta com lb,nec integral (α1=1,0) ou dobra/gancho no topo do bloco."
        ),
    }


def gerar_tabela_tensao_metro_a_metro(
    df_cap: pd.DataFrame,
    N_por_estaca: float,
    diam_m: float,
    fck: float,
    fyk: float,
    gf: float,
    gc: float,
    gs: float,
    Es: float,
    h_cm: float,
    diam_barra_mm: float,
    taxa_min_exec: float = 0.005,
    n_barras_min_exec: int = 5,
    L_min_exec_cliente: float = 9.0,
) -> tuple[pd.DataFrame, dict]:
    """
    Calcula metro a metro a carga residual N(z), a tensão média σ(z) e a armadura
    necessária em cada profundidade, identificando o metro exato onde σ(z) < 5 MPa.
    """
    Ac = math.pi * (diam_m ** 2) / 4.0
    fcd = fck / gc
    fyd = min(fyk / gs, 0.002 * Es)
    amp = max(1.10, 1.0 + 6.0 / h_cm)
    R_concreto = 0.85 * Ac * fcd * 1000.0
    As_min_cm2 = taxa_min_exec * Ac * 10000.0
    area_barra_cm2 = math.pi * (diam_barra_mm / 10.0) ** 2 / 4.0

    linhas = []
    L_crit_5mpa = None

    for _, row in df_cap.iterrows():
        prof = float(row["Prof (m)"])
        rl_dc = float(row.get("RL_DC (kN)", 0.0))
        rl_av = float(row.get("RL_AV (kN)", 0.0))
        # Usa o menor atrito lateral acumulado (abordagem conservadora)
        rl_util = min(rl_dc, rl_av) if rl_av > 0 else rl_dc

        N_res = max(0.0, N_por_estaca - rl_util)
        tensao_mpa = (N_res / Ac) / 1000.0 if Ac > 0 else 0.0

        # Dimensionamento estrutural na profundidade z
        Nd_amp_z = gf * N_res * amp
        As_calc_z_cm2 = max(0.0, (Nd_amp_z - R_concreto) / (fyd * 1000.0)) * 10000.0
        As_adot_z_cm2 = max(As_calc_z_cm2, As_min_cm2) if tensao_mpa >= 5.0 else As_min_cm2
        n_barras_z = max(math.ceil(As_adot_z_cm2 / area_barra_cm2), n_barras_min_exec) if area_barra_cm2 > 0 else n_barras_min_exec

        atende_5mpa = tensao_mpa < 5.0
        if atende_5mpa and L_crit_5mpa is None and prof > 0:
            L_crit_5mpa = prof

        linhas.append({
            "Prof (m)": prof,
            "Solo": row["Solo"],
            "SPT": int(row["SPT"]),
            "Atrito Acum. RL (kN)": round(rl_util, 1),
            "Carga Residual N(z) (kN)": round(N_res, 1),
            "Tensão σ(z) (MPa)": round(tensao_mpa, 2),
            "Critério 5 MPa": "✅ < 5 MPa (Dispensável por tensão)" if atende_5mpa else "⚠️ ≥ 5 MPa (Exige armadura)",
            "As Calc. Cota (cm²)": round(As_calc_z_cm2, 2),
            "As Adotada (cm²)": round(As_adot_z_cm2, 2),
            "Armadura na Cota": f"{n_barras_z} φ {diam_barra_mm:.1f} mm",
        })

    df_metro = pd.DataFrame(linhas)
    L_total = float(df_cap["Prof (m)"].max()) if not df_cap.empty else 10.0
    if L_crit_5mpa is None:
        L_crit_5mpa = L_total

    L_min_aplicado = min(L_min_exec_cliente, L_total)
    L_adotado = min(L_total, max(L_crit_5mpa, L_min_aplicado))

    resumo_info = {
        "L_armado_calc_m": round(L_crit_5mpa, 2),
        "L_min_exec_m": round(L_min_aplicado, 2),
        "L_adotado_m": round(L_adotado, 2),
        "L_total_m": L_total,
        "tensao_topo_MPa": round((N_por_estaca / Ac) / 1000.0, 2) if Ac > 0 else 0.0,
        "armar_todo": L_adotado >= L_total - 0.1,
    }
    return df_metro, resumo_info


def avaliar_compatibilidade_executiva(tipo_estaca: str, L_armado: float, nivel_agua: float) -> dict:
    """Analisa a viabilidade construtiva cruzando tipo de estaca, profundidade do NA e comprimento da gaiola."""
    abaixo_na = L_armado > nivel_agua
    gaiola_longa = L_armado > 6.0

    if tipo_estaca == "Hélice contínua":
        if gaiola_longa and abaixo_na:
            return {
                "status": "erro",
                "titulo": "⚠️ Gargalo Executivo Crítico (Hélice Contínua + Gaiola > 6 m + NA ≤ 3 m)",
                "texto": (
                    f"Na Hélice Contínua, a armadura é cravada após a concretagem. Para gaiolas de **{L_armado:.1f} m** "
                    f"(atravessando o lençol freático em **{nivel_agua:.1f} m**), há alto risco de flambagem da gaiola, "
                    "empenamento ou travamento antes de atingir a cota de projeto."
                ),
                "solucao": (
                    "**Solução Recomendada:** Migrar esta estaca para **Estaca Raiz** (revestimento metálico provisório "
                    "contém o NA e a armadura é posicionada antes da injeção), **Escavada com Lama Bentonítica** "
                    "(fluido estabiliza as paredes abaixo do NA) ou **Pré-moldada Cravada** (já vem armada de fábrica)."
                ),
            }
        elif gaiola_longa:
            return {
                "status": "aviso",
                "titulo": "⚠️ Atenção Executiva na Cravação da Armadura (Hélice Contínua)",
                "texto": f"Gaiola de {L_armado:.1f} m exige rigor no abatimento do concreto (slump 22 ± 2 cm) e içamento com balancim rígido.",
                "solucao": "Avalie Estaca Raiz ou Pré-moldada caso o solo apresente camadas muito resistentes.",
            }

    if tipo_estaca in ["Escavada pequeno diâmetro", "Escavada grande diâmetro", "Strauss"] and abaixo_na:
        return {
            "status": "erro",
            "titulo": f"🚫 Incompatibilidade com Nível d'Água ({nivel_agua:.1f} m)",
            "texto": (
                f"Estacas escavadas a seco ou Strauss não podem ser executadas abaixo do nível d'água ({nivel_agua:.1f} m) "
                "devido ao desmoronamento das paredes do furo e lavagem do concreto."
            ),
            "solucao": "**Solução Recomendada:** Substituir por **Estaca Raiz**, **Escavada com Lama Bentonítica** ou **Pré-moldada Cravada**.",
        }

    if tipo_estaca in ["Raiz", "Escavada com lama bentonítica", "Pré-moldada cravada", "Pré-moldada prensada", "Metálica"]:
        return {
            "status": "ok",
            "titulo": f"✅ Solução Compatível com NA ({nivel_agua:.1f} m) e Armadura de {L_armado:.1f} m",
            "texto": (
                f"O método **{tipo_estaca}** resolve o gargalo executivo: garante estabilidade contra o lençol freático "
                f"a partir de {nivel_agua:.1f} m e assegura o posicionamento íntegro da armadura de {L_armado:.1f} m."
            ),
            "solucao": "Manter controle rigoroso de verticalidade, cobrimento (espaçadores) e integridade do fuste.",
        }

    return {
        "status": "ok",
        "titulo": "ℹ️ Verificar Procedimento Executivo",
        "texto": f"Estaca **{tipo_estaca}** com armadura de {L_armado:.1f} m e NA a {nivel_agua:.1f} m.",
        "solucao": "Garantir espaçadores a cada 2,0 m para manter o cobrimento nominal.",
    }


# ─────────────────────────────────────────────
# INTERFACE PRINCIPAL
# ─────────────────────────────────────────────

def main():
    st.title("🏗️ Cálculo de Fundações — Estacas & Detalhamento Executivo")
    st.caption(
        "Capacidade geotécnica (Décourt-Quaresma + Aoki-Velloso) · "
        "Dimensionamento estrutural (Alonso 2019 / NBR 6118 / NBR 6122) · "
        "Verificação metro a metro (≥ 5 MPa), detalhamento de armadura e análise executiva com NA"
    )

    # ——— Sidebar global ———
    with st.sidebar:
        st.header("⚙️ Parâmetros Gerais")
        tipo_estaca = st.selectbox(
            "Tipo de estaca",
            LISTA_ESTACAS,
            index=LISTA_ESTACAS.index("Hélice contínua"),
        )
        diam_cm = st.number_input("Diâmetro da estaca (cm)", min_value=20.0, max_value=150.0, value=50.0, step=5.0)
        diam_m = diam_cm / 100.0
        nivel_agua = st.number_input(
            "Nível d'água — NA (m)",
            min_value=0.0,
            max_value=50.0,
            value=3.0,
            step=0.5,
            help="Profundidade do lençol freático. Interfere diretamente no método construtivo.",
        )
        fck = st.number_input("fck do concreto (MPa)", min_value=15.0, max_value=50.0, value=25.0, step=1.0)
        fs = st.number_input("Coeficiente de segurança geotécnico (FS)", min_value=2.0, max_value=4.0, value=3.0, step=0.1)

        coef = COEF_ESTRUTURAIS.get(
            tipo_estaca,
            {"gf": 1.4, "gs": 1.15, "gc": 1.8, "cob_mm": 50, "taxa_min": 0.005, "n_min": 5, "phi_min": 10.0},
        )
        st.markdown("---")
        st.subheader("Coeficientes Estruturais")
        gf = st.number_input("γf (majoração de carga)", value=float(coef["gf"]), step=0.05, format="%.2f")
        gc = st.number_input("γc (concreto)", value=float(coef["gc"]), step=0.05, format="%.2f")
        gs = st.number_input("γs (aço)", value=float(coef["gs"]), step=0.05, format="%.2f")
        fyk = st.number_input("fyk do aço (MPa)", value=500.0, step=10.0)
        Es = st.number_input("Es (MPa)", value=210000.0, step=1000.0)

        st.markdown("---")
        st.info(
            f"**F1** = {FATORES_AV[tipo_estaca]['F1']}  ·  "
            f"**F2** = {FATORES_AV[tipo_estaca]['F2']}\n\n"
            f"**α (DC)** ≈ {ALFA_DC.get(tipo_estaca, 0.3)}  ·  "
            f"**β (DC)** ≈ {BETA_DC.get(tipo_estaca, 1.0)}\n\n"
            f"**Nível d'água (NA):** {nivel_agua:.1f} m"
        )

    # ——— Abas principais ———
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1️⃣ Solo (SPT)",
        "2️⃣ Pilares e Cargas",
        "3️⃣ Capacidade Geotécnica",
        "4️⃣ Dimensionamento & Detalhamento",
        "5️⃣ Armadura Metro a Metro, NA e Exportação",
    ])

    default_spt = pd.DataFrame({
        "Prof (m)": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "SPT": [6, 8, 12, 14, 18, 20, 24, 28, 45, 35],
        "Solo": [
            "Argila siltosa", "Argila siltosa", "Argila siltosa",
            "Silte argiloso", "Silte argiloso", "Silte argiloso", "Silte argiloso",
            "Silte arenoso", "Silte arenoso", "Silte arenoso",
        ],
    })

    # ═══════════════════════════════════════
    # TAB 1 — SPT
    # ═══════════════════════════════════════
    with tab1:
        st.subheader("Perfil de sondagem (SPT)")
        st.markdown("Preencha profundidade, índice SPT (N) e tipo de solo.")

        if "spt_data" not in st.session_state:
            st.session_state.spt_data = default_spt.copy()

        col_a, col_b = st.columns([3, 1])
        with col_b:
            if st.button("🔄 Restaurar exemplo", use_container_width=True):
                st.session_state.spt_data = default_spt.copy()
                st.rerun()
            n_linhas = st.number_input("Nº de camadas", min_value=3, max_value=40, value=len(st.session_state.spt_data))
            if n_linhas != len(st.session_state.spt_data):
                atual = st.session_state.spt_data
                if n_linhas > len(atual):
                    extra = pd.DataFrame({
                        "Prof (m)": list(range(int(atual["Prof (m)"].max()) + 1, int(atual["Prof (m)"].max()) + 1 + n_linhas - len(atual))),
                        "SPT": [10] * (n_linhas - len(atual)),
                        "Solo": ["Silte argiloso"] * (n_linhas - len(atual)),
                    })
                    st.session_state.spt_data = pd.concat([atual, extra], ignore_index=True)
                else:
                    st.session_state.spt_data = atual.iloc[:n_linhas].copy()
                st.rerun()

        edited = st.data_editor(
            st.session_state.spt_data,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "Prof (m)": st.column_config.NumberColumn("Prof (m)", min_value=0.0, step=1.0, format="%.1f"),
                "SPT": st.column_config.NumberColumn("SPT (N)", min_value=0, max_value=60, step=1),
                "Solo": st.column_config.SelectboxColumn("Solo", options=LISTA_SOLOS, required=True),
            },
            key="editor_spt",
        )
        st.session_state.spt_data = edited

        st.download_button(
            "⬇️ Baixar Tabela SPT (CSV)",
            data=edited.to_csv(index=False).encode("utf-8"),
            file_name="perfil_spt.csv",
            mime="text/csv",
            key="dl_spt_csv",
        )

        if not edited.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=edited["SPT"], y=edited["Prof (m)"],
                mode="lines+markers", name="SPT (N)",
                line=dict(color="#1f77b4", width=2.5),
                marker=dict(size=8),
            ))
            fig.add_hline(
                y=nivel_agua,
                line_dash="dash",
                line_color="#00a8e8",
                annotation_text=f"💧 Nível d'água (NA = {nivel_agua:.1f} m)",
                annotation_position="top right",
            )
            fig.update_layout(
                title="Perfil SPT e Nível d'Água",
                xaxis_title="N (SPT)",
                yaxis_title="Profundidade (m)",
                yaxis=dict(autorange="reversed"),
                height=420,
                margin=dict(l=40, r=20, t=50, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)
            render_download_chart(fig, "grafico_perfil_spt", "chart_spt")

    # ═══════════════════════════════════════
    # TAB 2 — PILARES
    # ═══════════════════════════════════════
    with tab2:
        st.subheader("Pilares e áreas de influência")
        pm = st.number_input("Pressão média pm (kN/m²)", min_value=10.0, max_value=500.0, value=100.0, step=5.0)

        default_pilares = pd.DataFrame({
            "Pilar": ["P1 e P10", "P2 e P11", "P3 e P12", "P4 e P7", "P5 e P8", "P6 e P9"],
            "Ai (m²)": [3.97, 13.0, 4.63, 13.23, 20.0, 18.9],
            "Carga adicional (kN)": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        })

        if "pilares_data" not in st.session_state:
            st.session_state.pilares_data = default_pilares.copy()

        col_p1, col_p2 = st.columns([3, 1])
        with col_p2:
            if st.button("🔄 Restaurar pilares exemplo", use_container_width=True):
                st.session_state.pilares_data = default_pilares.copy()
                st.rerun()

        edited_p = st.data_editor(
            st.session_state.pilares_data,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "Pilar": st.column_config.TextColumn("Pilar / Grupo"),
                "Ai (m²)": st.column_config.NumberColumn("Área influência (m²)", min_value=0.1, step=0.1, format="%.2f"),
                "Carga adicional (kN)": st.column_config.NumberColumn("Carga adicional (kN)", min_value=0.0, step=10.0, format="%.0f"),
            },
            key="editor_pilares",
        )
        st.session_state.pilares_data = edited_p

        Qadm_ref = st.session_state.get("Qadm_ref", 590.0)

        df_p = edited_p.copy()
        df_p["Nk (kN)"] = df_p["Ai (m²)"] * pm + df_p["Carga adicional (kN)"]
        df_p["n° Estacas"] = np.ceil(df_p["Nk (kN)"] / Qadm_ref).astype(int)
        df_p["Carga por estaca (kN)"] = df_p["Nk (kN)"] / df_p["n° Estacas"]

        st.markdown("#### Resultado das cargas")
        st.dataframe(
            df_p.style.format({
                "Ai (m²)": "{:.2f}",
                "Carga adicional (kN)": "{:.0f}",
                "Nk (kN)": "{:.0f}",
                "Carga por estaca (kN)": "{:.1f}",
            }),
            use_container_width=True,
        )

        st.download_button(
            "⬇️ Baixar Tabela de Pilares e Cargas (CSV)",
            data=df_p.to_csv(index=False).encode("utf-8"),
            file_name="pilares_cargas.csv",
            mime="text/csv",
            key="dl_pilares_csv",
        )

        max_carga_estaca = float(df_p["Carga por estaca (kN)"].max()) if not df_p.empty else 0.0
        st.metric("Maior carga por estaca", f"{max_carga_estaca:.1f} kN")
        st.session_state["max_carga_estaca"] = max_carga_estaca
        st.session_state["df_pilares"] = df_p

    # ═══════════════════════════════════════
    # TAB 3 — CAPACIDADE GEOTÉCNICA
    # ═══════════════════════════════════════
    with tab3:
        st.subheader("Capacidade de carga da estaca")
        df_spt = st.session_state.get("spt_data", default_spt)
        if df_spt.empty or df_spt["SPT"].sum() == 0:
            st.warning("Preencha o perfil SPT na aba 1.")
        else:
            df_cap = calcular_capacidade(df_spt, diam_cm, tipo_estaca, fs, fck)
            st.session_state["df_cap"] = df_cap

            valid = df_cap[df_cap["SPT"] > 0]
            if not valid.empty:
                Qadm_final = float(valid.iloc[-1]["Q_calc (kN)"])
                st.session_state["Qadm_ref"] = Qadm_final
            else:
                Qadm_final = 0.0

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Qadm adotada (ponta)", f"{Qadm_final:.1f} kN")
            c2.metric("Qadm Décourt-Quaresma", f"{valid.iloc[-1]['Qadm_DC (kN)']:.1f} kN" if not valid.empty else "—")
            c3.metric("Qadm Aoki-Velloso", f"{valid.iloc[-1]['Qadm_AV (kN)']:.1f} kN" if not valid.empty else "—")
            c4.metric("Resistência estrutural (aprox.)", f"{valid.iloc[-1]['R_estaca (kN)']:.0f} kN" if not valid.empty else "—")

            st.dataframe(
                df_cap.style.format({
                    "Rp_DC (kN)": "{:.1f}", "RL_DC (kN)": "{:.1f}",
                    "Qtot_DC (kN)": "{:.1f}", "Qadm_DC (kN)": "{:.1f}",
                    "Rp_AV (kN)": "{:.1f}", "RL_AV (kN)": "{:.1f}",
                    "Qtot_AV (kN)": "{:.1f}", "Qadm_AV (kN)": "{:.1f}",
                    "Q_calc (kN)": "{:.1f}", "R_estaca (kN)": "{:.0f}",
                }).background_gradient(subset=["Q_calc (kN)"], cmap="YlGn"),
                use_container_width=True,
                height=380,
            )

            st.download_button(
                "⬇️ Baixar Tabela Capacidade Geotécnica (CSV)",
                data=df_cap.to_csv(index=False).encode("utf-8"),
                file_name=f"capacidade_geotecnica_{tipo_estaca.lower().replace(' ', '_')}.csv",
                mime="text/csv",
                key="dl_cap_csv",
            )

            fig2 = make_subplots(specs=[[{"secondary_y": False}]])
            fig2.add_trace(go.Scatter(
                x=df_cap["Qadm_DC (kN)"], y=df_cap["Prof (m)"],
                name="Qadm Décourt-Quaresma", line=dict(color="#e74c3c", width=2),
            ))
            fig2.add_trace(go.Scatter(
                x=df_cap["Qadm_AV (kN)"], y=df_cap["Prof (m)"],
                name="Qadm Aoki-Velloso", line=dict(color="#3498db", width=2),
            ))
            fig2.add_trace(go.Scatter(
                x=df_cap["Q_calc (kN)"], y=df_cap["Prof (m)"],
                name="Q_calc (mínimo adotado)", line=dict(color="#27ae60", width=3.5),
            ))
            fig2.add_hline(
                y=nivel_agua,
                line_dash="dash",
                line_color="#00a8e8",
                annotation_text=f"💧 NA ({nivel_agua:.1f} m)",
                annotation_position="bottom right",
            )
            fig2.update_layout(
                title=f"Capacidade Admissível × Profundidade — {tipo_estaca} (Ø {diam_cm:.0f} cm)",
                xaxis_title="Qadm (kN)",
                yaxis_title="Profundidade (m)",
                yaxis=dict(autorange="reversed"),
                height=460,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig2, use_container_width=True)
            render_download_chart(fig2, "grafico_capacidade_geotecnica", "chart_cap")

    # ═══════════════════════════════════════
    # TAB 4 — DIMENSIONAMENTO & DETALHAMENTO
    # ═══════════════════════════════════════
    with tab4:
        st.subheader("Dimensionamento estrutural e detalhamento executivo (NBR 6118 / NBR 6122)")

        col_e1, col_e2 = st.columns(2)

        with col_e1:
            st.markdown("#### 1. Compressão Axial e Armadura Mínima Executiva")
            N_comp = st.number_input(
                "Carga característica de compressão N (kN) — por estaca",
                min_value=0.0,
                value=float(st.session_state.get("max_carga_estaca", 500.0)),
                step=10.0,
            )
            h_cm = st.number_input("Menor dimensão h (cm) — para amplificação", value=diam_cm, step=1.0)
            diam_barra = st.selectbox(
                "Bitola comercial longitudinal φl (mm)",
                options=[8.0, 10.0, 12.5, 16.0, 20.0, 25.0],
                index=3,
            )
            taxa_min_pct = st.number_input(
                "Taxa mínima executiva de armadura (%)",
                min_value=0.40,
                max_value=2.00,
                value=float(coef.get("taxa_min", 0.005) * 100.0),
                step=0.05,
                help="NBR 6122 / Alonso: geralmente 0,5% de Ac (ou 0,4% em pré-moldadas).",
            )
            n_min_exec = st.number_input(
                "Número mínimo executivo de barras longitudinais",
                min_value=4,
                max_value=12,
                value=int(coef.get("n_min", 5)),
                step=1,
                help="Mínimo construtivo para garantir estabilidade da gaiola (≥ 5 ou 6 barras).",
            )

            res_c = dimensionar_compressao(
                N_comp, diam_m, fck, fyk, gf, gc, gs, Es, h_cm, diam_barra,
                taxa_min_exec=taxa_min_pct / 100.0,
                n_barras_min_exec=int(n_min_exec),
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Área Ac", f"{res_c['Ac_m2']*1e4:.1f} cm²")
            m2.metric("Tensão média N/Ac", f"{res_c['tensao_media_MPa']:.2f} MPa")
            m3.metric("Amplificação (1+6/h)", f"{res_c['amp']:.3f}")

            st.write(f"- Nd = {res_c['Nd_kN']:.1f} kN  →  Nd amplificada = **{res_c['Nd_amp_kN']:.1f} kN**")
            st.write(f"- Parcela do concreto (0,85·Ac·fcd) = **{res_c['R_concreto_kN']:.1f} kN**")
            st.write(f"- As calculada = {res_c['As_calc_m2']*1e4:.2f} cm²  |  As mínima ({taxa_min_pct:.2f}%) = {res_c['As_min_m2']*1e4:.2f} cm²")
            st.write(
                f"- **As adotada = {res_c['As_adot_cm2']:.2f} cm² → {res_c['n_barras']} φ {diam_barra:.1f} mm** "
                f"(fornecida {res_c['As_forn_cm2']:.2f} cm²)"
            )

            if res_c["tensao_media_MPa"] < 5.0:
                st.info("ℹ️ Tensão média < 5 MPa: governa a **armadura mínima executiva** e de ligação com o bloco.")
            else:
                st.warning(
                    "⚠️ Tensão média ≥ 5 MPa: armadura exigida também pela tensão de compressão. "
                    "Veja na **Aba 5** a tabela metro a metro mostrando até qual profundidade ela permanece ≥ 5 MPa."
                )

        with col_e2:
            st.markdown("#### 2. Tração Axial + Fissuração")
            Ntk = st.number_input("Carga característica de tração Ntk (kN)", min_value=0.0, value=180.0, step=10.0)
            eta_b = st.number_input("ηb (aderência)", value=1.5, min_value=1.0, max_value=1.8, step=0.1)
            omega = st.selectbox(
                "ω (critério de fissuração)",
                options=[1, 2, 3],
                index=0,
                help="1: fissuras ≤ 0,1 mm (meio agressivo / NA); 2: ≤ 0,2 mm; 3: ≤ 0,3 mm",
            )
            phi_fiss = st.number_input("φ para fissuração (mm)", value=10.0, step=1.0)

            res_t = dimensionar_tracao(
                Ntk, fck, eta_b, Es, float(omega), phi_fiss, diam_barra,
                n_barras_min_exec=int(n_min_exec),
            )

            t1, t2 = st.columns(2)
            t1.metric("ftk", f"{res_t['ftk_MPa']:.2f} MPa")
            t2.metric("σs limite", f"{res_t['sigma_s_MPa']:.1f} MPa")

            st.write(f"- As necessária (tração) = **{res_t['As_nec_cm2']:.2f} cm²** → **{res_t['n_barras']} φ {diam_barra:.1f} mm**")
            st.write(f"- As fornecida = {res_t['As_forn_cm2']:.2f} cm²  |  Tensão efetiva = {res_t['tensao_efet_MPa']:.1f} MPa")

            if res_t["ok_tensao"] and res_t["ok_area"]:
                st.success("✅ Tração e fissuração OK")
            else:
                st.error("❌ Aumentar armadura ou reduzir diâmetro das barras para fissuração")

        # ─── SEÇÃO DE DETALHAMENTO EXECUTIVO ───
        st.markdown("---")
        st.subheader("3. Detalhamento Executivo (Cobrimento, Estribos e Ancoragem)")

        n_final = max(res_c["n_barras"], res_t["n_barras"])
        As_nec_max = max(res_c["As_adot_cm2"], res_t["As_nec_cm2"])
        As_forn_max = n_final * (math.pi * (diam_barra / 10.0) ** 2 / 4.0)

        col_det1, col_det2, col_det3 = st.columns(3)
        with col_det1:
            cob_mm = st.number_input(
                "Cobrimento nominal c_nom (mm)",
                min_value=25.0,
                max_value=80.0,
                value=float(coef.get("cob_mm", 50)),
                step=5.0,
                help="NBR 6122: ≥ 40 a 50 mm em estacas moldadas in loco em contato com solo/água.",
            )
        with col_det2:
            phi_est = st.selectbox(
                "Bitola do estribo / helicoidal φt (mm)",
                options=[5.0, 6.3, 8.0, 10.0],
                index=1,
            )
        with col_det3:
            tipo_estribo = st.selectbox(
                "Arranjo transversal",
                options=["Estribo helicoidal contínuo (espiral)", "Estribos circulares individuais"],
                index=0,
            )

        det = calcular_detalhamento_executivo(
            diam_cm=diam_cm,
            fck=fck,
            fyk=fyk,
            gs=gs,
            gc=gc,
            n_barras=n_final,
            diam_barra_mm=diam_barra,
            cob_mm=cob_mm,
            phi_estribo_mm=phi_est,
            tipo_estribo=tipo_estribo,
            As_nec_cm2=As_nec_max,
            As_forn_cm2=As_forn_max,
            tem_tracao=(Ntk > 0),
        )

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Armadura Longitudinal", f"{n_final} φ {diam_barra:.1f} mm")
        d2.metric("Cobrimento / Núcleo", f"{det['cob_mm']:.0f} mm / Ø {det['diam_nucleo_cm']:.1f} cm")
        d3.metric("Estribos / Espaçamento", f"φ {det['phi_estribo_mm']:.1f} c/ {det['s_max_cm']:.0f} cm")
        d4.metric("Ancoragem no Bloco (lb,exec)", f"{det['lb_exec_cm']} cm")

        col_info1, col_info2 = st.columns(2)
        with col_info1:
            st.markdown(
                f"""
                **Especificações da Gaiola e Estribos:**
                - **Arranjo transversal:** {det['tipo_estribo']} com **φ {det['phi_estribo_mm']:.1f} mm** (mínimo normativo: φ {det['phi_est_min']:.1f} mm)
                - **Espaçamento no fuste:** máximo **c/ {det['s_max_cm']:.0f} cm**
                - **Adensamento no topo (1,5 m iniciais):** **c/ {det['s_topo_cm']:.0f} cm** (região de transferência para o bloco)
                - **Comprimento por volta / estribo:** ~{det['comp_volta_m']:.2f} m (incluindo transpasse/gancho)
                - **Espaçamento livre entre barras longitudinais:** **{det['espac_livre_mm']:.1f} mm**
                """
            )
            if det["ok_espacamento"]:
                st.success("✅ Espaçamento livre entre barras ≥ 30 mm (permite passagem adequada do concreto/tremonha).")
            else:
                st.warning("⚠️ Espaçamento livre < 30 mm. Considere aumentar a bitola e reduzir o número de barras.")

        with col_info2:
            st.markdown(
                f"""
                **Ancoragem e Espera no Bloco de Coroamento (NBR 6118):**
                - **Resistência de aderência ($f_{{bd}}$):** {det['fbd_MPa']:.2f} MPa (CA-50 nervurado, boa aderência)
                - **Comprimento básico ($l_b$):** {det['lb_cm']:.1f} cm
                - **Comprimento necessário ($l_{{b,\text{{nec}}}}$):** {det['lb_nec_cm']:.1f} cm
                - **Comprimento de espera adotado ($l_{{b,\text{{exec}}}}$):** **{det['lb_exec_cm']} cm** acima da cota de arrasamento
                - **Nota:** {det['observacao_ancoragem']}
                """
            )

        st.session_state["res_comp"] = res_c
        st.session_state["res_trac"] = res_t
        st.session_state["det_exec"] = det
        st.session_state["n_barras_final"] = n_final
        st.session_state["diam_barra"] = diam_barra
        st.session_state["N_comp"] = N_comp
        st.session_state["Ntk"] = Ntk
        st.session_state["h_cm"] = h_cm
        st.session_state["taxa_min_exec"] = taxa_min_pct / 100.0
        st.session_state["n_min_exec"] = int(n_min_exec)

    # ═══════════════════════════════════════
    # TAB 5 — ARMADURA METRO A METRO, NA E EXPORTAÇÃO
    # ═══════════════════════════════════════
    with tab5:
        st.subheader("Dimensionamento Metro a Metro (≥ 5 MPa), Exigência 9,0 m e Solução Executiva")

        col_L1, col_L2 = st.columns(2)
        with col_L1:
            L_total = st.number_input(
                "Comprimento total da estaca (m)",
                min_value=3.0,
                max_value=50.0,
                value=float(st.session_state.get("spt_data", default_spt)["Prof (m)"].max() if not st.session_state.get("spt_data", default_spt).empty else 10.0),
                step=0.5,
            )
        with col_L2:
            L_min_cliente = st.number_input(
                "Comprimento mínimo executivo de armadura exigido pelo cliente (m)",
                min_value=2.0,
                max_value=50.0,
                value=9.0,
                step=0.5,
                help="Cliente solicitou que ao menos uma estaca tenha armadura mínima de 9,0 m (em vez de 4,0 m).",
            )

        N_ref = st.session_state.get("N_comp", 500.0)
        df_cap = st.session_state.get("df_cap", None)

        if df_cap is None or df_cap.empty:
            st.warning("Calcule primeiro a capacidade geotécnica na aba 3.")
        else:
            df_metro, info_arm = gerar_tabela_tensao_metro_a_metro(
                df_cap=df_cap,
                N_por_estaca=N_ref,
                diam_m=diam_m,
                fck=fck,
                fyk=fyk,
                gf=gf,
                gc=gc,
                gs=gs,
                Es=Es,
                h_cm=st.session_state.get("h_cm", diam_cm),
                diam_barra_mm=st.session_state.get("diam_barra", 16.0),
                taxa_min_exec=st.session_state.get("taxa_min_exec", 0.005),
                n_barras_min_exec=st.session_state.get("n_min_exec", 5),
                L_min_exec_cliente=L_min_cliente,
            )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Tensão no topo", f"{info_arm['tensao_topo_MPa']:.2f} MPa")
            c2.metric("Metro que atinge < 5 MPa", f"{info_arm['L_armado_calc_m']:.1f} m")
            c3.metric("L mínimo cliente/executivo", f"{info_arm['L_min_exec_m']:.1f} m")
            c4.metric("L armado adotado", f"{info_arm['L_adotado_m']:.1f} m")

            # ─── TABELA E GRÁFICO METRO A METRO ───
            st.markdown("#### 📐 Verificação Metro a Metro da Tensão (Critério ≥ 5 MPa)")
            st.dataframe(
                df_metro.style.format({
                    "Prof (m)": "{:.1f}",
                    "Atrito Acum. RL (kN)": "{:.1f}",
                    "Carga Residual N(z) (kN)": "{:.1f}",
                    "Tensão σ(z) (MPa)": "{:.2f}",
                    "As Calc. Cota (cm²)": "{:.2f}",
                    "As Adotada (cm²)": "{:.2f}",
                }),
                use_container_width=True,
            )

            st.download_button(
                "⬇️ Baixar Dimensionamento Metro a Metro (CSV)",
                data=df_metro.to_csv(index=False).encode("utf-8"),
                file_name="tensao_armadura_metro_a_metro.csv",
                mime="text/csv",
                key="dl_metro_csv",
            )

            fig_tensao = go.Figure()
            fig_tensao.add_trace(go.Scatter(
                x=df_metro["Tensão σ(z) (MPa)"],
                y=df_metro["Prof (m)"],
                mode="lines+markers",
                name="Tensão Residual σ(z)",
                line=dict(color="#e67e22", width=3),
                marker=dict(size=8),
            ))
            fig_tensao.add_vline(
                x=5.0,
                line_dash="dash",
                line_color="#c0392b",
                annotation_text="Limite 5,0 MPa",
                annotation_position="top right",
            )
            fig_tensao.add_hline(
                y=info_arm["L_armado_calc_m"],
                line_dash="dot",
                line_color="#27ae60",
                annotation_text=f"Atende < 5 MPa a partir de {info_arm['L_armado_calc_m']:.1f} m",
                annotation_position="bottom right",
            )
            fig_tensao.update_layout(
                title="Dissipação da Tensão Axial σ(z) ao Longo da Estaca",
                xaxis_title="Tensão Residual σ(z) (MPa)",
                yaxis_title="Profundidade (m)",
                yaxis=dict(autorange="reversed"),
                height=420,
            )
            st.plotly_chart(fig_tensao, use_container_width=True)
            render_download_chart(fig_tensao, "grafico_tensao_metro_a_metro", "chart_tensao")

            # ─── DECISÃO DE COMPRIMENTO ARMADO ───
            st.markdown("---")
            opcao = st.radio(
                "Configuração de comprimento armado para esta estaca:",
                options=[
                    f"Adotar {info_arm['L_adotado_m']:.1f} m (maior entre critério 5 MPa [{info_arm['L_armado_calc_m']:.1f} m] e mínimo cliente [{L_min_cliente:.1f} m])",
                    "Armar em 100% do comprimento total (integral)",
                    "Informar comprimento personalizado",
                ],
                index=0,
            )

            if "personalizado" in opcao:
                L_user = st.number_input("Comprimento armado desejado (m)", min_value=1.0, max_value=L_total, value=info_arm["L_adotado_m"], step=0.5)
            elif "100%" in opcao:
                L_user = L_total
            else:
                L_user = info_arm["L_adotado_m"]

            # ─── DIAGNÓSTICO DE MÉTODO CONSTRUTIVO (NA + 9 m) ───
            st.markdown("---")
            st.subheader("💧 Análise do Gargalo Construtivo (NA a 3,0 m + Gaiola Longa)")
            diag = avaliar_compatibilidade_executiva(tipo_estaca, L_user, nivel_agua)

            if diag["status"] == "erro":
                st.error(f"**{diag['titulo']}**\n\n{diag['texto']}\n\n{diag['solucao']}")
            elif diag["status"] == "aviso":
                st.warning(f"**{diag['titulo']}**\n\n{diag['texto']}\n\n{diag['solucao']}")
            else:
                st.success(f"**{diag['titulo']}**\n\n{diag['texto']}\n\n{diag['solucao']}")

            st.markdown("#### Comparativo de Soluções para Estaca com Armadura Longa e NA a 3,0 m")
            estacas_comp = ["Hélice contínua", "Raiz", "Escavada com lama bentonítica", "Pré-moldada cravada"]
            rows_comp = []
            for est_c in estacas_comp:
                df_c_tmp = calcular_capacidade(st.session_state.get("spt_data", default_spt), diam_cm, est_c, fs, fck)
                q_tmp = float(df_c_tmp[df_c_tmp["SPT"] > 0].iloc[-1]["Q_calc (kN)"]) if not df_c_tmp.empty else 0.0
                viab = "⚠️ Risco flambagem/travamento gaiola > 6 m" if est_c == "Hélice contínua" else "✅ Viável com NA 3 m e gaiola longa"
                rows_comp.append({
                    "Tipo de Estaca": est_c,
                    "Diâmetro (cm)": diam_cm,
                    "Qadm Geotécnica (kN)": round(q_tmp, 1),
                    "F1 / F2 (AV)": f"{FATORES_AV[est_c]['F1']} / {FATORES_AV[est_c]['F2']}",
                    "α / β (DC)": f"{ALFA_DC[est_c]} / {BETA_DC[est_c]}",
                    "Viabilidade Executiva": viab,
                })
            df_comparativo = pd.DataFrame(rows_comp)
            st.dataframe(df_comparativo, use_container_width=True)

            # Gráfico Esquemático Longitudinal da Estaca
            det = st.session_state.get("det_exec", {
                "cob_mm": 50, "phi_estribo_mm": 6.3, "s_max_cm": 19.0,
                "s_topo_cm": 14.0, "lb_exec_cm": 65, "tipo_estribo": "Estribo helicoidal contínuo (espiral)"
            })
            n_b = st.session_state.get("n_barras_final", 5)
            d_b = st.session_state.get("diam_barra", 16.0)

            fig_esq = go.Figure()
            fig_esq.add_shape(
                type="rect", x0=-diam_m / 2, x1=diam_m / 2, y0=0, y1=L_total,
                fillcolor="rgba(180, 185, 190, 0.45)", line=dict(color="#4a4a4a", width=2),
            )
            cob_m = det["cob_mm"] / 1000.0
            x_arm = max(0.05, (diam_m / 2) - cob_m)
            lb_m = det["lb_exec_cm"] / 100.0
            fig_esq.add_shape(
                type="rect", x0=-x_arm, x1=x_arm, y0=-lb_m, y1=L_user,
                fillcolor="rgba(231, 76, 60, 0.15)", line=dict(color="#c0392b", width=2.5, dash="dot"),
            )
            for xb in [-x_arm, 0, x_arm]:
                fig_esq.add_trace(go.Scatter(
                    x=[xb, xb], y=[-lb_m, L_user],
                    mode="lines", line=dict(color="#c0392b", width=3),
                    name="Armadura Longitudinal" if xb == -x_arm else "",
                    showlegend=(xb == -x_arm),
                ))
            fig_esq.add_hline(
                y=nivel_agua, line_dash="dash", line_color="#0077b6", line_width=2.5,
                annotation_text=f"💧 Nível d'Água (NA = {nivel_agua:.1f} m)",
                annotation_position="top right",
            )
            fig_esq.add_hline(
                y=L_user, line_dash="dot", line_color="#c0392b",
                annotation_text=f"Fim da Gaiola ({L_user:.1f} m)",
                annotation_position="bottom right",
            )
            fig_esq.update_layout(
                title=f"Esquema Executivo da Estaca ({tipo_estaca} Ø {diam_cm:.0f} cm) — Armadura {L_user:.1f} m & NA {nivel_agua:.1f} m",
                xaxis=dict(title="Seção (m)", range=[-diam_m * 1.8, diam_m * 1.8], zeroline=False),
                yaxis=dict(title="Cota / Profundidade (m)", autorange="reversed", range=[L_total + 1.0, -lb_m - 0.6]),
                height=500,
            )
            st.plotly_chart(fig_esq, use_container_width=True)
            render_download_chart(fig_esq, "esquema_executivo_estaca", "chart_esq")

            # ─── RESUMO FINAL + DOWNLOADS ───
            st.markdown("---")
            st.subheader("📋 Resumo Executivo Final e Detalhamento")

            resumo_dict = {
                "Tipo de Estaca": tipo_estaca,
                "Diâmetro (cm)": diam_cm,
                "Comprimento Total (m)": L_total,
                "Nível d'Água - NA (m)": nivel_agua,
                "fck Concreto (MPa)": fck,
                "Carga Compressão N (kN)": round(N_ref, 1),
                "Tensão no Topo (MPa)": info_arm["tensao_topo_MPa"],
                "Metro que atinge < 5 MPa (m)": info_arm["L_armado_calc_m"],
                "Carga Tração Ntk (kN)": round(st.session_state.get("Ntk", 0.0), 1),
                "Qadm Geotécnica (kN)": round(st.session_state.get("Qadm_ref", 0.0), 1),
                "Armadura Longitudinal": f"{n_b} φ {d_b:.1f} mm",
                "Comprimento Armado Adotado (m)": L_user,
                "Comprimento Não Armado (m)": round(max(0.0, L_total - L_user), 2),
                "Cobrimento Nominal (mm)": det["cob_mm"],
                "Estribo / Helicoidal": f"φ {det['phi_estribo_mm']:.1f} mm c/ {det['s_max_cm']:.0f} cm (topo c/ {det['s_topo_cm']:.0f} cm)",
                "Ancoragem no Bloco lb,exec (cm)": det["lb_exec_cm"],
            }
            df_resumo = pd.DataFrame([resumo_dict])
            st.table(df_resumo.T.rename(columns={0: "Especificação"}))

            col_dl1, col_dl2, col_dl3 = st.columns(3)
            with col_dl1:
                st.download_button(
                    "⬇️ Baixar Resumo Executivo (CSV)",
                    data=df_resumo.to_csv(index=False).encode("utf-8"),
                    file_name="resumo_executivo_estaca.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with col_dl2:
                st.download_button(
                    "⬇️ Baixar Comparativo Soluções (CSV)",
                    data=df_comparativo.to_csv(index=False).encode("utf-8"),
                    file_name="comparativo_estacas_na3m.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with col_dl3:
                excel_data = to_excel_bytes({
                    "Resumo_Executivo": df_resumo,
                    "Tensao_Metro_a_Metro": df_metro,
                    "Comparativo_Solucoes": df_comparativo,
                    "Capacidade_Geotecnica": df_cap,
                    "Pilares_Cargas": st.session_state.get("df_pilares", pd.DataFrame()),
                    "Perfil_SPT": st.session_state.get("spt_data", default_spt),
                })
                st.download_button(
                    "📥 Baixar Relatório Completo (Excel .xlsx)",
                    data=excel_data,
                    file_name="memoria_calculo_fundacoes.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

    st.markdown("---")
    st.caption(
        "Referências: Alonso, U. R. (2019); Décourt-Quaresma; Aoki-Velloso; ABNT NBR 6122:2022 e NBR 6118:2023. "
        "Ferramenta de apoio ao projeto geotécnico-estrutural."
    )


if __name__ == "__main__":
    main()
