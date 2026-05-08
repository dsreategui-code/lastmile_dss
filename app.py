# app.py
# LastMile DSS — Sistema de Apoyo a Decisiones para logística de última milla.
#
# Identidad visual de lujo empresarial:
#   · Paleta blanco hueso / negro carbón / esmeralda profundo
#   · Tipografía Fraunces (display serif) + Inter (UI sans)
#   · Microinteracciones sutiles, sin estridencias
#   · Pensado para defensa de tesis y demostraciones ejecutivas

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

try:
    import plotly.express as px
except ImportError:
    px = None

try:
    from streamlit_folium import st_folium
except ImportError:
    st_folium = None

from config import (
    APP_CONFIG,
    DATA_DIR,
    OUTPUTS_DIR,
    INPUT_FILES,
    SCENARIOS,
    SIMULATION,
    ensure_project_directories,
    get_input_path,
)

from data import (
    DSSData,
    create_example_templates,
    load_dss_data,
    get_data_summary,
    format_validation_report,
)

from clustering import (
    ClusteringResult,
    run_clustering,
    save_clustering_outputs,
    format_clustering_report,
)

from routing import (
    RoutingResult,
    plan_routes,
    save_routing_outputs,
    format_routing_report,
)

from simulation import (
    SimulationResult,
    run_simulation,
    save_simulation_outputs,
    format_simulation_report,
)

from metrics import (
    MetricsResult,
    run_scenario_evaluation,
    save_metrics_outputs,
    format_metrics_report,
)

from visualization import (
    VisualizationResult,
    BRAND,
    SERIES_PALETTE,
    SCENARIO_COLORS,
    PLOT_FONT,
    build_visualizations,
    save_visualization_outputs,
    format_visualization_report,
    apply_brand_layout,
    get_scenario_color,
)


# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

st.set_page_config(
    page_title="LastMile DSS",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ensure_project_directories()


# ============================================================
# 2. CSS — IDENTIDAD VISUAL DE LUJO EMPRESARIAL
# ============================================================

def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* ═══════════════════════════════════════════════════
           Tipografía premium
           ═══════════════════════════════════════════════════ */
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,300;9..144,400;9..144,500;9..144,600&family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {
            --ink:        #0F172A;
            --ink-soft:   #1E293B;
            --muted:      #64748B;
            --muted-soft: #94A3B8;
            --line:       #E2E8F0;
            --line-soft:  #EEF1F4;
            --paper:      #FAFAF7;
            --paper-warm: #F5F2EA;
            --paper-deep: #F1EDE3;
            --white:      #FFFFFF;
            --accent:     #047857;
            --accent-soft:#10B981;
            --accent-tint:#ECFDF5;
            --warning:    #B45309;
            --warning-tint:#FEF3C7;
            --danger:     #B91C1C;
            --danger-tint:#FEE2E2;
            --info:       #1E40AF;
            --info-tint:  #DBEAFE;
            --gold:       #A16207;
            --shadow-sm:  0 1px 2px rgba(15,23,42,0.04), 0 1px 3px rgba(15,23,42,0.03);
            --shadow-md:  0 4px 6px -1px rgba(15,23,42,0.05), 0 2px 4px -2px rgba(15,23,42,0.04);
            --shadow-lg:  0 10px 25px -5px rgba(15,23,42,0.08), 0 8px 10px -6px rgba(15,23,42,0.04);
        }

        /* ═══════════════════════════════════════════════════
           Reset Streamlit
           ═══════════════════════════════════════════════════ */
        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--ink);
            background: var(--paper) !important;
            -webkit-font-smoothing: antialiased;
            -moz-osx-font-smoothing: grayscale;
        }

        .stApp {
            background:
              radial-gradient(circle at 0% 0%, rgba(4,120,87,0.025) 0%, transparent 40%),
              radial-gradient(circle at 100% 0%, rgba(161,98,7,0.02) 0%, transparent 35%),
              var(--paper) !important;
        }

        header[data-testid="stHeader"] { background: transparent; height: 0; display: none !important; }
        #MainMenu, footer, [data-testid="stToolbar"],
        [data-testid="stStatusWidget"],
        [data-testid="stDecoration"],
        .stDeployButton,
        [data-testid="stAppDeployButton"],
        button[kind="header"],
        [data-testid="manage-app-button"] { display: none !important; visibility: hidden !important; }

        .block-container {
            padding: 0.5rem 2.5rem 4rem 2.5rem !important;
            max-width: 1400px;
        }

        @media (max-width: 768px) {
            .block-container { padding: 0.5rem 1rem 3rem 1rem !important; }
        }

        /* ═══════════════════════════════════════════════════
           Topbar premium
           ═══════════════════════════════════════════════════ */
        .topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 1.1rem 0.25rem 1.1rem 0.25rem;
            border-bottom: 1px solid var(--line);
            margin-bottom: 1.5rem;
            background: transparent;
        }

        .topbar-brand {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            font-family: 'Fraunces', Georgia, serif;
            font-weight: 500;
            font-size: 1.35rem;
            letter-spacing: -0.01em;
            color: var(--ink);
        }

        .topbar-brand-mark {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 32px;
            height: 32px;
            border-radius: 8px;
            background: var(--ink);
            color: var(--paper);
            font-family: 'Fraunces', Georgia, serif;
            font-weight: 600;
            font-size: 1rem;
            letter-spacing: 0;
        }

        .topbar-brand .brand-accent {
            color: var(--accent);
            font-weight: 600;
        }

        .topbar-meta {
            display: flex;
            align-items: center;
            gap: 1rem;
            font-size: 0.8rem;
            color: var(--muted);
            font-weight: 400;
        }

        .topbar-mode-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.4rem 0.85rem;
            border: 1px solid var(--line);
            border-radius: 999px;
            background: var(--white);
            font-size: 0.78rem;
            font-weight: 500;
            color: var(--ink-soft);
            letter-spacing: 0.01em;
        }
        .topbar-mode-badge::before {
            content: "";
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: var(--accent);
        }

        /* ═══════════════════════════════════════════════════
           Stepper elegante
           ═══════════════════════════════════════════════════ */
        .stepper-wrap {
            display: flex;
            align-items: center;
            justify-content: flex-start;
            gap: 0;
            padding: 1rem 0 1.5rem 0;
            margin-bottom: 0.5rem;
            overflow-x: auto;
            scrollbar-width: none;
        }
        .stepper-wrap::-webkit-scrollbar { display: none; }

        .step-item {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            white-space: nowrap;
            padding: 0.35rem 0;
            transition: opacity 0.2s ease;
        }

        .step-num {
            width: 26px;
            height: 26px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.75rem;
            font-weight: 600;
            font-family: 'Inter', sans-serif;
            border: 1px solid var(--line);
            background: var(--white);
            color: var(--muted);
            transition: all 0.25s ease;
        }

        .step-label {
            font-size: 0.82rem;
            font-weight: 500;
            color: var(--muted);
            letter-spacing: 0.005em;
            transition: color 0.25s ease;
        }

        .step-item.active .step-num {
            background: var(--ink);
            color: var(--paper);
            border-color: var(--ink);
            box-shadow: 0 0 0 4px rgba(15,23,42,0.06);
        }
        .step-item.active .step-label { color: var(--ink); font-weight: 600; }

        .step-item.done .step-num {
            background: var(--accent);
            color: var(--white);
            border-color: var(--accent);
        }
        .step-item.done .step-num::before { content: "✓"; }
        .step-item.done .step-label { color: var(--ink-soft); }

        .step-item.done .step-num { font-size: 0; }
        .step-item.done .step-num::before { font-size: 0.8rem; font-weight: 600; }

        .step-sep {
            flex: 0 0 auto;
            width: 32px;
            height: 1px;
            background: var(--line);
            margin: 0 0.7rem;
        }

        /* ═══════════════════════════════════════════════════
           Hero de inicio — lujo empresarial
           ═══════════════════════════════════════════════════ */
        .home-wrap {
            padding: 2.5rem 0 1rem 0;
            max-width: 1100px;
            margin: 0 auto;
        }

        .home-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.35rem 0.85rem;
            border: 1px solid var(--line);
            border-radius: 999px;
            background: var(--white);
            font-size: 0.72rem;
            font-weight: 500;
            color: var(--muted);
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 1.5rem;
        }
        .home-eyebrow::before {
            content: "";
            width: 5px;
            height: 5px;
            border-radius: 50%;
            background: var(--accent);
        }

        .home-title {
            font-family: 'Fraunces', Georgia, serif;
            font-weight: 400;
            font-size: clamp(2.5rem, 5vw, 4rem);
            line-height: 1.05;
            letter-spacing: -0.025em;
            color: var(--ink);
            margin: 0 0 1.25rem 0;
        }
        .home-title .accent {
            font-style: italic;
            font-weight: 300;
            color: var(--accent);
        }

        .home-subtitle {
            font-size: 1.05rem;
            line-height: 1.65;
            color: var(--muted);
            font-weight: 400;
            max-width: 720px;
            margin-bottom: 2.5rem;
        }

        .home-divider {
            border: none;
            border-top: 1px solid var(--line);
            margin: 2.5rem 0 2rem 0;
        }

        .home-label {
            font-size: 0.72rem;
            font-weight: 600;
            color: var(--muted);
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 1.5rem;
        }

        .mode-card {
            background: var(--white);
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 2rem 1.85rem 1.85rem 1.85rem;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: var(--shadow-sm);
            position: relative;
            overflow: hidden;
            margin-bottom: 1rem;
        }
        .mode-card::before {
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 3px;
            background: linear-gradient(90deg, var(--accent) 0%, var(--accent-soft) 100%);
            opacity: 0;
            transition: opacity 0.3s ease;
        }
        .mode-card:hover {
            border-color: var(--ink-soft);
            box-shadow: var(--shadow-lg);
            transform: translateY(-2px);
        }
        .mode-card:hover::before { opacity: 1; }

        .mode-icon {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 48px;
            height: 48px;
            border-radius: 12px;
            background: var(--paper-warm);
            font-size: 1.5rem;
            margin-bottom: 1.25rem;
        }

        .mode-title {
            font-family: 'Fraunces', Georgia, serif;
            font-weight: 500;
            font-size: 1.5rem;
            line-height: 1.2;
            letter-spacing: -0.015em;
            color: var(--ink);
            margin-bottom: 0.65rem;
        }

        .mode-desc {
            font-size: 0.94rem;
            line-height: 1.6;
            color: var(--muted);
            margin-bottom: 1.5rem;
            min-height: 4.5em;
        }

        .mode-tag-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-bottom: 0.5rem;
        }
        .mode-tag {
            display: inline-flex;
            align-items: center;
            padding: 0.3rem 0.7rem;
            border: 1px solid var(--line);
            border-radius: 6px;
            background: var(--paper);
            font-size: 0.74rem;
            font-weight: 500;
            color: var(--ink-soft);
            letter-spacing: 0.005em;
        }

        .home-footer {
            text-align: center;
            font-size: 0.78rem;
            color: var(--muted-soft);
            font-weight: 400;
            margin-top: 3.5rem;
            padding-top: 2rem;
            border-top: 1px solid var(--line-soft);
            letter-spacing: 0.02em;
        }

        /* ═══════════════════════════════════════════════════
           Encabezados de vista
           ═══════════════════════════════════════════════════ */
        .view-header {
            margin: 0.5rem 0 1.25rem 0;
            padding-bottom: 1.25rem;
            border-bottom: 1px solid var(--line);
        }

        .view-title {
            font-family: 'Fraunces', Georgia, serif;
            font-weight: 500;
            font-size: 2rem;
            line-height: 1.15;
            letter-spacing: -0.02em;
            color: var(--ink);
            margin-bottom: 0.4rem;
        }

        .view-subtitle {
            font-size: 0.96rem;
            line-height: 1.55;
            color: var(--muted);
            font-weight: 400;
            max-width: 760px;
        }

        .section-label {
            font-size: 0.72rem;
            font-weight: 600;
            color: var(--ink-soft);
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin: 1.75rem 0 0.85rem 0;
            padding-bottom: 0.6rem;
            border-bottom: 1px solid var(--line-soft);
        }

        /* ═══════════════════════════════════════════════════
           Status pills (estado del pipeline)
           ═══════════════════════════════════════════════════ */
        .status-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.85rem;
        }

        .pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.32rem 0.75rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 500;
            letter-spacing: 0.005em;
            border: 1px solid;
            transition: all 0.2s ease;
        }
        .pill-ok {
            background: var(--accent-tint);
            color: var(--accent);
            border-color: rgba(4,120,87,0.2);
        }
        .pill-pending {
            background: var(--white);
            color: var(--muted);
            border-color: var(--line);
        }

        /* ═══════════════════════════════════════════════════
           KPI cards — sobrias y precisas
           ═══════════════════════════════════════════════════ */
        .kpi-card {
            background: var(--white);
            border: 1px solid var(--line);
            border-radius: 12px;
            padding: 1.25rem 1.35rem 1.15rem 1.35rem;
            box-shadow: var(--shadow-sm);
            transition: all 0.2s ease;
            position: relative;
            overflow: hidden;
            min-height: 110px;
        }
        .kpi-card::after {
            content: "";
            position: absolute;
            left: 0; top: 0; bottom: 0;
            width: 3px;
            background: var(--ink);
            opacity: 0.08;
            transition: opacity 0.2s ease;
        }
        .kpi-card:hover {
            border-color: var(--ink-soft);
            box-shadow: var(--shadow-md);
            transform: translateY(-1px);
        }
        .kpi-card:hover::after { opacity: 0.6; }

        .kpi-label {
            font-size: 0.74rem;
            font-weight: 500;
            color: var(--muted);
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 0.55rem;
        }

        .kpi-value {
            font-family: 'Fraunces', Georgia, serif;
            font-weight: 500;
            font-size: 1.85rem;
            line-height: 1.1;
            letter-spacing: -0.025em;
            color: var(--ink);
            margin-bottom: 0.25rem;
            font-variant-numeric: tabular-nums;
        }

        .kpi-delta {
            font-size: 0.78rem;
            font-weight: 500;
            margin-top: 0.4rem;
            display: inline-flex;
            align-items: center;
            gap: 0.25rem;
            font-variant-numeric: tabular-nums;
        }
        .kpi-delta.pos { color: var(--accent); }
        .kpi-delta.neg { color: var(--danger); }
        .kpi-delta.neu { color: var(--muted); }
        .kpi-delta.pos::before { content: "▲"; font-size: 0.65rem; }
        .kpi-delta.neg::before { content: "▼"; font-size: 0.65rem; }

        /* ═══════════════════════════════════════════════════
           Tarjetas suaves informativas
           ═══════════════════════════════════════════════════ */
        .soft-card {
            background: var(--paper-warm);
            border: 1px solid rgba(161,98,7,0.12);
            border-radius: 12px;
            padding: 1.1rem 1.35rem;
            margin: 0.5rem 0 1rem 0;
        }
        .soft-card-title {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--gold);
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.4rem;
        }
        .soft-card-text {
            font-size: 0.92rem;
            line-height: 1.55;
            color: var(--ink-soft);
        }

        /* ═══════════════════════════════════════════════════
           Botones primarios — negro carbón sobrio
           ═══════════════════════════════════════════════════ */
        .stButton > button {
            font-family: 'Inter', sans-serif !important;
            font-weight: 500 !important;
            font-size: 0.88rem !important;
            letter-spacing: 0.005em !important;
            border-radius: 10px !important;
            padding: 0.6rem 1.2rem !important;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
            border: 1px solid var(--line) !important;
            background: var(--white) !important;
            color: var(--ink) !important;
            box-shadow: var(--shadow-sm) !important;
        }
        .stButton > button:hover {
            border-color: var(--ink-soft) !important;
            box-shadow: var(--shadow-md) !important;
            transform: translateY(-1px) !important;
        }
        .stButton > button:active {
            transform: translateY(0) !important;
        }
        .stButton > button[kind="primary"] {
            background: var(--ink) !important;
            color: var(--paper) !important;
            border-color: var(--ink) !important;
        }
        .stButton > button[kind="primary"]:hover {
            background: var(--ink-soft) !important;
            border-color: var(--ink-soft) !important;
            box-shadow: var(--shadow-lg) !important;
        }

        .stDownloadButton > button {
            font-family: 'Inter', sans-serif !important;
            font-weight: 500 !important;
            font-size: 0.85rem !important;
            border-radius: 10px !important;
            border: 1px solid var(--line) !important;
            background: var(--white) !important;
            color: var(--ink-soft) !important;
            box-shadow: var(--shadow-sm) !important;
        }
        .stDownloadButton > button:hover {
            border-color: var(--accent) !important;
            color: var(--accent) !important;
        }

        .stLinkButton > a {
            font-family: 'Inter', sans-serif !important;
            font-weight: 500 !important;
            border-radius: 10px !important;
            border: 1px solid var(--line) !important;
            background: var(--white) !important;
            color: var(--ink) !important;
            box-shadow: var(--shadow-sm) !important;
        }
        .stLinkButton > a:hover {
            border-color: var(--accent) !important;
            color: var(--accent) !important;
            background: var(--accent-tint) !important;
        }

        /* ═══════════════════════════════════════════════════
           Inputs
           ═══════════════════════════════════════════════════ */
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input,
        .stSelectbox > div > div,
        .stTextArea > div > div > textarea {
            border-radius: 10px !important;
            border: 1px solid var(--line) !important;
            background: var(--white) !important;
            color: var(--ink) !important;
            font-family: 'Inter', sans-serif !important;
            font-size: 0.9rem !important;
            transition: border-color 0.2s ease !important;
        }
        .stTextInput > div > div > input:focus,
        .stNumberInput > div > div > input:focus {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 3px var(--accent-tint) !important;
        }

        .stSlider > div > div > div > div { background: var(--accent) !important; }
        .stCheckbox > label { font-family: 'Inter', sans-serif !important; font-size: 0.9rem !important; color: var(--ink) !important; }
        .stRadio > label { font-family: 'Inter', sans-serif !important; font-size: 0.9rem !important; color: var(--ink) !important; }

        /* ═══════════════════════════════════════════════════
           Tabs
           ═══════════════════════════════════════════════════ */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0;
            border-bottom: 1px solid var(--line);
            background: transparent;
        }
        .stTabs [data-baseweb="tab"] {
            font-family: 'Inter', sans-serif !important;
            font-weight: 500 !important;
            font-size: 0.88rem !important;
            color: var(--muted) !important;
            padding: 0.65rem 1.1rem !important;
            background: transparent !important;
            border: none !important;
            border-bottom: 2px solid transparent !important;
            transition: all 0.2s ease !important;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: var(--ink) !important;
        }
        .stTabs [aria-selected="true"] {
            color: var(--ink) !important;
            border-bottom-color: var(--accent) !important;
            font-weight: 600 !important;
        }
        .stTabs [data-baseweb="tab-panel"] { padding-top: 1.25rem !important; }

        /* ═══════════════════════════════════════════════════
           DataFrames
           ═══════════════════════════════════════════════════ */
        [data-testid="stDataFrame"] {
            border: 1px solid var(--line) !important;
            border-radius: 10px !important;
            overflow: hidden !important;
            box-shadow: var(--shadow-sm) !important;
        }

        /* ═══════════════════════════════════════════════════
           Expanders
           ═══════════════════════════════════════════════════ */
        [data-testid="stExpander"] {
            border: 1px solid var(--line) !important;
            border-radius: 12px !important;
            background: var(--white) !important;
            box-shadow: var(--shadow-sm) !important;
            margin-bottom: 0.85rem !important;
        }
        [data-testid="stExpander"] details summary {
            font-family: 'Inter', sans-serif !important;
            font-weight: 500 !important;
            font-size: 0.9rem !important;
            color: var(--ink) !important;
            padding: 0.85rem 1.1rem !important;
        }
        [data-testid="stExpander"] details summary:hover { color: var(--accent) !important; }

        /* ═══════════════════════════════════════════════════
           Alerts (info/success/warning/error)
           ═══════════════════════════════════════════════════ */
        [data-testid="stAlert"] {
            border-radius: 10px !important;
            border: 1px solid !important;
            font-family: 'Inter', sans-serif !important;
            font-size: 0.9rem !important;
            box-shadow: var(--shadow-sm) !important;
        }

        /* ═══════════════════════════════════════════════════
           Code / reportes
           ═══════════════════════════════════════════════════ */
        pre, code, [data-testid="stCode"] {
            font-family: 'JetBrains Mono', 'Menlo', monospace !important;
            font-size: 0.82rem !important;
            background: var(--paper-warm) !important;
            border: 1px solid var(--line) !important;
            border-radius: 8px !important;
            color: var(--ink-soft) !important;
        }

        /* ═══════════════════════════════════════════════════
           Spinner
           ═══════════════════════════════════════════════════ */
        .stSpinner > div { border-top-color: var(--accent) !important; }

        /* ═══════════════════════════════════════════════════
           Vista del conductor — encabezado diferenciado
           ═══════════════════════════════════════════════════ */
        .driver-header {
            display: flex;
            align-items: center;
            gap: 1.1rem;
            padding: 1.5rem 1.85rem;
            background: linear-gradient(135deg, var(--ink) 0%, var(--ink-soft) 100%);
            border-radius: 16px;
            margin-bottom: 1.5rem;
            color: var(--paper);
            box-shadow: var(--shadow-lg);
            position: relative;
            overflow: hidden;
        }
        .driver-header::before {
            content: "";
            position: absolute;
            top: -50%; right: -10%;
            width: 250px; height: 250px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(16,185,129,0.18) 0%, transparent 70%);
        }

        .driver-icon {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 56px;
            height: 56px;
            border-radius: 14px;
            background: rgba(255,255,255,0.08);
            border: 1px solid rgba(255,255,255,0.12);
            font-size: 1.7rem;
            position: relative;
            z-index: 1;
        }

        .driver-title {
            font-family: 'Fraunces', Georgia, serif;
            font-weight: 500;
            font-size: 1.6rem;
            line-height: 1.15;
            letter-spacing: -0.015em;
            margin-bottom: 0.2rem;
            position: relative;
            z-index: 1;
        }

        .driver-sub {
            font-size: 0.92rem;
            color: rgba(250,250,247,0.7);
            font-weight: 400;
            position: relative;
            z-index: 1;
        }

        /* ═══════════════════════════════════════════════════
           Page wrap
           ═══════════════════════════════════════════════════ */
        .page-wrap { padding-top: 0.25rem; }

        /* ═══════════════════════════════════════════════════
           Scrollbar elegante
           ═══════════════════════════════════════════════════ */
        ::-webkit-scrollbar { width: 10px; height: 10px; }
        ::-webkit-scrollbar-track { background: var(--paper); }
        ::-webkit-scrollbar-thumb {
            background: var(--line);
            border-radius: 5px;
            border: 2px solid var(--paper);
        }
        ::-webkit-scrollbar-thumb:hover { background: var(--muted-soft); }

        /* ═══════════════════════════════════════════════════
           Iframe del mapa
           ═══════════════════════════════════════════════════ */
        iframe {
            border-radius: 14px !important;
            border: 1px solid var(--line) !important;
            box-shadow: var(--shadow-md) !important;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )


inject_custom_css()


# ============================================================
# 3. SESSION STATE
# ============================================================

def initialize_session_state() -> None:
    defaults: dict[str, Any] = {
        "selected_mode":        None,
        "current_view":         "home",
        "dss_data":             None,
        "clustering_result":    None,
        "routing_result":       None,
        "simulation_result":    None,
        "metrics_result":       None,
        "visualization_result": None,
        "saved_paths":          {},
        "last_action":          "",
        "input_mode":           "local",
        "seed":                 int(SIMULATION.default_seed),
        "save_outputs":         True,
        "validation_iterations": 30,
        "demo_iterations":      1,
        "demo_scenario":        "dss_completo",
        "validate_base":        True,
        "validate_dss_planificacion": True,
        "validate_dss_completo": True,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session_state()


# ============================================================
# 4. NAVEGACIÓN — VISTAS Y STEPPERS
# ============================================================

VALIDATION_STEPS = [
    ("validation_data",    "Datos"),
    ("validation_config",  "Configuración"),
    ("validation_run",     "Ejecución"),
    ("validation_results", "Resultados"),
    ("validation_exports", "Exportaciones"),
]

DEMO_STEPS = [
    ("demo_data",       "Datos"),
    ("demo_planning",   "Rutas y mapa"),
    ("demo_simulation", "Simulación"),
    ("demo_alerts",     "Alertas"),
    ("demo_driver",     "Conductor"),
    ("demo_closing",    "Cierre"),
    ("demo_exports",    "Exportaciones"),
]

STEP_COMPLETION: dict[str, str | None] = {
    "validation_data":    "dss_data",
    "validation_config":  None,
    "validation_run":     "metrics_result",
    "validation_results": "metrics_result",
    "validation_exports": "metrics_result",
    "demo_data":          "dss_data",
    "demo_planning":      "routing_result",
    "demo_simulation":    "simulation_result",
    "demo_alerts":        "simulation_result",
    "demo_driver":        "visualization_result",
    "demo_closing":       "simulation_result",
    "demo_exports":       None,
}


def _step_is_done(view_key: str) -> bool:
    key = STEP_COMPLETION.get(view_key)
    if key is None:
        return False
    return st.session_state.get(key) is not None


def set_mode(mode: str) -> None:
    st.session_state["selected_mode"] = mode
    st.session_state["current_view"] = "validation_data" if mode == "validation" else "demo_data"
    st.rerun()


def go_home() -> None:
    st.session_state["selected_mode"] = None
    st.session_state["current_view"] = "home"
    st.rerun()


def set_view(view_key: str) -> None:
    st.session_state["current_view"] = view_key
    st.rerun()


# ============================================================
# 5. HELPERS — FORMATOS Y CÁLCULOS
# ============================================================

def safe_numeric(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def format_number(value: Any, suffix: str = "", decimals: int = 2) -> str:
    n = safe_numeric(value)
    if abs(n) >= 1000:
        text = f"{n:,.0f}"
    elif abs(n) >= 100:
        text = f"{n:,.1f}"
    else:
        text = f"{n:,.{decimals}f}"
    return f"{text}{suffix}"


def get_scenario_label(name: str) -> str:
    return SCENARIOS.get(name, {}).get("label", name)


def get_selected_validation_scenarios() -> list[str]:
    scenarios = []
    for s in ["base", "dss_planificacion", "dss_completo"]:
        if st.session_state.get(f"validate_{s}", True):
            scenarios.append(s)
    return scenarios


def get_current_settings() -> dict[str, Any]:
    return {
        "seed":                    int(st.session_state.get("seed", SIMULATION.default_seed)),
        "save_outputs":            bool(st.session_state.get("save_outputs", True)),
        "validation_iterations":   int(st.session_state.get("validation_iterations", 30)),
        "validation_scenarios":    get_selected_validation_scenarios(),
        "demo_iterations":         int(st.session_state.get("demo_iterations", 1)),
        "demo_scenario":           st.session_state.get("demo_scenario", "dss_completo"),
    }


def get_input_sources_from_state() -> dict[str, Any]:
    mode = st.session_state.get("input_mode", "local")
    sources: dict[str, Any] = {}
    if mode == "upload":
        for table_name in INPUT_FILES:
            upload = st.session_state.get(f"upload_{table_name}")
            if upload is not None:
                sources[table_name] = upload
    return sources


def update_saved_paths(paths: dict) -> None:
    st.session_state["saved_paths"].update(paths)


def get_comparison_delta(
    metrics_result: MetricsResult, scenario: str, kpi: str
) -> float | None:
    if metrics_result is None or metrics_result.scenario_comparison.empty:
        return None
    comparison = metrics_result.scenario_comparison
    if not {"escenario_comparado", "kpi", "mejora_pct"}.issubset(comparison.columns):
        return None
    row = comparison[
        (comparison["escenario_comparado"] == scenario) & (comparison["kpi"] == kpi)
    ]
    if row.empty:
        return None
    val = row.iloc[0]["mejora_pct"]
    return None if pd.isna(val) else safe_numeric(val)


# ============================================================
# 6. GRÁFICOS PLOTLY (paleta de marca)
# ============================================================

def has_plotly() -> bool:
    return px is not None


def apply_plot_layout(fig: Any, title: str = "", height: int = 400) -> Any:
    """Layout de marca para gráficos Plotly."""
    if fig is None:
        return None
    return apply_brand_layout(fig, title=title, height=height)


def create_service_chart(kpis_summary: pd.DataFrame) -> Any:
    if not has_plotly() or kpis_summary is None or kpis_summary.empty:
        return None
    metrics = ["window_compliance_rate", "otd_rate", "otif_rate", "first_attempt_success_rate"]
    labels = {
        "window_compliance_rate":     "Ventanas",
        "otd_rate":                   "OTD",
        "otif_rate":                  "OTIF",
        "first_attempt_success_rate": "Primer intento",
    }
    existing = [m for m in metrics if m in kpis_summary.columns]
    if not existing:
        return None
    df = kpis_summary.melt(id_vars="scenario", value_vars=existing, var_name="ind", value_name="val")
    df["ind"] = df["ind"].map(labels)
    df["scenario_label"] = df["scenario"].map(get_scenario_label)
    fig = px.bar(
        df, x="scenario_label", y="val", color="ind", barmode="group", text="val",
        color_discrete_sequence=SERIES_PALETTE,
        labels={"scenario_label": "", "val": "Cumplimiento (%)", "ind": ""},
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside",
                      textfont=dict(family=PLOT_FONT, size=11, color=BRAND["ink"]))
    fig.update_yaxes(range=[0, max(108, float(df["val"].max()) + 8)])
    return apply_plot_layout(fig, "Cumplimiento de servicio por escenario", height=420)


def create_variability_chart(kpis_summary: pd.DataFrame) -> Any:
    if not has_plotly() or kpis_summary is None or kpis_summary.empty:
        return None
    metrics = ["std_delivery_time", "coefficient_variation", "planning_time_index"]
    labels = {
        "std_delivery_time":    "Desv. estándar",
        "coefficient_variation": "Coef. variación",
        "planning_time_index":  "PTI",
    }
    existing = [m for m in metrics if m in kpis_summary.columns]
    if not existing:
        return None
    df = kpis_summary.melt(id_vars="scenario", value_vars=existing, var_name="ind", value_name="val")
    df["ind"] = df["ind"].map(labels)
    df["scenario_label"] = df["scenario"].map(get_scenario_label)
    fig = px.bar(
        df, x="scenario_label", y="val", color="ind", barmode="group", text="val",
        color_discrete_sequence=[BRAND["danger"], BRAND["warning"], BRAND["info"]],
        labels={"scenario_label": "", "val": "Valor", "ind": ""},
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside",
                      textfont=dict(family=PLOT_FONT, size=11, color=BRAND["ink"]))
    return apply_plot_layout(fig, "Variabilidad y confiabilidad operativa", height=420)


def create_improvement_chart(scenario_comparison: pd.DataFrame) -> Any:
    if not has_plotly() or scenario_comparison is None or scenario_comparison.empty:
        return None
    if not {"escenario_comparado", "indicador", "mejora_pct"}.issubset(scenario_comparison.columns):
        return None
    df = scenario_comparison.copy()
    df["mejora_pct"] = pd.to_numeric(df["mejora_pct"], errors="coerce")
    df = df.dropna(subset=["mejora_pct"])
    key_inds = [
        "Cumplimiento de ventanas horarias", "On Time Delivery", "On Time In Full",
        "Tasa de éxito en primer intento", "Desviación estándar de tiempos de entrega",
        "Planning Time Index", "Cantidad de alertas operativas",
    ]
    df = df[df["indicador"].isin(key_inds)].copy()
    if df.empty:
        return None
    df["scenario_label"] = df["escenario_comparado"].map(get_scenario_label)
    fig = px.bar(
        df, x="indicador", y="mejora_pct", color="scenario_label",
        barmode="group", text="mejora_pct",
        color_discrete_sequence=[BRAND["info"], BRAND["accent"]],
        labels={"indicador": "", "mejora_pct": "Mejora vs base (%)", "scenario_label": ""},
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside",
                      textfont=dict(family=PLOT_FONT, size=10, color=BRAND["ink"]))
    fig.update_layout(xaxis_tickangle=-25)
    return apply_plot_layout(fig, "Mejora porcentual frente al escenario base", height=480)


def create_operational_boxplot(order_metrics: pd.DataFrame) -> Any:
    if not has_plotly() or order_metrics is None or order_metrics.empty:
        return None
    if not {"scenario", "tiempo_viaje_sim_min", "tiempo_servicio_sim_min"}.issubset(order_metrics.columns):
        return None
    df = order_metrics.copy()
    inc = pd.to_numeric(df.get("tiempo_incidencia_min", 0), errors="coerce").fillna(0)
    df["t_op"] = (
        pd.to_numeric(df["tiempo_viaje_sim_min"], errors="coerce").fillna(0)
        + pd.to_numeric(df["tiempo_servicio_sim_min"], errors="coerce").fillna(0)
        + inc
    )
    df["scenario_label"] = df["scenario"].map(get_scenario_label)
    fig = px.box(
        df, x="scenario_label", y="t_op", points="outliers", color="scenario_label",
        color_discrete_map={
            get_scenario_label("base"): SCENARIO_COLORS["base"],
            get_scenario_label("dss_planificacion"): SCENARIO_COLORS["dss_planificacion"],
            get_scenario_label("dss_completo"): SCENARIO_COLORS["dss_completo"],
        },
        labels={"scenario_label": "", "t_op": "Tiempo operativo (min)"},
    )
    fig.update_layout(showlegend=False)
    return apply_plot_layout(fig, "Distribución de tiempos operativos por entrega", height=420)


def create_iteration_line(kpis_by_iteration: pd.DataFrame, metric: str) -> Any:
    if not has_plotly() or kpis_by_iteration is None or kpis_by_iteration.empty:
        return None
    if not {"scenario", "iteration", metric}.issubset(kpis_by_iteration.columns):
        return None
    labels = {
        "otd_rate":            "OTD (%)",
        "otif_rate":           "OTIF (%)",
        "std_delivery_time":   "Desviación estándar",
        "planning_time_index": "Planning Time Index",
        "alert_count":         "Alertas",
    }
    df = kpis_by_iteration.copy()
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df["scenario_label"] = df["scenario"].map(get_scenario_label)
    fig = px.line(
        df, x="iteration", y=metric, color="scenario_label", markers=True,
        color_discrete_map={
            get_scenario_label("base"): SCENARIO_COLORS["base"],
            get_scenario_label("dss_planificacion"): SCENARIO_COLORS["dss_planificacion"],
            get_scenario_label("dss_completo"): SCENARIO_COLORS["dss_completo"],
        },
        labels={"iteration": "Iteración", metric: labels.get(metric, metric), "scenario_label": ""},
    )
    fig.update_traces(line=dict(width=2.5), marker=dict(size=7, line=dict(width=1.5, color="white")))
    return apply_plot_layout(fig, f"Evolución por iteración — {labels.get(metric, metric)}", height=420)


def create_vehicle_duration_chart(vehicle_summary: pd.DataFrame) -> Any:
    if not has_plotly() or vehicle_summary is None or vehicle_summary.empty:
        return None
    if not {"vehiculo_id", "duracion_ruta_sim_min"}.issubset(vehicle_summary.columns):
        return None
    df = vehicle_summary.copy()
    if "scenario" not in df.columns:
        df["scenario"] = "demo"
    grouped = df.groupby(["scenario", "vehiculo_id"], as_index=False).agg(
        duracion_ruta_sim_min=("duracion_ruta_sim_min", "mean")
    )
    grouped["scenario_label"] = grouped["scenario"].map(get_scenario_label)
    fig = px.bar(
        grouped, x="vehiculo_id", y="duracion_ruta_sim_min", color="scenario_label",
        barmode="group", text="duracion_ruta_sim_min",
        color_discrete_sequence=[BRAND["accent"], BRAND["info"], BRAND["muted"]],
        labels={"vehiculo_id": "Vehículo", "duracion_ruta_sim_min": "Duración promedio (min)", "scenario_label": ""},
    )
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside",
                      textfont=dict(family=PLOT_FONT, size=11, color=BRAND["ink"]))
    return apply_plot_layout(fig, "Duración simulada por vehículo", height=420)


# ============================================================
# 7. MAPA FOLIUM
# ============================================================

def show_folium_map(route_map: Any, height: int = 640) -> None:
    if route_map is None:
        st.info("No hay mapa disponible. Ejecute primero la demostración.")
        return
    try:
        map_html = route_map.get_root().render()
        components.html(map_html, height=height, scrolling=False)
    except Exception as exc:
        st.warning(f"No se pudo renderizar el mapa: {exc}")


# ============================================================
# 8. COMPONENTES UI REUTILIZABLES
# ============================================================

def render_kpi_card(
    label: str,
    value: Any,
    suffix: str = "",
    delta: Any | None = None,
    decimals: int = 2,
) -> None:
    val_text = format_number(value, suffix=suffix, decimals=decimals)
    delta_html = ""
    if delta is not None:
        try:
            if not pd.isna(delta):
                dv = safe_numeric(delta)
                css = "pos" if dv > 0 else ("neg" if dv < 0 else "neu")
                sign = "+" if dv > 0 else ""
                delta_html = f'<div class="kpi-delta {css}">{sign}{dv:.2f}% vs base</div>'
        except Exception:
            pass
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{val_text}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_soft_card(title: str, text: str) -> None:
    st.markdown(
        f"""
        <div class="soft-card">
            <div class="soft-card-title">{title}</div>
            <div class="soft-card-text">{text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_label(text: str) -> None:
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def render_status_pills() -> None:
    states = [
        ("Datos",        "dss_data"),
        ("Clustering",   "clustering_result"),
        ("Rutas",        "routing_result"),
        ("Simulación",   "simulation_result"),
        ("KPIs",         "metrics_result"),
    ]
    pills = ""
    for label, key in states:
        done = st.session_state.get(key) is not None
        css = "pill-ok" if done else "pill-pending"
        symbol = "✓" if done else "○"
        pills += f'<span class="pill {css}">{symbol} {label}</span>'
    st.markdown(f'<div class="status-bar">{pills}</div>', unsafe_allow_html=True)


def show_dataframe(title: str, df: pd.DataFrame, height: int = 340) -> None:
    if title:
        render_section_label(title)
    if df is None or df.empty:
        st.info("No hay datos disponibles.")
        return
    st.dataframe(df, use_container_width=True, height=height)


def show_text_report(title: str, report: str) -> None:
    with st.expander(title, expanded=False):
        st.code(report, language="text")


def dataframe_download_button(df: pd.DataFrame, filename: str, label: str) -> None:
    if df is None or df.empty:
        return
    csv = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        label=label,
        data=csv,
        file_name=filename,
        mime="text/csv",
        use_container_width=True,
    )


# ============================================================
# 9. TOPBAR Y STEPPER
# ============================================================

def render_topbar() -> None:
    mode = st.session_state.get("selected_mode")
    badge_html = ""
    if mode == "validation":
        badge_html = '<span class="topbar-mode-badge">Validación automática</span>'
    elif mode == "demo":
        badge_html = '<span class="topbar-mode-badge">Demostración interactiva</span>'

    html = (
        '<div class="topbar">'
        '<div class="topbar-brand">'
        '<span class="topbar-brand-mark">L</span>'
        '<span>LastMile<span class="brand-accent"> DSS</span></span>'
        '</div>'
        f'<div class="topbar-meta">{badge_html}</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_stepper() -> None:
    mode = st.session_state.get("selected_mode")
    current = st.session_state.get("current_view", "")

    steps = VALIDATION_STEPS if mode == "validation" else DEMO_STEPS

    html = '<div class="stepper-wrap">'
    for i, (view_key, label) in enumerate(steps):
        if i > 0:
            html += '<div class="step-sep"></div>'

        if view_key == current:
            css = "active"
        elif _step_is_done(view_key):
            css = "done"
        else:
            css = "pending"

        html += (
            f'<div class="step-item {css}">'
            f'<div class="step-num">{i + 1}</div>'
            f'<div class="step-label">{label}</div>'
            f'</div>'
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def render_view_header(title: str, subtitle: str) -> None:
    html = (
        f'<div class="view-header">'
        f'<div class="view-title">{title}</div>'
        f'<div class="view-subtitle">{subtitle}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)
    render_status_pills()
    st.markdown("<div style='margin-bottom:1.25rem'></div>", unsafe_allow_html=True)


def render_nav_buttons() -> None:
    """Botones de navegación anterior / siguiente + Inicio."""
    mode = st.session_state.get("selected_mode")
    current = st.session_state.get("current_view", "")
    steps = VALIDATION_STEPS if mode == "validation" else DEMO_STEPS
    keys = [s[0] for s in steps]

    try:
        idx = keys.index(current)
    except ValueError:
        idx = 0

    st.markdown("<div style='margin-top:2.5rem; padding-top:1.5rem; border-top:1px solid var(--line);'></div>", unsafe_allow_html=True)

    c_back, c_home, c_next = st.columns([1, 1, 1])

    with c_back:
        if idx > 0:
            prev_key, prev_label = steps[idx - 1]
            if st.button(f"← {prev_label}", use_container_width=True, key=f"nav_back_{current}"):
                set_view(prev_key)

    with c_home:
        if st.button("⌂  Inicio", use_container_width=True, key=f"nav_home_{current}"):
            go_home()

    with c_next:
        if idx < len(steps) - 1:
            next_key, next_label = steps[idx + 1]
            if st.button(f"{next_label} →", use_container_width=True, key=f"nav_next_{current}"):
                set_view(next_key)


# ============================================================
# 10. ACCIONES DEL SISTEMA
# ============================================================

def action_create_templates() -> None:
    with st.spinner("Verificando plantillas..."):
        paths = create_example_templates(overwrite=False)
    st.success("Plantillas verificadas.")
    with st.expander("Archivos verificados", expanded=False):
        for name, path in paths.items():
            st.write(f"**{name}:** `{path}`")


def action_load_data() -> bool:
    sources = get_input_sources_from_state()
    with st.spinner("Cargando y validando datos..."):
        dss_data = load_dss_data(input_sources=sources, raise_on_errors=False)
    st.session_state["dss_data"] = dss_data
    st.session_state["last_action"] = "Datos cargados"
    if dss_data.has_errors:
        st.error("Datos cargados con errores críticos.")
        return False
    st.success("Datos cargados y validados correctamente.")
    return True


def action_run_clustering() -> bool:
    settings = get_current_settings()
    dss_data: DSSData | None = st.session_state["dss_data"]
    if dss_data is None:
        st.warning("Cargue los datos primero.")
        return False
    with st.spinner("Agrupando pedidos con K-Means..."):
        result = run_clustering(dss_data)
        if settings["save_outputs"] and result.is_valid:
            update_saved_paths(save_clustering_outputs(result))
    st.session_state["clustering_result"] = result
    st.session_state["last_action"] = "Clustering ejecutado"
    if result.is_valid:
        st.success("Clustering completado.")
        return True
    st.error("Error en clustering.")
    return False


def action_run_validation() -> bool:
    settings = get_current_settings()
    if not settings["validation_scenarios"]:
        st.warning("Seleccione al menos un escenario.")
        return False
    if st.session_state["dss_data"] is None:
        if not action_load_data():
            return False
    if not (st.session_state["clustering_result"] and st.session_state["clustering_result"].is_valid):
        if not action_run_clustering():
            return False

    dss_data = st.session_state["dss_data"]
    clustering = st.session_state["clustering_result"]

    with st.spinner("Ejecutando validación automática de escenarios..."):
        metrics_result = run_scenario_evaluation(
            data=dss_data,
            clustering_result=clustering,
            scenarios=settings["validation_scenarios"],
            iterations=settings["validation_iterations"],
            seed=settings["seed"],
        )
        if settings["save_outputs"] and metrics_result.is_valid:
            update_saved_paths(save_metrics_outputs(metrics_result))

        viz_result = build_visualizations(
            routing_result_or_tables=None,
            simulation_result_or_tables=None,
            metrics_result_or_tables=metrics_result,
        )
        if settings["save_outputs"] and viz_result.is_valid:
            update_saved_paths(save_visualization_outputs(viz_result))

    st.session_state["metrics_result"] = metrics_result
    st.session_state["visualization_result"] = viz_result
    st.session_state["last_action"] = "Validación completada"

    if metrics_result.is_valid:
        st.success("Validación automática completada.")
        return True
    st.error("No se pudieron calcular KPIs válidos.")
    return False


def action_run_demo_routing() -> bool:
    settings = get_current_settings()
    dss_data = st.session_state["dss_data"]
    clustering = st.session_state["clustering_result"]
    if dss_data is None:
        st.warning("Cargue los datos primero.")
        return False
    scenario = settings["demo_scenario"]
    if scenario == "base":
        pedidos = dss_data.pedidos_operativos
    else:
        if clustering is None or not clustering.is_valid:
            st.warning("Ejecute clustering antes de rutas DSS.")
            return False
        pedidos = clustering.pedidos_clusterizados
    with st.spinner("Generando rutas con OR-Tools..."):
        result = plan_routes(data_or_df=dss_data, pedidos_df=pedidos, scenario_name=scenario)
        if settings["save_outputs"] and result.is_valid:
            update_saved_paths(save_routing_outputs(result))
    st.session_state["routing_result"] = result
    st.session_state["last_action"] = "Rutas generadas"
    if result.is_valid:
        st.success("Rutas generadas correctamente.")
        return True
    st.error("Error al generar rutas.")
    return False


def action_run_demo_simulation() -> bool:
    settings = get_current_settings()
    dss_data = st.session_state["dss_data"]
    routing = st.session_state["routing_result"]
    if dss_data is None:
        st.warning("Cargue los datos primero.")
        return False
    if routing is None or not routing.is_valid:
        st.warning("Genere rutas válidas primero.")
        return False
    with st.spinner("Simulando jornada operativa con SimPy..."):
        result = run_simulation(
            data=dss_data,
            routing_result_or_routes=routing,
            scenario_name=settings["demo_scenario"],
            iterations=settings["demo_iterations"],
            seed=settings["seed"],
        )
        if settings["save_outputs"] and result.is_valid:
            update_saved_paths(save_simulation_outputs(result))
    st.session_state["simulation_result"] = result
    st.session_state["last_action"] = "Simulación ejecutada"
    if result.is_valid:
        st.success("Simulación completada.")
        return True
    st.error("Error en la simulación.")
    return False


def action_build_demo_visualizations() -> bool:
    settings = get_current_settings()
    with st.spinner("Construyendo visualizaciones..."):
        result = build_visualizations(
            routing_result_or_tables=st.session_state["routing_result"],
            simulation_result_or_tables=st.session_state["simulation_result"],
            metrics_result_or_tables=st.session_state["metrics_result"],
        )
        if settings["save_outputs"] and result.is_valid:
            update_saved_paths(save_visualization_outputs(result))
    st.session_state["visualization_result"] = result
    st.session_state["last_action"] = "Visualizaciones generadas"
    return result.is_valid


def action_run_demo_full() -> bool:
    if st.session_state["dss_data"] is None:
        if not action_load_data():
            return False
    if not (st.session_state["clustering_result"] and st.session_state["clustering_result"].is_valid):
        if not action_run_clustering():
            return False
    if not action_run_demo_routing():
        return False
    if not action_run_demo_simulation():
        return False
    return action_build_demo_visualizations()


# ============================================================
# 11. PANTALLA INICIO
# ============================================================

def render_home() -> None:
    render_topbar()

    st.markdown(
        """
        <div class="home-wrap">
        <div class="home-eyebrow">Sistema de Apoyo a Decisiones · Última milla</div>
        <h1 class="home-title">Logística inteligente,<br><span class="accent">decisiones precisas.</span></h1>
        <p class="home-subtitle">
            Plataforma de planificación de rutas, simulación operativa y evaluación
            cuantitativa de desempeño para la última milla en Lima Metropolitana.
            Diseñado para integrar la evidencia académica con la decisión gerencial.
        </p>
        <hr class="home-divider">
        <div class="home-label">Seleccione el modo de ejecución</div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(
            """
            <div class="mode-card">
                <div class="mode-icon">⊞</div>
                <div class="mode-title">Validación automática</div>
                <div class="mode-desc">
                    Compare los tres escenarios operativos con hasta 30 iteraciones por escenario.
                    Genere evidencia cuantitativa rigurosa con KPIs, gráficos comparativos y exportes.
                </div>
                <div class="mode-tag-row">
                    <span class="mode-tag">30 iteraciones</span>
                    <span class="mode-tag">3 escenarios</span>
                    <span class="mode-tag">9 KPIs</span>
                    <span class="mode-tag">Exportación CSV</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Ingresar a validación automática  →", type="primary", use_container_width=True, key="home_btn_validation"):
            set_mode("validation")

    with col2:
        st.markdown(
            """
            <div class="mode-card">
                <div class="mode-icon">◈</div>
                <div class="mode-title">Demostración interactiva</div>
                <div class="mode-desc">
                    Visualice rutas en mapa premium, ejecute la simulación de jornada,
                    revise alertas y replanificaciones, y acceda a la vista del conductor con Waze.
                </div>
                <div class="mode-tag-row">
                    <span class="mode-tag">Mapa de rutas</span>
                    <span class="mode-tag">Simulación SimPy</span>
                    <span class="mode-tag">Alertas</span>
                    <span class="mode-tag">Vista conductor</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Ingresar a demostración interactiva  →", type="primary", use_container_width=True, key="home_btn_demo"):
            set_mode("demo")

    st.markdown(
        '<div class="home-footer">v1.0 · Tesis UPC · Lima 2025 · Python · Streamlit · OR-Tools · SimPy · Folium</div></div>',
        unsafe_allow_html=True,
    )


# ============================================================
# 12. VISTAS COMPARTIDAS
# ============================================================

def render_data_view() -> None:
    render_view_header(
        "Datos de entrada",
        "Cargue y valide los archivos requeridos por el DSS antes de continuar.",
    )

    input_mode = st.radio(
        "Origen de archivos",
        options=["Usar archivos locales en data/", "Subir archivos manualmente"],
        index=0 if st.session_state.get("input_mode", "local") == "local" else 1,
        horizontal=True,
        label_visibility="collapsed",
    )
    st.session_state["input_mode"] = "local" if "local" in input_mode else "upload"

    if st.session_state["input_mode"] == "upload":
        with st.expander("Subir archivos Excel / CSV", expanded=True):
            for table_name, default_filename in INPUT_FILES.items():
                st.file_uploader(
                    f"{table_name}  ({default_filename})",
                    type=["xlsx", "xls", "csv"],
                    key=f"upload_{table_name}",
                )
    else:
        render_soft_card(
            "Archivos locales",
            f"El sistema leerá los archivos existentes en: <code>{DATA_DIR}</code>",
        )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Crear / verificar plantillas", use_container_width=True, key="btn_create_templates"):
            action_create_templates()
    with col2:
        if st.button("Cargar y validar datos", type="primary", use_container_width=True, key="btn_load_data"):
            action_load_data()

    dss_data: DSSData | None = st.session_state["dss_data"]

    if dss_data is None:
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("Aún no se han cargado datos. Seleccione el origen y presione **Cargar y validar datos**.")
    else:
        st.markdown("<br>", unsafe_allow_html=True)
        if dss_data.has_errors:
            st.error("Existen errores críticos en los datos.")
        else:
            st.success("Datos listos para planificación y simulación.")

        show_dataframe("Resumen de tablas cargadas", get_data_summary(dss_data), height=300)

        show_text_report(
            "Reporte técnico de validación",
            format_validation_report(dss_data.validation_results),
        )

        with st.expander("Vista previa de pedidos operativos", expanded=False):
            st.dataframe(dss_data.pedidos_operativos.head(80), use_container_width=True, height=400)

    render_nav_buttons()


def render_exports_view() -> None:
    render_view_header(
        "Exportaciones",
        "Revise los archivos generados durante la sesión y descargue resultados.",
    )

    st.code(f"Datos:      {DATA_DIR}\nResultados: {OUTPUTS_DIR}", language="text")

    saved_paths = st.session_state.get("saved_paths", {})
    if saved_paths:
        saved_df = pd.DataFrame(
            [{"Archivo": name, "Ruta": str(path)} for name, path in saved_paths.items()]
        )
        show_dataframe("Archivos generados en esta sesión", saved_df, height=260)
    else:
        st.info("No se han exportado archivos en esta sesión.")

    metrics_result: MetricsResult | None = st.session_state["metrics_result"]

    if metrics_result is not None and metrics_result.is_valid:
        render_section_label("Descargas principales")
        c1, c2, c3 = st.columns(3)
        with c1:
            dataframe_download_button(metrics_result.kpis_summary, "kpis_resumen.csv", "⬇  KPIs resumen")
        with c2:
            dataframe_download_button(metrics_result.scenario_comparison, "comparacion_escenarios.csv", "⬇  Comparación")
        with c3:
            dataframe_download_button(metrics_result.kpis_by_iteration, "kpis_por_iteracion.csv", "⬇  KPIs por iteración")

        c4, c5, _ = st.columns(3)
        with c4:
            dataframe_download_button(metrics_result.order_metrics, "metricas_pedidos.csv", "⬇  Métricas pedidos")
        with c5:
            dataframe_download_button(metrics_result.vehicle_metrics, "metricas_vehiculos.csv", "⬇  Métricas vehículos")

    render_nav_buttons()


# ============================================================
# 13. VISTAS DE VALIDACIÓN AUTOMÁTICA
# ============================================================

def render_validation_config() -> None:
    render_view_header(
        "Configuración de validación",
        "Defina los escenarios, iteraciones y parámetros de la evaluación cuantitativa.",
    )

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        render_section_label("Escenarios a comparar")
        for scenario in ["base", "dss_planificacion", "dss_completo"]:
            st.checkbox(
                get_scenario_label(scenario),
                value=st.session_state.get(f"validate_{scenario}", True),
                key=f"validate_{scenario}",
            )
            desc = SCENARIOS.get(scenario, {}).get("description", "")
            if desc:
                st.caption(desc)

    with col2:
        render_section_label("Parámetros de corrida")
        st.number_input(
            "Semilla aleatoria",
            min_value=1, max_value=999999,
            value=int(st.session_state.get("seed", SIMULATION.default_seed)),
            step=1, key="seed",
        )
        st.slider(
            "Iteraciones por escenario",
            min_value=1, max_value=50,
            value=int(st.session_state.get("validation_iterations", 30)),
            step=1, key="validation_iterations",
            help="Para validación académica se recomiendan 30 iteraciones.",
        )
        st.checkbox(
            "Guardar resultados en outputs/",
            value=bool(st.session_state.get("save_outputs", True)),
            key="save_outputs",
        )

    settings = get_current_settings()
    total = len(settings["validation_scenarios"]) * settings["validation_iterations"]

    render_section_label("Resumen de configuración")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Escenarios", len(settings["validation_scenarios"]), decimals=0)
    with c2:
        render_kpi_card("Iteraciones / escenario", settings["validation_iterations"], decimals=0)
    with c3:
        render_kpi_card("Corridas totales", total, decimals=0)
    with c4:
        render_kpi_card("Semilla", settings["seed"], decimals=0)

    render_nav_buttons()


def render_validation_run() -> None:
    render_view_header(
        "Ejecución de validación",
        "Ejecute la evaluación comparativa de escenarios y genere evidencia cuantitativa.",
    )

    settings = get_current_settings()
    total = len(settings["validation_scenarios"]) * settings["validation_iterations"]
    escenarios_txt = ", ".join(get_scenario_label(s) for s in settings["validation_scenarios"])

    render_soft_card(
        "Listo para ejecutar",
        f"Se compararán los escenarios: <strong>{escenarios_txt}</strong>. "
        f"{settings['validation_iterations']} iteración(es) por escenario · "
        f"{total} corridas totales · semilla {settings['seed']}.",
    )

    if st.button("▶  Ejecutar validación automática", type="primary", use_container_width=True, key="btn_run_validation"):
        if action_run_validation():
            set_view("validation_results")

    metrics_result: MetricsResult | None = st.session_state["metrics_result"]
    if metrics_result is not None:
        if metrics_result.has_errors:
            st.error("El cálculo de KPIs contiene errores.")
            show_text_report("Reporte de métricas", format_metrics_report(metrics_result))
        else:
            st.info("Validación ya ejecutada. Continúe a Resultados para revisar KPIs.")

    show_text_report(
        "Reporte técnico de métricas",
        format_metrics_report(metrics_result) if metrics_result else "Sin datos.",
    )

    render_nav_buttons()


def render_validation_results() -> None:
    render_view_header(
        "Resultados de validación",
        "KPIs principales, gráficos comparativos y evolución por iteración.",
    )

    metrics_result: MetricsResult | None = st.session_state["metrics_result"]

    if metrics_result is None:
        st.info("Ejecute la validación automática para ver los resultados.")
        render_nav_buttons()
        return

    if metrics_result.has_errors:
        st.error("El cálculo de KPIs contiene errores.")
        show_text_report("Reporte", format_metrics_report(metrics_result))
        render_nav_buttons()
        return

    kpis = metrics_result.kpis_summary

    if kpis.empty:
        st.info("No hay KPIs disponibles.")
        render_nav_buttons()
        return

    pref = "dss_completo" if "dss_completo" in set(kpis["scenario"]) else kpis["scenario"].iloc[0]
    row = kpis[kpis["scenario"] == pref].iloc[0]

    render_section_label(f"KPIs principales — {get_scenario_label(pref)}")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpi_defs = [
        (c1, "OTD",           "otd_rate",              "%"),
        (c2, "OTIF",          "otif_rate",             "%"),
        (c3, "Ventanas",      "window_compliance_rate", "%"),
        (c4, "Desv. estándar","std_delivery_time",     " min"),
        (c5, "PTI",           "planning_time_index",   ""),
        (c6, "Alertas",       "alert_count",           ""),
    ]
    for col, label, field_name, suffix in kpi_defs:
        with col:
            render_kpi_card(
                label,
                row.get(field_name, 0),
                suffix=suffix,
                delta=get_comparison_delta(metrics_result, pref, field_name),
            )

    render_section_label("Gráficos comparativos")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Cumplimiento de servicio", "Variabilidad", "Mejora vs base", "Boxplot operativo"]
    )

    with tab1:
        fig = create_service_chart(kpis)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig = create_variability_chart(kpis)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        fig = create_improvement_chart(metrics_result.scenario_comparison)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

    with tab4:
        fig = create_operational_boxplot(metrics_result.order_metrics)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

    render_section_label("Evolución por iteración")

    metric_options = {
        "OTD":               "otd_rate",
        "OTIF":              "otif_rate",
        "Desviación estándar": "std_delivery_time",
        "Planning Time Index": "planning_time_index",
        "Alertas":           "alert_count",
    }
    sel = st.selectbox("KPI a visualizar", list(metric_options.keys()), label_visibility="collapsed")
    fig = create_iteration_line(metrics_result.kpis_by_iteration, metric_options[sel])
    if fig:
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Tabla resumen de KPIs", expanded=False):
        st.dataframe(kpis, use_container_width=True, height=300)
        dataframe_download_button(kpis, "kpis_resumen.csv", "⬇  Descargar KPIs resumen")

    with st.expander("Comparación frente al escenario base", expanded=False):
        st.dataframe(metrics_result.scenario_comparison, use_container_width=True, height=360)
        dataframe_download_button(
            metrics_result.scenario_comparison, "comparacion_escenarios.csv", "⬇  Descargar comparación"
        )

    with st.expander("KPIs por iteración", expanded=False):
        st.dataframe(metrics_result.kpis_by_iteration, use_container_width=True, height=360)
        dataframe_download_button(
            metrics_result.kpis_by_iteration, "kpis_por_iteracion.csv", "⬇  Descargar"
        )

    render_nav_buttons()


# ============================================================
# 14. VISTAS DE DEMOSTRACIÓN INTERACTIVA
# ============================================================

def render_demo_planning() -> None:
    render_view_header(
        "Rutas y mapa",
        "Configure el escenario de demostración, genere rutas y visualice el mapa operativo.",
    )

    render_section_label("Configuración de demostración")

    c1, c2, c3 = st.columns(3)
    scenario_opts = list(SCENARIOS.keys())

    with c1:
        st.selectbox(
            "Escenario",
            options=scenario_opts,
            index=scenario_opts.index(st.session_state.get("demo_scenario", "dss_completo"))
            if st.session_state.get("demo_scenario", "dss_completo") in scenario_opts else 0,
            format_func=get_scenario_label,
            key="demo_scenario",
        )
    with c2:
        st.number_input(
            "Semilla aleatoria",
            min_value=1, max_value=999999,
            value=int(st.session_state.get("seed", SIMULATION.default_seed)),
            step=1, key="seed",
        )
    with c3:
        st.slider(
            "Iteraciones demo",
            min_value=1, max_value=10,
            value=int(st.session_state.get("demo_iterations", 1)),
            step=1, key="demo_iterations",
        )

    ca, cb = st.columns(2)
    with ca:
        if st.button("Generar rutas", type="primary", use_container_width=True, key="btn_generate_routes"):
            if st.session_state["dss_data"] is None:
                if not action_load_data():
                    return
            if not (st.session_state["clustering_result"] and st.session_state["clustering_result"].is_valid):
                if not action_run_clustering():
                    return
            action_run_demo_routing()
            action_build_demo_visualizations()

    with cb:
        if st.button("Ejecutar demo completa", use_container_width=True, key="btn_demo_full"):
            action_run_demo_full()

    routing: RoutingResult | None = st.session_state["routing_result"]
    viz: VisualizationResult | None = st.session_state["visualization_result"]

    if routing is None:
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("Presione **Generar rutas** para iniciar.")
        render_nav_buttons()
        return

    if routing.has_errors:
        st.error("El ruteo contiene errores.")
        show_text_report("Reporte de ruteo", format_routing_report(routing))
        render_nav_buttons()
        return

    summary = routing.route_summary
    total_orders = routing.routes["pedido_id"].nunique() if not routing.routes.empty else 0
    used_veh = summary[summary["pedidos_asignados"] > 0]["vehiculo_id"].nunique() if not summary.empty else 0
    avg_cap = summary["utilizacion_capacidad_pct"].mean() if not summary.empty and "utilizacion_capacidad_pct" in summary.columns else 0
    unassigned = len(routing.unassigned_orders) if routing.unassigned_orders is not None else 0

    render_section_label("Resumen de planificación")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Pedidos planificados", total_orders, decimals=0)
    with c2:
        render_kpi_card("Vehículos usados", used_veh, decimals=0)
    with c3:
        render_kpi_card("Capacidad promedio", avg_cap, suffix="%", decimals=1)
    with c4:
        render_kpi_card("No asignados", unassigned, decimals=0)

    render_section_label("Mapa de rutas")
    route_map = viz.maps.get("mapa_rutas") if viz else None
    show_folium_map(route_map, height=640)

    show_dataframe("Resumen de rutas por vehículo", summary, height=300)

    with st.expander("Detalle de rutas por pedido", expanded=False):
        st.dataframe(routing.routes, use_container_width=True, height=400)
        dataframe_download_button(routing.routes, "rutas_iniciales.csv", "⬇  Descargar rutas")

    render_nav_buttons()


def render_demo_simulation() -> None:
    render_view_header(
        "Simulación operativa",
        "Simule la ejecución de la jornada y revise resultados por vehículo y pedido.",
    )

    if st.button("▶  Ejecutar simulación operativa", type="primary", use_container_width=True, key="btn_run_simulation"):
        if action_run_demo_simulation():
            action_build_demo_visualizations()

    sim: SimulationResult | None = st.session_state["simulation_result"]

    if sim is None:
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("Presione el botón para simular la jornada operativa.")
        render_nav_buttons()
        return

    if sim.has_errors:
        st.error("La simulación contiene errores.")
        show_text_report("Reporte de simulación", format_simulation_report(sim))
        render_nav_buttons()
        return

    if not sim.scenario_summary.empty:
        row = sim.scenario_summary.iloc[0]
        render_section_label("Resumen de jornada simulada")
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            render_kpi_card("Pedidos simulados", row.get("pedidos_simulados", 0), decimals=0)
        with c2:
            render_kpi_card("Entregados", row.get("pedidos_entregados", 0), decimals=0)
        with c3:
            render_kpi_card("Ventanas", row.get("cumplimiento_ventana_pct", 0), suffix="%", decimals=1)
        with c4:
            render_kpi_card("Alertas", row.get("alertas_totales", 0), decimals=0)
        with c5:
            render_kpi_card("Replanes", row.get("replanificaciones_aprobadas", 0), decimals=0)

    fig_dur = create_vehicle_duration_chart(sim.vehicle_summary)
    if fig_dur:
        st.plotly_chart(fig_dur, use_container_width=True)

    show_dataframe("Resumen por vehículo", sim.vehicle_summary, height=300)

    with st.expander("Resultados por pedido", expanded=False):
        st.dataframe(sim.order_results, use_container_width=True, height=400)
        dataframe_download_button(sim.order_results, "resultados_pedidos.csv", "⬇  Descargar")

    with st.expander("Bitácora de eventos", expanded=False):
        st.dataframe(sim.event_log, use_container_width=True, height=400)

    render_nav_buttons()


def render_demo_alerts() -> None:
    render_view_header(
        "Alertas y replanificación",
        "Revise incidencias, alertas operativas y evaluaciones de replanificación.",
    )

    sim: SimulationResult | None = st.session_state["simulation_result"]

    if sim is None:
        st.info("Ejecute la simulación para ver las alertas.")
        render_nav_buttons()
        return

    alerts = sim.alerts
    replans = sim.replanning_evaluations

    total_alerts    = len(alerts) if alerts is not None else 0
    critical_alerts = int((alerts["nivel_alerta"].astype(str).str.lower() == "critica").sum()) if alerts is not None and not alerts.empty and "nivel_alerta" in alerts.columns else 0
    incidents       = int((alerts["tipo_alerta"].astype(str).str.lower() == "incidencia").sum()) if alerts is not None and not alerts.empty and "tipo_alerta" in alerts.columns else 0
    replans_count   = len(replans) if replans is not None else 0
    approved        = int(replans["aprobada"].astype(bool).sum()) if replans is not None and not replans.empty and "aprobada" in replans.columns else 0

    render_section_label("Resumen de alertas")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Alertas totales", total_alerts, decimals=0)
    with c2:
        render_kpi_card("Críticas", critical_alerts, decimals=0)
    with c3:
        render_kpi_card("Incidencias", incidents, decimals=0)
    with c4:
        render_kpi_card("Replanes evaluados", replans_count, decimals=0)
    with c5:
        render_kpi_card("Replanes aprobados", approved, decimals=0)

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        show_dataframe("Alertas operativas", alerts, height=380)
    with col_b:
        show_dataframe("Evaluaciones de replanificación", replans, height=380)

    show_text_report("Reporte técnico de simulación", format_simulation_report(sim))

    render_nav_buttons()


def render_driver_view() -> None:
    st.markdown(
        """
        <div class="driver-header">
            <div class="driver-icon">⛟</div>
            <div>
                <div class="driver-title">Vista del Conductor</div>
                <div class="driver-sub">Consulte su ruta asignada y acceda a navegación con Waze</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    viz: VisualizationResult | None = st.session_state["visualization_result"]

    if viz is None or "vista_conductor" not in viz.tables:
        st.info("Ejecute la demostración completa para generar la vista del conductor.")
        render_nav_buttons()
        return

    driver_table = viz.tables["vista_conductor"].copy()

    if driver_table.empty:
        st.info("No hay pedidos asignados para mostrar.")
        render_nav_buttons()
        return

    vehicle_opts = sorted(driver_table["vehiculo_id"].dropna().astype(str).unique().tolist())

    sel_vehicle = st.selectbox(
        "Vehículo",
        options=vehicle_opts,
        label_visibility="visible",
    )

    filtered = driver_table[driver_table["vehiculo_id"].astype(str) == sel_vehicle].copy()

    render_section_label("Ruta asignada")
    st.dataframe(filtered, use_container_width=True, height=380)

    render_section_label("Navegación Waze")

    waze_rows = filtered[filtered.get("waze_url", pd.Series()).astype(str).str.startswith("http", na=False)] if "waze_url" in filtered.columns else pd.DataFrame()

    if waze_rows.empty:
        st.info("No hay enlaces Waze disponibles para este vehículo.")
    else:
        for _, row in waze_rows.iterrows():
            pedido  = row.get("pedido_id", "")
            destino = row.get("siguiente_destino", row.get("direccion", "Destino"))
            url     = row.get("waze_url", "")
            if url:
                st.link_button(
                    f"🗺  {pedido} — {destino}",
                    url,
                    use_container_width=True,
                )

    render_nav_buttons()


def render_demo_closing() -> None:
    render_view_header(
        "Cierre de jornada",
        "Resumen final de la operación simulada.",
    )

    sim: SimulationResult | None = st.session_state["simulation_result"]
    viz: VisualizationResult | None = st.session_state["visualization_result"]

    if sim is None:
        st.info("Ejecute la demostración para ver el cierre de jornada.")
        render_nav_buttons()
        return

    show_dataframe("Resumen final de jornada", sim.scenario_summary, height=200)

    if viz is not None:
        alerts_fig  = viz.figures.get("alertas_operativas")
        replans_fig = viz.figures.get("replanificaciones")

        if alerts_fig or replans_fig:
            render_section_label("Gráficos de cierre")

        if alerts_fig:
            st.plotly_chart(alerts_fig, use_container_width=True)
        if replans_fig:
            st.plotly_chart(replans_fig, use_container_width=True)

    with st.expander("Resultado final por pedido", expanded=False):
        st.dataframe(sim.order_results, use_container_width=True, height=400)

    render_nav_buttons()


# ============================================================
# 15. CONTROLADOR PRINCIPAL
# ============================================================

VIEW_RENDERERS = {
    "validation_data":    render_data_view,
    "validation_config":  render_validation_config,
    "validation_run":     render_validation_run,
    "validation_results": render_validation_results,
    "validation_exports": render_exports_view,
    "demo_data":          render_data_view,
    "demo_planning":      render_demo_planning,
    "demo_simulation":    render_demo_simulation,
    "demo_alerts":        render_demo_alerts,
    "demo_driver":        render_driver_view,
    "demo_closing":       render_demo_closing,
    "demo_exports":       render_exports_view,
}


def render_current_view() -> None:
    render_topbar()

    render_stepper()

    current = st.session_state.get("current_view", "home")
    renderer = VIEW_RENDERERS.get(current, render_home)
    renderer()


def main() -> None:
    if st.session_state["selected_mode"] is None:
        render_home()
        return
    render_current_view()


if __name__ == "__main__":
    main()
