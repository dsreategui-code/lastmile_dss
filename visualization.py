from __future__ import annotations

'''
visualization.py
Capa de presentación visual del DSS de última milla — LastMile DSS.

Responsabilidades:
- Convertir resultados de routing.py, simulation.py y metrics.py en
  gráficos Plotly elegantes, mapas Folium con identidad de marca y
  tablas listas para Streamlit.
- Mantener un lenguaje visual sobrio, tipo SaaS empresarial premium
  (blancos cremosos, negro carbón, acento esmeralda, mucho whitespace).
- Exponer las MISMAS funciones públicas que la versión anterior para no
  romper a app.py: build_visualizations, save_visualization_outputs,
  build_operator_table, build_supervisor_alert_table, build_driver_view_table,
  build_replanning_table, create_route_map, etc.

Este módulo NO calcula rutas, NO simula y NO calcula KPIs. Solo presenta.
'''

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import plotly.express as px
    import plotly.graph_objects as go
except ImportError:
    px = None
    go = None

try:
    import folium
    from folium.plugins import AntPath
except ImportError:
    folium = None
    AntPath = None

from config import (
    DEPOT,
    OUTPUT_SUBDIRS,
    VISUALIZATION_CONFIG,
    ensure_project_directories,
    get_waze_url,
)


# ============================================================
# 1. IDENTIDAD VISUAL — PALETA Y TIPOGRAFÍA
# ============================================================

# Paleta sobria de lujo empresarial.
BRAND = {
    "ink":          "#0F172A",   # Negro carbón
    "ink_soft":     "#1E293B",
    "muted":        "#64748B",
    "line":         "#E2E8F0",
    "paper":        "#FAFAF7",   # Blanco hueso
    "paper_warm":   "#F5F2EA",
    "accent":       "#047857",   # Esmeralda profundo
    "accent_soft":  "#10B981",
    "warning":      "#B45309",   # Ámbar profundo
    "danger":       "#B91C1C",   # Rojo borgoña
    "info":         "#1E40AF",   # Azul profundo
    "gold":         "#A16207",
}

# Paleta para series (rutas / vehículos / escenarios) — armónica con el branding.
SERIES_PALETTE = [
    "#047857",  # esmeralda profundo
    "#1E40AF",  # azul profundo
    "#B45309",  # ámbar
    "#7C2D12",  # cobre
    "#581C87",  # púrpura sobrio
    "#0F766E",  # teal
    "#9F1239",  # vino
    "#374151",  # grafito
]

# Mapeo escenario -> color con jerarquía narrativa.
SCENARIO_COLORS = {
    "base":              "#94A3B8",  # gris neutro (operación tradicional)
    "dss_planificacion": "#1E40AF",  # azul (DSS planificación)
    "dss_completo":      "#047857",  # esmeralda (DSS completo, propuesta)
}

PLOT_FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"


# ============================================================
# 2. ESTRUCTURA DE RESULTADO
# ============================================================

@dataclass
class VisualizationResult:
    '''Contenedor de todo lo producido por la capa de visualización.'''

    figures: dict[str, Any] = field(default_factory=dict)
    maps: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    saved_paths: dict[str, Path] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return bool(self.errors)

    @property
    def is_valid(self) -> bool:
        return not self.has_errors and bool(self.figures or self.maps or self.tables)


# ============================================================
# 3. UTILITARIOS
# ============================================================

def normalize_id(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def safe_numeric(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def has_plotly() -> bool:
    return px is not None and go is not None


def has_folium() -> bool:
    return folium is not None


def safe_dataframe(value: Any) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value.copy()
    return pd.DataFrame()


def get_scenario_color(name: str, fallback_index: int = 0) -> str:
    return SCENARIO_COLORS.get(str(name).lower(), SERIES_PALETTE[fallback_index % len(SERIES_PALETTE)])


def get_scenario_label(name: str) -> str:
    labels = {
        "base":              "Escenario base",
        "dss_planificacion": "DSS · Planificación",
        "dss_completo":      "DSS · Completo",
    }
    return labels.get(str(name).lower(), str(name))


# ============================================================
# 4. EXTRACTORES DE TABLAS DESDE RESULTADOS
# ============================================================

def extract_routing_tables(routing_result_or_tables: Any) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if routing_result_or_tables is None:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    if isinstance(routing_result_or_tables, dict):
        return (
            safe_dataframe(routing_result_or_tables.get("routes")),
            safe_dataframe(routing_result_or_tables.get("route_summary")),
            safe_dataframe(routing_result_or_tables.get("unassigned_orders")),
        )

    if hasattr(routing_result_or_tables, "routes"):
        return (
            safe_dataframe(routing_result_or_tables.routes),
            safe_dataframe(getattr(routing_result_or_tables, "route_summary", pd.DataFrame())),
            safe_dataframe(getattr(routing_result_or_tables, "unassigned_orders", pd.DataFrame())),
        )

    if isinstance(routing_result_or_tables, pd.DataFrame):
        return routing_result_or_tables.copy(), pd.DataFrame(), pd.DataFrame()

    return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()


def extract_simulation_tables(simulation_result_or_tables: Any) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if simulation_result_or_tables is None:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    if isinstance(simulation_result_or_tables, dict):
        return (
            safe_dataframe(simulation_result_or_tables.get("order_results")),
            safe_dataframe(simulation_result_or_tables.get("vehicle_summary")),
            safe_dataframe(simulation_result_or_tables.get("alerts")),
            safe_dataframe(simulation_result_or_tables.get("replanning_evaluations")),
        )

    if hasattr(simulation_result_or_tables, "order_results"):
        return (
            safe_dataframe(simulation_result_or_tables.order_results),
            safe_dataframe(getattr(simulation_result_or_tables, "vehicle_summary", pd.DataFrame())),
            safe_dataframe(getattr(simulation_result_or_tables, "alerts", pd.DataFrame())),
            safe_dataframe(getattr(simulation_result_or_tables, "replanning_evaluations", pd.DataFrame())),
        )

    return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()


def extract_metrics_tables(metrics_result_or_tables: Any) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if metrics_result_or_tables is None:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    if isinstance(metrics_result_or_tables, dict):
        return (
            safe_dataframe(metrics_result_or_tables.get("kpis_by_iteration")),
            safe_dataframe(metrics_result_or_tables.get("kpis_summary")),
            safe_dataframe(metrics_result_or_tables.get("scenario_comparison")),
            safe_dataframe(metrics_result_or_tables.get("vehicle_metrics")),
            safe_dataframe(metrics_result_or_tables.get("order_metrics")),
        )

    if hasattr(metrics_result_or_tables, "kpis_summary"):
        return (
            safe_dataframe(getattr(metrics_result_or_tables, "kpis_by_iteration", pd.DataFrame())),
            safe_dataframe(getattr(metrics_result_or_tables, "kpis_summary", pd.DataFrame())),
            safe_dataframe(getattr(metrics_result_or_tables, "scenario_comparison", pd.DataFrame())),
            safe_dataframe(getattr(metrics_result_or_tables, "vehicle_metrics", pd.DataFrame())),
            safe_dataframe(getattr(metrics_result_or_tables, "order_metrics", pd.DataFrame())),
        )

    return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()


def clean_route_coordinates(routes_df: pd.DataFrame) -> pd.DataFrame:
    if routes_df.empty:
        return pd.DataFrame()

    df = routes_df.copy()

    if "latitud" not in df.columns or "longitud" not in df.columns:
        return pd.DataFrame()

    df["latitud"] = pd.to_numeric(df["latitud"], errors="coerce")
    df["longitud"] = pd.to_numeric(df["longitud"], errors="coerce")

    df = df[
        df["latitud"].between(-90, 90)
        & df["longitud"].between(-180, 180)
    ].copy()

    return df


def ensure_waze_column(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    output = df.copy()

    if "waze_url" not in output.columns:
        if {"latitud", "longitud"}.issubset(output.columns):
            output["waze_url"] = output.apply(
                lambda row: get_waze_url(row["latitud"], row["longitud"])
                if pd.notna(row["latitud"]) and pd.notna(row["longitud"])
                else "",
                axis=1,
            )
        else:
            output["waze_url"] = ""

    return output


# ============================================================
# 5. PLANTILLA VISUAL PARA PLOTLY
# ============================================================

def apply_brand_layout(fig: Any, title: str | None = None, height: int | None = None) -> Any:
    '''
    Aplica la identidad visual LastMile DSS a un gráfico Plotly.

    Layout limpio, tipografía Inter, sin grid pesado, ejes sutiles,
    leyenda flotante en parte superior. Mucho whitespace.
    '''

    if fig is None:
        return fig

    h = int(height if height is not None else VISUALIZATION_CONFIG.get("plot_height", 380))

    title_block = None
    if title:
        title_block = {
            "text": f"<span style='color:{BRAND['ink']};font-weight:600;'>{title}</span>",
            "x": 0.0,
            "xanchor": "left",
            "y": 0.98,
            "yanchor": "top",
            "font": {"family": PLOT_FONT, "size": 16, "color": BRAND["ink"]},
            "pad": {"l": 0, "t": 8},
        }

    fig.update_layout(
        title=title_block,
        height=h,
        margin=dict(l=8, r=8, t=56 if title else 24, b=24),
        plot_bgcolor=BRAND["paper"],
        paper_bgcolor=BRAND["paper"],
        font=dict(family=PLOT_FONT, size=12, color=BRAND["ink_soft"]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=BRAND["muted"]),
            title_text="",
        ),
        hoverlabel=dict(
            bgcolor=BRAND["ink"],
            bordercolor=BRAND["ink"],
            font=dict(family=PLOT_FONT, color=BRAND["paper"], size=12),
        ),
        colorway=SERIES_PALETTE,
        xaxis=dict(
            showgrid=False,
            showline=True,
            linecolor=BRAND["line"],
            ticks="outside",
            tickcolor=BRAND["line"],
            tickfont=dict(color=BRAND["muted"], size=11),
            title=dict(font=dict(color=BRAND["muted"], size=12)),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=BRAND["line"],
            gridwidth=1,
            zeroline=False,
            showline=False,
            tickfont=dict(color=BRAND["muted"], size=11),
            title=dict(font=dict(color=BRAND["muted"], size=12)),
        ),
    )

    return fig


# Alias por compatibilidad con la API previa.
def default_figure_layout(fig: Any, title: str | None = None) -> Any:
    return apply_brand_layout(fig, title=title)


# ============================================================
# 6. TABLAS PREPARADAS
# ============================================================

def build_operator_table(routes_df: pd.DataFrame) -> pd.DataFrame:
    if routes_df.empty:
        return pd.DataFrame()

    df = ensure_waze_column(routes_df)

    preferred_columns = [
        "scenario",
        "vehiculo_id",
        "orden_ruta",
        "pedido_id",
        "cluster",
        "zona",
        "distrito",
        "direccion",
        "volumen_m3",
        "ventana_inicio",
        "ventana_fin",
        "llegada_plan",
        "salida_plan",
        "estado_plan",
        "waze_url",
    ]

    existing = [c for c in preferred_columns if c in df.columns]
    return df[existing].sort_values([c for c in ["vehiculo_id", "orden_ruta"] if c in existing]).reset_index(drop=True)


def build_supervisor_alert_table(alerts_df: pd.DataFrame, routes_df: pd.DataFrame | None = None) -> pd.DataFrame:
    if alerts_df.empty:
        return pd.DataFrame()

    alerts = alerts_df.copy()

    if routes_df is not None and not routes_df.empty and "pedido_id" in routes_df.columns:
        ctx_cols = [c for c in ["pedido_id", "vehiculo_id", "zona", "distrito", "direccion", "latitud", "longitud"] if c in routes_df.columns]

        ctx = routes_df[ctx_cols].drop_duplicates(
            subset=[c for c in ["pedido_id", "vehiculo_id"] if c in ctx_cols],
            keep="first",
        )

        merge_keys = [c for c in ["pedido_id", "vehiculo_id"] if c in alerts.columns and c in ctx.columns]
        if merge_keys:
            alerts = alerts.merge(ctx, how="left", on=merge_keys, suffixes=("", "_ruta"))

    preferred_columns = [
        "iteration",
        "scenario",
        "vehiculo_id",
        "pedido_id",
        "tipo_alerta",
        "nivel_alerta",
        "hora",
        "zona",
        "distrito",
        "direccion",
        "mensaje",
    ]

    existing = [c for c in preferred_columns if c in alerts.columns]
    return alerts[existing].reset_index(drop=True)


def build_driver_view_table(routes_df: pd.DataFrame, vehicle_id: str | None = None) -> pd.DataFrame:
    if routes_df.empty:
        return pd.DataFrame()

    df = ensure_waze_column(routes_df)

    if vehicle_id is not None:
        df = df[df["vehiculo_id"].astype(str).str.upper() == str(vehicle_id).upper()].copy()

    if df.empty:
        return pd.DataFrame()

    df = df.sort_values([c for c in ["vehiculo_id", "orden_ruta"] if c in df.columns]).copy()

    df["siguiente_destino"] = df["direccion"].fillna("") if "direccion" in df.columns else ""

    preferred_columns = [
        "vehiculo_id",
        "orden_ruta",
        "pedido_id",
        "siguiente_destino",
        "distrito",
        "zona",
        "ventana_inicio",
        "ventana_fin",
        "llegada_plan",
        "estado_plan",
        "waze_url",
    ]

    existing = [c for c in preferred_columns if c in df.columns]
    return df[existing].reset_index(drop=True)


def build_replanning_table(replans_df: pd.DataFrame) -> pd.DataFrame:
    if replans_df.empty:
        return pd.DataFrame()

    preferred_columns = [
        "iteration",
        "scenario",
        "vehiculo_id",
        "trigger",
        "hora_evaluacion",
        "pedidos_pendientes",
        "secuencia_anterior",
        "secuencia_sugerida",
        "aprobada",
        "cambio_secuencia",
        "tiempo_decision_supervisor_min",
    ]

    existing = [c for c in preferred_columns if c in replans_df.columns]
    return replans_df[existing].reset_index(drop=True)


# ============================================================
# 7. GRÁFICOS PLOTLY ELEGANTES
# ============================================================

def _scenario_color_list(scenarios: list[str]) -> list[str]:
    return [get_scenario_color(s, i) for i, s in enumerate(scenarios)]


def create_service_level_chart(kpis_summary: pd.DataFrame) -> Any:
    '''Cumplimiento de servicio por escenario (Ventanas, OTD, OTIF, Primer intento).'''

    if not has_plotly() or kpis_summary.empty:
        return None

    metrics = ["window_compliance_rate", "otd_rate", "otif_rate", "first_attempt_success_rate"]
    labels = {
        "window_compliance_rate":     "Ventanas",
        "otd_rate":                   "OTD",
        "otif_rate":                  "OTIF",
        "first_attempt_success_rate": "1er intento",
    }

    existing = [m for m in metrics if m in kpis_summary.columns]
    if not existing:
        return None

    long_df = kpis_summary.melt(id_vars="scenario", value_vars=existing, var_name="indicador", value_name="valor_pct")
    long_df["indicador_label"] = long_df["indicador"].map(labels).fillna(long_df["indicador"])
    long_df["scenario_label"] = long_df["scenario"].apply(get_scenario_label)

    scenarios = list(long_df["scenario"].unique())
    color_map = {get_scenario_label(s): get_scenario_color(s, i) for i, s in enumerate(scenarios)}

    fig = px.bar(
        long_df,
        x="indicador_label",
        y="valor_pct",
        color="scenario_label",
        barmode="group",
        text="valor_pct",
        color_discrete_map=color_map,
        labels={"indicador_label": "", "valor_pct": "Cumplimiento (%)", "scenario_label": "Escenario"},
    )

    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        textfont=dict(family=PLOT_FONT, size=11, color=BRAND["ink"]),
        marker_line_width=0,
    )
    fig.update_yaxes(range=[0, max(105, float(long_df["valor_pct"].max()) + 8)], ticksuffix="%")

    return apply_brand_layout(fig, "Cumplimiento de servicio")


def create_variability_chart(kpis_summary: pd.DataFrame) -> Any:
    '''Variabilidad operativa: desviación estándar, coeficiente de variación, PTI.'''

    if not has_plotly() or kpis_summary.empty:
        return None

    metrics = ["std_delivery_time", "coefficient_variation", "planning_time_index"]
    labels = {
        "std_delivery_time":     "Desv. estándar (min)",
        "coefficient_variation": "Coef. variación",
        "planning_time_index":   "Planning Time Index",
    }

    existing = [m for m in metrics if m in kpis_summary.columns]
    if not existing:
        return None

    long_df = kpis_summary.melt(id_vars="scenario", value_vars=existing, var_name="indicador", value_name="valor")
    long_df["indicador_label"] = long_df["indicador"].map(labels).fillna(long_df["indicador"])
    long_df["scenario_label"] = long_df["scenario"].apply(get_scenario_label)

    scenarios = list(long_df["scenario"].unique())
    color_map = {get_scenario_label(s): get_scenario_color(s, i) for i, s in enumerate(scenarios)}

    fig = px.bar(
        long_df,
        x="indicador_label",
        y="valor",
        color="scenario_label",
        barmode="group",
        text="valor",
        color_discrete_map=color_map,
        labels={"indicador_label": "", "valor": "Valor", "scenario_label": "Escenario"},
    )

    fig.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside",
        textfont=dict(family=PLOT_FONT, size=11, color=BRAND["ink"]),
        marker_line_width=0,
    )

    return apply_brand_layout(fig, "Variabilidad operativa")


def create_scenario_improvement_chart(scenario_comparison: pd.DataFrame) -> Any:
    '''Mejora porcentual frente al escenario base, en KPIs clave.'''

    if not has_plotly() or scenario_comparison.empty:
        return None

    required = {"escenario_comparado", "indicador", "mejora_pct"}
    if not required.issubset(scenario_comparison.columns):
        return None

    df = scenario_comparison.copy()
    df["mejora_pct"] = pd.to_numeric(df["mejora_pct"], errors="coerce")
    df = df.dropna(subset=["mejora_pct"])

    key_kpis = [
        "Cumplimiento de ventanas horarias",
        "On Time Delivery",
        "On Time In Full",
        "Tasa de éxito en primer intento",
        "Desviación estándar de tiempos de entrega",
        "Planning Time Index",
        "Cantidad de alertas operativas",
    ]
    df = df[df["indicador"].isin(key_kpis)].copy()
    if df.empty:
        return None

    # Acortamos etiquetas largas para que el eje X respire.
    short_labels = {
        "Cumplimiento de ventanas horarias":          "Ventanas",
        "On Time Delivery":                            "OTD",
        "On Time In Full":                             "OTIF",
        "Tasa de éxito en primer intento":             "1er intento",
        "Desviación estándar de tiempos de entrega":   "Desv. estándar",
        "Planning Time Index":                         "PTI",
        "Cantidad de alertas operativas":              "Alertas",
    }
    df["indicador_corto"] = df["indicador"].map(short_labels).fillna(df["indicador"])
    df["escenario_label"] = df["escenario_comparado"].apply(get_scenario_label)

    scenarios = list(df["escenario_comparado"].unique())
    color_map = {get_scenario_label(s): get_scenario_color(s, i) for i, s in enumerate(scenarios)}

    fig = px.bar(
        df,
        x="indicador_corto",
        y="mejora_pct",
        color="escenario_label",
        barmode="group",
        text="mejora_pct",
        color_discrete_map=color_map,
        labels={"indicador_corto": "", "mejora_pct": "Mejora vs base (%)", "escenario_label": "Escenario"},
    )

    fig.update_traces(
        texttemplate="%{text:+.1f}%",
        textposition="outside",
        textfont=dict(family=PLOT_FONT, size=11, color=BRAND["ink"]),
        marker_line_width=0,
    )
    fig.add_hline(y=0, line_color=BRAND["line"], line_width=1)

    return apply_brand_layout(fig, "Impacto del DSS sobre el escenario base")


def create_alerts_chart(alerts_df: pd.DataFrame) -> Any:
    '''Alertas por tipo y escenario (a partir del log directo).'''

    if not has_plotly() or alerts_df.empty:
        return None

    df = alerts_df.copy()
    df["scenario"] = df.get("scenario", "escenario").fillna("escenario") if "scenario" in df.columns else "escenario"
    if "scenario" not in df.columns:
        df["scenario"] = "escenario"
    if "tipo_alerta" not in df.columns:
        df["tipo_alerta"] = "sin_tipo"

    grouped = df.groupby(["scenario", "tipo_alerta"], as_index=False).size().rename(columns={"size": "cantidad"})
    grouped["scenario_label"] = grouped["scenario"].apply(get_scenario_label)

    fig = px.bar(
        grouped,
        x="scenario_label",
        y="cantidad",
        color="tipo_alerta",
        barmode="stack",
        text="cantidad",
        color_discrete_sequence=SERIES_PALETTE,
        labels={"scenario_label": "Escenario", "cantidad": "Alertas", "tipo_alerta": "Tipo"},
    )
    fig.update_traces(
        textposition="inside",
        textfont=dict(family=PLOT_FONT, size=11, color=BRAND["paper"]),
        marker_line_width=0,
    )

    return apply_brand_layout(fig, "Alertas operativas por escenario")


def create_alert_count_comparison_chart(kpis_summary: pd.DataFrame) -> Any:
    '''Alertas promedio por escenario (a partir de kpis_summary).'''

    if not has_plotly() or kpis_summary.empty:
        return None

    if not {"scenario", "alert_count"}.issubset(kpis_summary.columns):
        return None

    df = kpis_summary.copy()
    df["alert_count"] = pd.to_numeric(df["alert_count"], errors="coerce").fillna(0)
    df["scenario_label"] = df["scenario"].apply(get_scenario_label)
    df["color"] = df["scenario"].apply(get_scenario_color)

    fig = go.Figure(
        go.Bar(
            x=df["scenario_label"],
            y=df["alert_count"],
            marker_color=df["color"].tolist(),
            text=[f"{v:.1f}" for v in df["alert_count"]],
            textposition="outside",
            textfont=dict(family=PLOT_FONT, size=11, color=BRAND["ink"]),
            hovertemplate="<b>%{x}</b><br>%{y:.2f} alertas<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="Alertas promedio")

    return apply_brand_layout(fig, "Alertas operativas por escenario")


def create_replanning_count_comparison_chart(kpis_summary: pd.DataFrame) -> Any:
    if not has_plotly() or kpis_summary.empty:
        return None

    if not {"scenario", "replanning_count"}.issubset(kpis_summary.columns):
        return None

    df = kpis_summary.copy()
    df["replanning_count"] = pd.to_numeric(df["replanning_count"], errors="coerce").fillna(0)
    df["scenario_label"] = df["scenario"].apply(get_scenario_label)
    df["color"] = df["scenario"].apply(get_scenario_color)

    fig = go.Figure(
        go.Bar(
            x=df["scenario_label"],
            y=df["replanning_count"],
            marker_color=df["color"].tolist(),
            text=[f"{v:.1f}" for v in df["replanning_count"]],
            textposition="outside",
            textfont=dict(family=PLOT_FONT, size=11, color=BRAND["ink"]),
            hovertemplate="<b>%{x}</b><br>%{y:.2f} replanificaciones<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="Replanificaciones aplicadas")

    return apply_brand_layout(fig, "Replanificaciones por escenario")


def create_vehicle_route_duration_chart(vehicle_summary: pd.DataFrame) -> Any:
    if not has_plotly() or vehicle_summary.empty:
        return None

    if not {"vehiculo_id", "duracion_ruta_sim_min"}.issubset(vehicle_summary.columns):
        return None

    df = vehicle_summary.copy()
    if "scenario" not in df.columns:
        df["scenario"] = "escenario"

    grouped = df.groupby(["scenario", "vehiculo_id"], as_index=False).agg(
        duracion_ruta_sim_min=("duracion_ruta_sim_min", "mean")
    )
    grouped["scenario_label"] = grouped["scenario"].apply(get_scenario_label)

    scenarios = list(grouped["scenario"].unique())
    color_map = {get_scenario_label(s): get_scenario_color(s, i) for i, s in enumerate(scenarios)}

    fig = px.bar(
        grouped,
        x="vehiculo_id",
        y="duracion_ruta_sim_min",
        color="scenario_label",
        barmode="group",
        text="duracion_ruta_sim_min",
        color_discrete_map=color_map,
        labels={"vehiculo_id": "Vehículo", "duracion_ruta_sim_min": "Duración (min)", "scenario_label": "Escenario"},
    )
    fig.update_traces(
        texttemplate="%{text:.0f}",
        textposition="outside",
        textfont=dict(family=PLOT_FONT, size=11, color=BRAND["ink"]),
        marker_line_width=0,
    )

    return apply_brand_layout(fig, "Duración simulada por vehículo")


def create_replanning_chart(replans_df: pd.DataFrame) -> Any:
    if not has_plotly() or replans_df.empty:
        return None

    df = replans_df.copy()
    if "scenario" not in df.columns:
        df["scenario"] = "escenario"
    if "aprobada" not in df.columns:
        df["aprobada"] = False

    df["estado"] = np.where(df["aprobada"].astype(bool), "Aprobada", "Evaluada · no aprobada")
    df["scenario_label"] = df["scenario"].apply(get_scenario_label)

    grouped = df.groupby(["scenario_label", "estado"], as_index=False).size().rename(columns={"size": "cantidad"})

    fig = px.bar(
        grouped,
        x="scenario_label",
        y="cantidad",
        color="estado",
        barmode="group",
        text="cantidad",
        color_discrete_map={"Aprobada": BRAND["accent"], "Evaluada · no aprobada": BRAND["muted"]},
        labels={"scenario_label": "Escenario", "cantidad": "Cantidad", "estado": ""},
    )
    fig.update_traces(textposition="outside", marker_line_width=0)

    return apply_brand_layout(fig, "Evaluaciones de replanificación")


def create_kpi_indicator_cards(kpis_summary: pd.DataFrame, scenario_name: str = "dss_completo") -> dict[str, Any]:
    '''Devuelve indicadores Plotly tipo KPI card para un escenario dado.'''

    if not has_plotly() or kpis_summary.empty or "scenario" not in kpis_summary.columns:
        return {}

    scenario_df = kpis_summary[kpis_summary["scenario"] == scenario_name].copy()
    if scenario_df.empty:
        scenario_df = kpis_summary.iloc[[0]].copy()
    row = scenario_df.iloc[0]

    card_specs = {
        "card_otd":    ("OTD",            "otd_rate",            "%"),
        "card_otif":   ("OTIF",           "otif_rate",           "%"),
        "card_std":    ("Desv. estándar", "std_delivery_time",   " min"),
        "card_pti":    ("PTI",            "planning_time_index", ""),
        "card_alerts": ("Alertas",        "alert_count",         ""),
    }

    cards: dict[str, Any] = {}
    for card_name, (title, column, suffix) in card_specs.items():
        if column not in row.index:
            continue
        value = safe_numeric(row[column], default=0.0)

        fig = go.Figure(
            go.Indicator(
                mode="number",
                value=value,
                title={"text": f"<span style='color:{BRAND['muted']};font-size:13px;'>{title}</span>"},
                number={"suffix": suffix, "font": {"family": PLOT_FONT, "size": 36, "color": BRAND["ink"]}},
            )
        )
        fig.update_layout(
            height=160,
            margin=dict(l=8, r=8, t=24, b=8),
            paper_bgcolor=BRAND["paper"],
            plot_bgcolor=BRAND["paper"],
        )
        cards[card_name] = fig

    return cards


# ============================================================
# 8. MAPA FOLIUM PREMIUM
# ============================================================

# Escenas de tile aceptables: CartoDB Voyager (limpio y editorial).
TILE_URL = "https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png"
TILE_ATTRIBUTION = (
    '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> '
    'contributors &copy; <a href="https://carto.com/attributions">CARTO</a>'
)


def create_base_map() -> Any:
    if not has_folium():
        return None

    m = folium.Map(
        location=[
            float(VISUALIZATION_CONFIG.get("map_center_lat", DEPOT.latitud)),
            float(VISUALIZATION_CONFIG.get("map_center_lon", DEPOT.longitud)),
        ],
        zoom_start=int(VISUALIZATION_CONFIG.get("default_zoom_start", 11)),
        tiles=None,
        control_scale=True,
        zoom_control=True,
    )

    folium.TileLayer(
        tiles=TILE_URL,
        attr=TILE_ATTRIBUTION,
        name="LastMile · claro",
        overlay=False,
        control=False,
        max_zoom=20,
    ).add_to(m)

    return m


def _depot_html_icon() -> Any:
    '''DivIcon premium para el almacén — círculo negro con punto blanco.'''
    html = (
        f"<div style='"
        f"width:34px;height:34px;border-radius:50%;"
        f"background:{BRAND['ink']};color:{BRAND['paper']};"
        f"display:flex;align-items:center;justify-content:center;"
        f"box-shadow:0 6px 16px rgba(15,23,42,.30);"
        f"border:3px solid {BRAND['paper']};"
        f"font-family:{PLOT_FONT};font-weight:700;font-size:11px;letter-spacing:.05em;"
        f"'>🏠</div>"
    )
    return folium.DivIcon(html=html, icon_size=(34, 34), icon_anchor=(17, 17))


def _stop_html_icon(number: int, color: str, has_alert: bool = False) -> Any:
    '''DivIcon numerado tipo Apple Maps — círculo coloreado con número en blanco.'''
    border = BRAND["danger"] if has_alert else BRAND["paper"]
    ring = f"box-shadow:0 0 0 3px {BRAND['paper']}, 0 4px 10px rgba(15,23,42,.25);"
    if has_alert:
        ring = f"box-shadow:0 0 0 3px {BRAND['paper']}, 0 0 0 5px {BRAND['danger']}, 0 4px 10px rgba(185,28,28,.30);"

    html = (
        f"<div style='"
        f"width:30px;height:30px;border-radius:50%;"
        f"background:{color};color:{BRAND['paper']};"
        f"display:flex;align-items:center;justify-content:center;"
        f"{ring}"
        f"font-family:{PLOT_FONT};font-weight:700;font-size:12px;"
        f"'>{number}</div>"
    )
    return folium.DivIcon(html=html, icon_size=(30, 30), icon_anchor=(15, 15))


def add_depot_marker(route_map: Any) -> None:
    if route_map is None or not has_folium():
        return

    popup_html = f"""
    <div style="font-family:{PLOT_FONT};color:{BRAND['ink']};min-width:200px;">
      <div style="font-size:10px;letter-spacing:.08em;text-transform:uppercase;color:{BRAND['muted']};margin-bottom:4px;">Almacén</div>
      <div style="font-size:15px;font-weight:600;line-height:1.2;">{DEPOT.nombre}</div>
      <div style="font-size:12px;color:{BRAND['muted']};margin-top:2px;">{DEPOT.distrito} · {DEPOT.zona}</div>
      <div style="font-size:11px;color:{BRAND['muted']};margin-top:8px;">Lat {DEPOT.latitud} · Lon {DEPOT.longitud}</div>
    </div>
    """

    folium.Marker(
        location=[DEPOT.latitud, DEPOT.longitud],
        popup=folium.Popup(popup_html, max_width=280),
        tooltip=f"Almacén · {DEPOT.nombre}",
        icon=_depot_html_icon(),
    ).add_to(route_map)


def build_alert_lookup(alerts_df: pd.DataFrame) -> dict[tuple[str, str], list[str]]:
    lookup: dict[tuple[str, str], list[str]] = {}
    if alerts_df.empty or not {"vehiculo_id", "pedido_id"}.issubset(alerts_df.columns):
        return lookup

    for _, row in alerts_df.iterrows():
        vehicle = normalize_id(row.get("vehiculo_id")).upper()
        order = normalize_id(row.get("pedido_id")).upper()
        if not order:
            continue
        message = str(row.get("mensaje", row.get("tipo_alerta", "Alerta")))
        lookup.setdefault((vehicle, order), []).append(message)

    return lookup


def _stop_popup_html(row: pd.Series, vehicle: str, color: str, alert_messages: list[str]) -> str:
    '''Tarjeta HTML elegante para el popup de cada parada.'''
    pedido = row.get("pedido_id", "")
    distrito = row.get("distrito", "")
    zona = row.get("zona", "")
    direccion = row.get("direccion", "")
    cliente = row.get("cliente", "")
    vol = row.get("volumen_m3", "")
    vi = row.get("ventana_inicio", "")
    vf = row.get("ventana_fin", "")
    llegada = row.get("llegada_plan", "")
    estado = row.get("estado_plan", "")
    waze = row.get("waze_url", "")

    alert_block = ""
    if alert_messages:
        items = "".join(
            f"<li style='margin:0;padding:0;'>{m}</li>"
            for m in alert_messages[:3]
        )
        alert_block = (
            f"<div style='margin-top:10px;padding:8px 10px;background:#FEF3C7;border-left:3px solid {BRAND['warning']};border-radius:4px;'>"
            f"<div style='font-size:10px;letter-spacing:.08em;text-transform:uppercase;color:{BRAND['warning']};font-weight:600;margin-bottom:4px;'>Alertas</div>"
            f"<ul style='margin:0;padding-left:14px;font-size:11px;color:{BRAND['ink']};line-height:1.4;'>{items}</ul>"
            f"</div>"
        )

    waze_btn = ""
    if waze:
        waze_btn = (
            f"<a href='{waze}' target='_blank' style='"
            f"display:inline-block;margin-top:10px;padding:6px 12px;"
            f"background:{BRAND['ink']};color:{BRAND['paper']};"
            f"text-decoration:none;border-radius:6px;font-size:11px;font-weight:600;letter-spacing:.02em;"
            f"'>Abrir en Waze →</a>"
        )

    return f"""
    <div style="font-family:{PLOT_FONT};color:{BRAND['ink']};min-width:240px;">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
        <span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:{color};"></span>
        <span style="font-size:10px;letter-spacing:.08em;text-transform:uppercase;color:{BRAND['muted']};font-weight:600;">{vehicle} · {pedido}</span>
      </div>
      <div style="font-size:14px;font-weight:600;line-height:1.25;">{cliente or pedido}</div>
      <div style="font-size:12px;color:{BRAND['muted']};margin-top:2px;">{direccion}</div>
      <div style="font-size:11px;color:{BRAND['muted']};margin-top:1px;">{distrito} · {zona}</div>

      <div style="display:flex;gap:14px;margin-top:10px;font-size:11px;">
        <div>
          <div style="color:{BRAND['muted']};text-transform:uppercase;letter-spacing:.06em;font-size:9px;">Ventana</div>
          <div style="color:{BRAND['ink']};font-weight:600;">{vi} – {vf}</div>
        </div>
        <div>
          <div style="color:{BRAND['muted']};text-transform:uppercase;letter-spacing:.06em;font-size:9px;">Llegada plan</div>
          <div style="color:{BRAND['ink']};font-weight:600;">{llegada}</div>
        </div>
        <div>
          <div style="color:{BRAND['muted']};text-transform:uppercase;letter-spacing:.06em;font-size:9px;">Volumen</div>
          <div style="color:{BRAND['ink']};font-weight:600;">{vol} m³</div>
        </div>
      </div>

      {alert_block}
      {waze_btn}
    </div>
    """


def create_route_map(
    routes_df: pd.DataFrame,
    alerts_df: pd.DataFrame | None = None,
    title: str = "Mapa de rutas",
) -> Any:
    '''
    Construye un mapa Folium premium con:
    - tiles CartoDB Voyager (limpio, blanco-cálido);
    - almacén con DivIcon redondo negro;
    - paradas numeradas por orden de visita, color por vehículo;
    - rutas dibujadas con AntPath animada (línea fluida);
    - popups con tarjeta de información + acceso rápido a Waze;
    - LayerControl para encender/apagar vehículos.
    '''

    if not has_folium():
        return None

    routes = clean_route_coordinates(routes_df)
    if routes.empty:
        return create_base_map()

    routes = ensure_waze_column(routes)

    alerts = alerts_df.copy() if alerts_df is not None and not alerts_df.empty else pd.DataFrame()
    alert_lookup = build_alert_lookup(alerts)

    route_map = create_base_map()

    if bool(VISUALIZATION_CONFIG.get("show_depot_marker", True)):
        add_depot_marker(route_map)

    vehicle_ids = sorted(routes["vehiculo_id"].astype(str).unique().tolist())

    for index, vehicle_id in enumerate(vehicle_ids):
        vehicle_route = routes[routes["vehiculo_id"].astype(str) == vehicle_id].copy()
        if "orden_ruta" in vehicle_route.columns:
            vehicle_route = vehicle_route.sort_values("orden_ruta")

        color = SERIES_PALETTE[index % len(SERIES_PALETTE)]
        feature_group = folium.FeatureGroup(name=f"Vehículo {vehicle_id}", show=True)

        coordinates: list[list[float]] = [[DEPOT.latitud, DEPOT.longitud]]
        coordinates.extend(vehicle_route[["latitud", "longitud"]].values.tolist())

        # Línea animada (AntPath) si está disponible; fallback a PolyLine.
        if bool(VISUALIZATION_CONFIG.get("show_vehicle_routes", True)) and len(coordinates) >= 2:
            if AntPath is not None:
                AntPath(
                    locations=coordinates,
                    color=color,
                    weight=4,
                    opacity=0.85,
                    delay=900,
                    dash_array=[12, 22],
                    pulse_color=BRAND["paper"],
                    tooltip=f"Ruta · Vehículo {vehicle_id}",
                ).add_to(feature_group)
            else:
                folium.PolyLine(
                    locations=coordinates,
                    color=color,
                    weight=4,
                    opacity=0.8,
                    tooltip=f"Ruta · Vehículo {vehicle_id}",
                ).add_to(feature_group)

        # Marcadores numerados por orden de visita.
        if bool(VISUALIZATION_CONFIG.get("show_order_markers", True)):
            for stop_idx, (_, row) in enumerate(vehicle_route.iterrows(), start=1):
                pedido_id = normalize_id(row.get("pedido_id")).upper()
                vehicle = normalize_id(row.get("vehiculo_id")).upper()
                alert_messages = alert_lookup.get((vehicle, pedido_id), [])
                has_alert = len(alert_messages) > 0

                folium.Marker(
                    location=[row["latitud"], row["longitud"]],
                    popup=folium.Popup(
                        _stop_popup_html(row, vehicle, color, alert_messages),
                        max_width=320,
                    ),
                    tooltip=f"{vehicle} · {stop_idx}. {pedido_id}",
                    icon=_stop_html_icon(stop_idx, color, has_alert=has_alert),
                ).add_to(feature_group)

        feature_group.add_to(route_map)

    folium.LayerControl(collapsed=True, position="topright").add_to(route_map)

    return route_map


# ============================================================
# 9. ORQUESTACIÓN
# ============================================================

def build_visualizations(
    routing_result_or_tables: Any = None,
    simulation_result_or_tables: Any = None,
    metrics_result_or_tables: Any = None,
) -> VisualizationResult:
    '''Construye gráficos, mapas y tablas a partir de los resultados del DSS.'''

    errors: list[str] = []
    warnings: list[str] = []
    info: list[str] = []

    if not has_plotly():
        warnings.append("Plotly no está disponible. No se podrán generar gráficos interactivos.")
    if not has_folium():
        warnings.append("Folium no está disponible. No se podrá generar el mapa de rutas.")

    routes_df, route_summary_df, unassigned_df = extract_routing_tables(routing_result_or_tables)
    order_results_df, vehicle_summary_df, alerts_df, replans_df = extract_simulation_tables(simulation_result_or_tables)
    kpis_by_iteration_df, kpis_summary_df, scenario_comparison_df, vehicle_metrics_df, order_metrics_df = extract_metrics_tables(metrics_result_or_tables)

    figures: dict[str, Any] = {}
    maps: dict[str, Any] = {}
    tables: dict[str, pd.DataFrame] = {}

    # Tablas
    if not routes_df.empty:
        tables["vista_operador"] = build_operator_table(routes_df)
        tables["vista_conductor"] = build_driver_view_table(routes_df)
        info.append("Tablas de operador y conductor generadas.")

    if not route_summary_df.empty:
        tables["resumen_rutas"] = route_summary_df.copy()

    if not unassigned_df.empty:
        tables["pedidos_no_asignados"] = unassigned_df.copy()

    if not alerts_df.empty:
        tables["alertas_supervisor"] = build_supervisor_alert_table(alerts_df, routes_df)
        info.append("Tabla de alertas del supervisor generada.")

    if not replans_df.empty:
        tables["replanificaciones"] = build_replanning_table(replans_df)

    if not kpis_summary_df.empty:
        tables["kpis_resumen"] = kpis_summary_df.copy()

    if not scenario_comparison_df.empty:
        tables["comparacion_escenarios"] = scenario_comparison_df.copy()

    if not vehicle_metrics_df.empty:
        tables["metricas_vehiculos"] = vehicle_metrics_df.copy()

    if not order_metrics_df.empty:
        tables["metricas_pedidos"] = order_metrics_df.copy()

    # Gráficos
    if has_plotly():
        if (chart := create_service_level_chart(kpis_summary_df)) is not None:
            figures["cumplimiento_servicio"] = chart
        if (chart := create_variability_chart(kpis_summary_df)) is not None:
            figures["variabilidad_operativa"] = chart
        if (chart := create_scenario_improvement_chart(scenario_comparison_df)) is not None:
            figures["mejora_escenarios"] = chart

        alerts_chart = create_alert_count_comparison_chart(kpis_summary_df) or create_alerts_chart(alerts_df)
        if alerts_chart is not None:
            figures["alertas_operativas"] = alerts_chart

        duration_source_df = vehicle_metrics_df if not vehicle_metrics_df.empty else vehicle_summary_df
        if (chart := create_vehicle_route_duration_chart(duration_source_df)) is not None:
            figures["duracion_vehiculos"] = chart

        replanning_chart = create_replanning_count_comparison_chart(kpis_summary_df) or create_replanning_chart(replans_df)
        if replanning_chart is not None:
            figures["replanificaciones"] = replanning_chart

        figures.update(create_kpi_indicator_cards(kpis_summary_df, scenario_name="dss_completo"))
        info.append(f"Gráficos generados: {len(figures)}.")

    # Mapa
    if has_folium() and not routes_df.empty:
        route_map = create_route_map(routes_df, alerts_df=alerts_df)
        if route_map is not None:
            maps["mapa_rutas"] = route_map
            info.append("Mapa de rutas generado.")

    if not figures and not maps and not tables:
        errors.append("No se pudo generar ninguna visualización. Verifica las tablas de entrada.")

    return VisualizationResult(
        figures=figures,
        maps=maps,
        tables=tables,
        errors=errors,
        warnings=warnings,
        info=info,
    )


# ============================================================
# 10. EXPORTACIÓN
# ============================================================

def save_visualization_outputs(
    result: VisualizationResult,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    '''Guarda gráficos Plotly, mapas Folium y tablas CSV en disco.'''

    ensure_project_directories()

    if output_dir is None:
        output_dir = OUTPUT_SUBDIRS["maps"]

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: dict[str, Path] = {}

    for name, fig in result.figures.items():
        if fig is None:
            continue
        path = output_dir / f"{name}.html"
        try:
            fig.write_html(path)
            saved_paths[name] = path
        except Exception as exc:
            result.warnings.append(f"No se pudo guardar el gráfico {name}: {exc}")

    for name, route_map in result.maps.items():
        if route_map is None:
            continue
        path = output_dir / f"{name}.html"
        try:
            route_map.save(str(path))
            saved_paths[name] = path
        except Exception as exc:
            result.warnings.append(f"No se pudo guardar el mapa {name}: {exc}")

    table_output_dir = OUTPUT_SUBDIRS["maps"] / "tables"
    table_output_dir.mkdir(parents=True, exist_ok=True)

    for name, table in result.tables.items():
        if table is None or table.empty:
            continue
        path = table_output_dir / f"{name}.csv"
        try:
            table.to_csv(path, index=False, encoding="utf-8-sig")
            saved_paths[f"tabla_{name}"] = path
        except Exception as exc:
            result.warnings.append(f"No se pudo guardar la tabla {name}: {exc}")

    result.saved_paths.update(saved_paths)
    return saved_paths


# ============================================================
# 11. REPORTE EN CONSOLA
# ============================================================

def format_visualization_report(result: VisualizationResult) -> str:
    lines: list[str] = []

    if result.errors:
        lines.append("ERRORES:")
        lines.extend(f"  - {e}" for e in result.errors)
    if result.warnings:
        lines.append("ADVERTENCIAS:")
        lines.extend(f"  - {w}" for w in result.warnings)
    if result.info:
        lines.append("INFO:")
        lines.extend(f"  - {m}" for m in result.info)

    lines.append("")
    lines.append(f"Gráficos Plotly: {len(result.figures)}")
    for name in result.figures:
        lines.append(f"  - {name}")

    lines.append("")
    lines.append(f"Mapas Folium: {len(result.maps)}")
    for name in result.maps:
        lines.append(f"  - {name}")

    lines.append("")
    lines.append(f"Tablas: {len(result.tables)}")
    for name, table in result.tables.items():
        lines.append(f"  - {name}: {len(table)} filas, {len(table.columns)} columnas")

    if result.saved_paths:
        lines.append("")
        lines.append("Archivos guardados:")
        for name, path in result.saved_paths.items():
            lines.append(f"  - {name}: {path}")

    return "\n".join(lines)


def print_visualization_report(result: VisualizationResult) -> None:
    print(format_visualization_report(result))


# ============================================================
# 12. PRUEBA DIRECTA
# ============================================================

if __name__ == "__main__":
    from data import create_example_templates, load_dss_data
    from clustering import run_clustering
    from routing import plan_routes
    from simulation import run_simulation
    from metrics import run_scenario_evaluation

    ensure_project_directories()
    create_example_templates(overwrite=False)
    dss_data = load_dss_data(raise_on_errors=False)
    clustering_result = run_clustering(dss_data)

    if not clustering_result.is_valid:
        print("Clustering no produjo resultados válidos.")
    else:
        routing_result = plan_routes(
            data_or_df=dss_data,
            pedidos_df=clustering_result.pedidos_clusterizados,
            scenario_name="dss_completo",
        )

        if not routing_result.is_valid:
            print("Routing no produjo rutas válidas.")
        else:
            simulation_result = run_simulation(
                data=dss_data,
                routing_result_or_routes=routing_result,
                scenario_name="dss_completo",
                iterations=1,
            )

            metrics_result = run_scenario_evaluation(
                data=dss_data,
                clustering_result=clustering_result,
                scenarios=["base", "dss_planificacion", "dss_completo"],
                iterations=3,
            )

            visualization_result = build_visualizations(
                routing_result_or_tables=routing_result,
                simulation_result_or_tables=simulation_result,
                metrics_result_or_tables=metrics_result,
            )

            saved = save_visualization_outputs(visualization_result)
            visualization_result.saved_paths.update(saved)
            print_visualization_report(visualization_result)
