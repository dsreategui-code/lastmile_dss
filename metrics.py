from __future__ import annotations

'''
metrics.py
Módulo de indicadores y evaluación del desempeño para el DSS de última milla.

Este archivo transforma los resultados generados por simulation.py en KPIs
formales para evaluar el desempeño operativo del DSS.

Responsabilidades principales:
1. Calcular KPIs por escenario e iteración.
2. Calcular KPIs agregados por escenario.
3. Comparar escenario base vs DSS con planificación vs DSS completo.
4. Medir variabilidad, cumplimiento, puntualidad, alertas y replanificación.
5. Generar tablas limpias para dashboards y análisis académico.
6. Exportar resultados en outputs/metrics/.
7. Ejecutar una prueba integral con los tres escenarios del DSS.

Los KPIs calculados están alineados con el artefacto:
- Desviación estándar de tiempos de entrega.
- Coeficiente de variación.
- Planning Time Index.
- Cumplimiento de ventanas horarias.
- On Time Delivery.
- On Time In Full.
- Desviación ETA vs llegada simulada.
- Tasa de éxito en primer intento.
- Cantidad de alertas operativas.
- Replanificaciones aplicadas.
'''

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    KPI_CONFIG,
    OUTPUT_SUBDIRS,
    SCENARIOS,
    SIMULATION,
    ensure_project_directories,
)


# ============================================================
# 1. ESTRUCTURA DE RESULTADO DEL MÓDULO
# ============================================================

@dataclass
class MetricsResult:
    '''
    Contenedor principal de resultados del módulo metrics.py.

    kpis_by_iteration:
        KPIs calculados por cada escenario e iteración.

    kpis_summary:
        KPIs agregados por escenario.

    scenario_comparison:
        Comparación del escenario base contra los escenarios DSS.

    vehicle_metrics:
        Indicadores agregados por vehículo.

    order_metrics:
        Tabla limpia de resultados por pedido con columnas útiles para análisis.

    errors:
        Errores críticos.

    warnings:
        Advertencias del proceso.

    info:
        Mensajes informativos.
    '''

    kpis_by_iteration: pd.DataFrame = field(default_factory=pd.DataFrame)
    kpis_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    scenario_comparison: pd.DataFrame = field(default_factory=pd.DataFrame)
    vehicle_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    order_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        '''Devuelve True si existen errores críticos.'''
        return bool(self.errors)

    @property
    def is_valid(self) -> bool:
        '''Devuelve True si se generaron KPIs utilizables.'''
        return not self.has_errors and not self.kpis_by_iteration.empty


# ============================================================
# 2. CONFIGURACIÓN DE KPIs
# ============================================================

'''
Este diccionario define cómo se interpreta cada KPI para la comparación.
direction:
    higher_is_better -> mayor valor es mejor.
    lower_is_better  -> menor valor es mejor.
    context_dependent -> depende del análisis; no se calcula mejora porcentual directa.
'''
METRIC_DEFINITIONS: dict[str, dict[str, Any]] = {
    "pedidos_simulados": {
        "label": "Pedidos simulados",
        "unit": "pedidos",
        "direction": "context_dependent",
    },
    "pedidos_entregados": {
        "label": "Pedidos entregados",
        "unit": "pedidos",
        "direction": "higher_is_better",
    },
    "pedidos_fallidos": {
        "label": "Pedidos fallidos",
        "unit": "pedidos",
        "direction": "lower_is_better",
    },
    "std_delivery_time": {
        "label": "Desviación estándar de tiempos de entrega",
        "unit": "min",
        "direction": "lower_is_better",
    },
    "avg_delivery_time": {
        "label": "Tiempo promedio de entrega",
        "unit": "min",
        "direction": "lower_is_better",
    },
    "coefficient_variation": {
        "label": "Coeficiente de variación",
        "unit": "%",
        "direction": "lower_is_better",
    },
    "planning_time_index": {
        "label": "Planning Time Index",
        "unit": "ratio",
        "direction": "lower_is_better",
    },
    "window_compliance_rate": {
        "label": "Cumplimiento de ventanas horarias",
        "unit": "%",
        "direction": "higher_is_better",
    },
    "otd_rate": {
        "label": "On Time Delivery",
        "unit": "%",
        "direction": "higher_is_better",
    },
    "otif_rate": {
        "label": "On Time In Full",
        "unit": "%",
        "direction": "higher_is_better",
    },
    "eta_deviation_avg": {
        "label": "Desviación promedio ETA vs llegada simulada",
        "unit": "min",
        "direction": "lower_is_better",
    },
    "eta_deviation_abs_avg": {
        "label": "Desviación absoluta promedio ETA vs llegada simulada",
        "unit": "min",
        "direction": "lower_is_better",
    },
    "first_attempt_success_rate": {
        "label": "Tasa de éxito en primer intento",
        "unit": "%",
        "direction": "higher_is_better",
    },
    "avg_tardiness_min": {
        "label": "Tardanza promedio",
        "unit": "min",
        "direction": "lower_is_better",
    },
    "max_tardiness_min": {
        "label": "Tardanza máxima",
        "unit": "min",
        "direction": "lower_is_better",
    },
    "incident_rate": {
        "label": "Tasa de incidencias",
        "unit": "%",
        "direction": "lower_is_better",
    },
    "alert_count": {
        "label": "Cantidad de alertas operativas",
        "unit": "alertas",
        "direction": "lower_is_better",
    },
    "safety_alert_count": {
        "label": "Alertas de seguridad",
        "unit": "alertas",
        "direction": "lower_is_better",
    },
    "replanning_count": {
        "label": "Replanificaciones aplicadas",
        "unit": "replanes",
        "direction": "context_dependent",
    },
    "avg_route_duration_min": {
        "label": "Duración promedio de ruta",
        "unit": "min",
        "direction": "lower_is_better",
    },
    "total_route_duration_min": {
        "label": "Duración total de rutas",
        "unit": "min",
        "direction": "lower_is_better",
    },
}


# ============================================================
# 3. FUNCIONES AUXILIARES
# ============================================================

def safe_numeric(value: Any, default: float = 0.0) -> float:
    '''
    Convierte un valor a número.

    Si no se puede convertir, devuelve default.
    '''

    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    '''
    Divide de forma segura.

    Evita errores por división entre cero.
    '''

    numerator = safe_numeric(numerator, default=0.0)
    denominator = safe_numeric(denominator, default=0.0)

    if denominator == 0:
        return default

    return numerator / denominator


def normalize_id(value: Any) -> str:
    '''Normaliza identificadores de escenarios, vehículos o pedidos.'''

    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def as_bool_series(series: pd.Series) -> pd.Series:
    '''
    Convierte una serie a valores booleanos.

    Sirve para columnas como exito_primer_intento o incidencia.
    '''

    if series.empty:
        return series.astype(bool)

    if series.dtype == bool:
        return series.fillna(False)

    return series.astype(str).str.strip().str.lower().isin(
        {"true", "verdadero", "si", "sí", "1", "yes", "y"}
    )


def get_group_value(df: pd.DataFrame, column: str, default: Any = None) -> Any:
    '''
    Obtiene el primer valor de una columna dentro de un DataFrame.

    Es útil cuando un grupo corresponde a un escenario e iteración.
    '''

    if column not in df.columns or df.empty:
        return default

    value = df[column].iloc[0]
    return default if pd.isna(value) else value


def get_metric_label(metric_name: str) -> str:
    '''Devuelve la etiqueta académica de un KPI.'''

    if metric_name in METRIC_DEFINITIONS:
        return METRIC_DEFINITIONS[metric_name]["label"]

    if metric_name in KPI_CONFIG:
        return KPI_CONFIG[metric_name].get("label", metric_name)

    return metric_name


def get_metric_unit(metric_name: str) -> str:
    '''Devuelve la unidad de medida de un KPI.'''

    if metric_name in METRIC_DEFINITIONS:
        return METRIC_DEFINITIONS[metric_name]["unit"]

    if metric_name in KPI_CONFIG:
        return KPI_CONFIG[metric_name].get("unit", "")

    return ""


def get_metric_direction(metric_name: str) -> str:
    '''Devuelve la dirección de mejora de un KPI.'''

    if metric_name in METRIC_DEFINITIONS:
        return METRIC_DEFINITIONS[metric_name]["direction"]

    if metric_name in KPI_CONFIG:
        return KPI_CONFIG[metric_name].get("direction", "context_dependent")

    return "context_dependent"


def round_metric(value: Any, decimals: int = 2) -> float:
    '''Redondea un indicador numérico de forma segura.'''

    numeric_value = safe_numeric(value, default=np.nan)

    if pd.isna(numeric_value):
        return np.nan

    return round(float(numeric_value), decimals)


# ============================================================
# 4. EXTRACCIÓN DE TABLAS DE SIMULACIÓN
# ============================================================

def extract_simulation_tables(simulation_result_or_tables: Any) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    '''
    Extrae las tablas necesarias para calcular KPIs.

    Puede recibir:
    - un SimulationResult generado por simulation.py;
    - un diccionario con DataFrames;
    - directamente un DataFrame de resultados por pedido.

    Devuelve:
        order_results, vehicle_summary, alerts, replanning_evaluations, warnings
    '''

    warnings: list[str] = []

    if isinstance(simulation_result_or_tables, pd.DataFrame):
        warnings.append("Se recibió solo resultados por pedido. Algunos KPIs de alertas o vehículos podrían quedar en cero.")
        return simulation_result_or_tables.copy(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), warnings

    if isinstance(simulation_result_or_tables, dict):
        order_results = simulation_result_or_tables.get("order_results", pd.DataFrame()).copy()
        vehicle_summary = simulation_result_or_tables.get("vehicle_summary", pd.DataFrame()).copy()
        alerts = simulation_result_or_tables.get("alerts", pd.DataFrame()).copy()
        replans = simulation_result_or_tables.get("replanning_evaluations", pd.DataFrame()).copy()
        return order_results, vehicle_summary, alerts, replans, warnings

    if hasattr(simulation_result_or_tables, "order_results"):
        order_results = simulation_result_or_tables.order_results.copy()
        vehicle_summary = (
            simulation_result_or_tables.vehicle_summary.copy()
            if hasattr(simulation_result_or_tables, "vehicle_summary")
            else pd.DataFrame()
        )
        alerts = (
            simulation_result_or_tables.alerts.copy()
            if hasattr(simulation_result_or_tables, "alerts")
            else pd.DataFrame()
        )
        replans = (
            simulation_result_or_tables.replanning_evaluations.copy()
            if hasattr(simulation_result_or_tables, "replanning_evaluations")
            else pd.DataFrame()
        )
        return order_results, vehicle_summary, alerts, replans, warnings

    return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), [
        "Entrada no reconocida para cálculo de métricas."
    ]


def clean_order_results(order_results: pd.DataFrame) -> pd.DataFrame:
    '''
    Limpia y normaliza la tabla de resultados por pedido.

    Esta tabla es la base principal para calcular los KPIs.
    '''

    if order_results is None or order_results.empty:
        return pd.DataFrame()

    df = order_results.copy()

    if "scenario" not in df.columns:
        df["scenario"] = "escenario"

    if "iteration" not in df.columns:
        df["iteration"] = 1

    df["scenario"] = df["scenario"].apply(normalize_id)
    df["iteration"] = pd.to_numeric(df["iteration"], errors="coerce").fillna(1).astype(int)

    numeric_columns = [
        "llegada_plan_min",
        "llegada_sim_min",
        "inicio_servicio_sim_min",
        "fin_servicio_sim_min",
        "tiempo_viaje_base_min",
        "tiempo_viaje_sim_min",
        "tiempo_espera_min",
        "tiempo_servicio_sim_min",
        "tiempo_incidencia_min",
        "tiempo_total_atencion_min",
        "tardanza_min",
        "delay_vs_eta_min",
        "delay_vs_salida_plan_min",
        "tiempo_entrega_desde_inicio_min",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0.0)

    if "estado_entrega" not in df.columns:
        df["estado_entrega"] = "entregado"

    if "estado_ventana" not in df.columns:
        df["estado_ventana"] = "sin_dato"

    if "exito_primer_intento" not in df.columns:
        df["exito_primer_intento"] = (
            (df["estado_entrega"].astype(str).str.lower() == "entregado")
            & (df["estado_ventana"].astype(str).str.lower() == "dentro_ventana")
        )
    else:
        df["exito_primer_intento"] = as_bool_series(df["exito_primer_intento"])

    if "incidencia" not in df.columns:
        df["incidencia"] = False
    else:
        df["incidencia"] = as_bool_series(df["incidencia"])

    return df


def clean_vehicle_summary(vehicle_summary: pd.DataFrame) -> pd.DataFrame:
    '''
    Limpia la tabla de resumen por vehículo.
    '''

    if vehicle_summary is None or vehicle_summary.empty:
        return pd.DataFrame()

    df = vehicle_summary.copy()

    if "scenario" not in df.columns:
        df["scenario"] = "escenario"

    if "iteration" not in df.columns:
        df["iteration"] = 1

    df["scenario"] = df["scenario"].apply(normalize_id)
    df["iteration"] = pd.to_numeric(df["iteration"], errors="coerce").fillna(1).astype(int)

    numeric_columns = [
        "pedidos_planificados",
        "pedidos_entregados",
        "pedidos_fallidos",
        "duracion_ruta_sim_min",
        "tiempo_viaje_total_sim_min",
        "tiempo_servicio_total_sim_min",
        "tiempo_espera_total_min",
        "tiempo_incidencia_total_min",
        "alertas_generadas",
        "replanificaciones_aplicadas",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0.0)

    return df


def clean_alerts(alerts: pd.DataFrame) -> pd.DataFrame:
    '''
    Limpia la tabla de alertas operativas.
    '''

    if alerts is None or alerts.empty:
        return pd.DataFrame()

    df = alerts.copy()

    if "scenario" not in df.columns:
        df["scenario"] = "escenario"

    if "iteration" not in df.columns:
        df["iteration"] = 1

    df["scenario"] = df["scenario"].apply(normalize_id)
    df["iteration"] = pd.to_numeric(df["iteration"], errors="coerce").fillna(1).astype(int)

    if "tipo_alerta" not in df.columns:
        df["tipo_alerta"] = "sin_tipo"

    if "nivel_alerta" not in df.columns:
        df["nivel_alerta"] = "informativa"

    return df


def clean_replans(replans: pd.DataFrame) -> pd.DataFrame:
    '''
    Limpia la tabla de evaluaciones de replanificación.
    '''

    if replans is None or replans.empty:
        return pd.DataFrame()

    df = replans.copy()

    if "scenario" not in df.columns:
        df["scenario"] = "escenario"

    if "iteration" not in df.columns:
        df["iteration"] = 1

    df["scenario"] = df["scenario"].apply(normalize_id)
    df["iteration"] = pd.to_numeric(df["iteration"], errors="coerce").fillna(1).astype(int)

    if "aprobada" not in df.columns:
        df["aprobada"] = False
    else:
        df["aprobada"] = as_bool_series(df["aprobada"])

    if "cambio_secuencia" not in df.columns:
        df["cambio_secuencia"] = False
    else:
        df["cambio_secuencia"] = as_bool_series(df["cambio_secuencia"])

    return df


# ============================================================
# 5. CÁLCULO DE KPIs POR ITERACIÓN
# ============================================================

def calculate_single_iteration_kpis(
    order_group: pd.DataFrame,
    vehicle_summary: pd.DataFrame,
    alerts: pd.DataFrame,
    replans: pd.DataFrame,
) -> dict[str, Any]:
    '''
    Calcula los KPIs de un escenario en una iteración.

    Ajuste metodológico:
    La variabilidad principal ya no se calcula sobre el tiempo absoluto desde
    el inicio de ruta, porque ese valor depende mucho de la ventana horaria y
    del orden de atención. En su lugar, se calcula sobre la desviación absoluta
    entre la ETA planificada y la llegada simulada.

    Esto permite medir mejor la estabilidad del DSS frente al plan operativo.
    '''

    scenario = get_group_value(order_group, "scenario", "escenario")
    iteration = int(get_group_value(order_group, "iteration", 1))

    total_orders = int(len(order_group))
    delivered_orders = int((order_group["estado_entrega"].astype(str).str.lower() == "entregado").sum())
    failed_orders = int((order_group["estado_entrega"].astype(str).str.lower() == "fallido").sum())

    on_time_orders = int(
        (
            (order_group["estado_entrega"].astype(str).str.lower() == "entregado")
            & (order_group["estado_ventana"].astype(str).str.lower() == "dentro_ventana")
        ).sum()
    )

    full_orders = delivered_orders

    otif_orders = int(
        (
            (order_group["estado_entrega"].astype(str).str.lower() == "entregado")
            & (order_group["estado_ventana"].astype(str).str.lower() == "dentro_ventana")
        ).sum()
    )

    first_attempt_success = int(order_group["exito_primer_intento"].fillna(False).sum())

    # ------------------------------------------------------------
    # Variabilidad operativa principal del DSS
    # ------------------------------------------------------------
    # Se mide el tiempo operativo por entrega:
    # tiempo de viaje simulado + tiempo de servicio simulado + incidencia.
    #
    # Este enfoque es más adecuado para el artefacto porque mide la variabilidad
    # del proceso logístico real, sin castigar al DSS por llegar temprano y esperar
    # hasta la apertura de la ventana horaria.
    required_operational_columns = {
        "tiempo_viaje_sim_min",
        "tiempo_servicio_sim_min",
        "tiempo_incidencia_min",
    }

    if required_operational_columns.issubset(order_group.columns):
        operational_delivery_time = (
            order_group["tiempo_viaje_sim_min"]
            + order_group["tiempo_servicio_sim_min"]
            + order_group["tiempo_incidencia_min"]
        )
    elif {"tiempo_viaje_sim_min", "tiempo_servicio_sim_min"}.issubset(order_group.columns):
        operational_delivery_time = (
            order_group["tiempo_viaje_sim_min"]
            + order_group["tiempo_servicio_sim_min"]
        )
    else:
        operational_delivery_time = pd.Series(dtype=float)

    avg_delivery_time = (
        float(operational_delivery_time.mean())
        if not operational_delivery_time.empty
        else 0.0
    )

    std_delivery_time = (
        float(operational_delivery_time.std(ddof=0))
        if len(operational_delivery_time) > 1
        else 0.0
    )

    coefficient_variation = safe_divide(std_delivery_time, avg_delivery_time) * 100

    eta_deviation_avg = (
        float(order_group["delay_vs_eta_min"].mean())
        if "delay_vs_eta_min" in order_group.columns
        else 0.0
    )

    eta_deviation_abs_avg = (
        float(order_group["delay_vs_eta_min"].abs().mean())
        if "delay_vs_eta_min" in order_group.columns
        else 0.0
    )

    avg_tardiness = (
        float(order_group["tardanza_min"].mean())
        if "tardanza_min" in order_group.columns
        else 0.0
    )

    max_tardiness = (
        float(order_group["tardanza_min"].max())
        if "tardanza_min" in order_group.columns
        else 0.0
    )

    incident_count = (
        int(order_group["incidencia"].fillna(False).sum())
        if "incidencia" in order_group.columns
        else 0
    )

    # ------------------------------------------------------------
    # Planning Time Index ajustado
    # ------------------------------------------------------------
    # Antes se calculaba como percentil 95 del tiempo simulado dividido entre
    # promedio del tiempo base. Ahora se calcula por tramo:
    # tiempo_viaje_simulado / tiempo_viaje_base.
    # Esto permite comparar escenarios con rutas distintas de forma más justa.
    if {"tiempo_viaje_sim_min", "tiempo_viaje_base_min"}.issubset(order_group.columns):
        valid_travel = order_group[order_group["tiempo_viaje_base_min"] > 0].copy()

        if not valid_travel.empty:
            travel_ratio = valid_travel["tiempo_viaje_sim_min"] / valid_travel["tiempo_viaje_base_min"]
            planning_time_index = float(np.percentile(travel_ratio, 95))
        else:
            planning_time_index = 0.0
    else:
        planning_time_index = 0.0

    vehicle_filtered = pd.DataFrame()
    if not vehicle_summary.empty:
        vehicle_filtered = vehicle_summary[
            (vehicle_summary["scenario"] == scenario)
            & (vehicle_summary["iteration"] == iteration)
        ].copy()

    alert_filtered = pd.DataFrame()
    if not alerts.empty:
        alert_filtered = alerts[
            (alerts["scenario"] == scenario)
            & (alerts["iteration"] == iteration)
        ].copy()

    replans_filtered = pd.DataFrame()
    if not replans.empty:
        replans_filtered = replans[
            (replans["scenario"] == scenario)
            & (replans["iteration"] == iteration)
        ].copy()

    alert_count = int(len(alert_filtered))

    safety_alert_count = int(
        (alert_filtered["tipo_alerta"].astype(str).str.lower() == "seguridad").sum()
    ) if not alert_filtered.empty else 0

    critical_alert_count = int(
        (alert_filtered["nivel_alerta"].astype(str).str.lower() == "critica").sum()
    ) if not alert_filtered.empty else 0

    replanning_count = int(replans_filtered["aprobada"].fillna(False).sum()) if not replans_filtered.empty else 0
    replanning_evaluated_count = int(len(replans_filtered)) if not replans_filtered.empty else 0

    if not vehicle_filtered.empty and "duracion_ruta_sim_min" in vehicle_filtered.columns:
        avg_route_duration = float(vehicle_filtered["duracion_ruta_sim_min"].mean())
        total_route_duration = float(vehicle_filtered["duracion_ruta_sim_min"].sum())
    else:
        avg_route_duration = 0.0
        total_route_duration = 0.0

    return {
        "scenario": scenario,
        "iteration": iteration,
        "pedidos_simulados": total_orders,
        "pedidos_entregados": delivered_orders,
        "pedidos_fallidos": failed_orders,
        "pedidos_completos": full_orders,
        "pedidos_a_tiempo": on_time_orders,
        "pedidos_otif": otif_orders,
        "std_delivery_time": round_metric(std_delivery_time),
        "avg_delivery_time": round_metric(avg_delivery_time),
        "coefficient_variation": round_metric(coefficient_variation),
        "planning_time_index": round_metric(planning_time_index),
        "window_compliance_rate": round_metric(safe_divide(on_time_orders, total_orders) * 100),
        "otd_rate": round_metric(safe_divide(on_time_orders, total_orders) * 100),
        "otif_rate": round_metric(safe_divide(otif_orders, total_orders) * 100),
        "eta_deviation_avg": round_metric(eta_deviation_avg),
        "eta_deviation_abs_avg": round_metric(eta_deviation_abs_avg),
        "first_attempt_success_rate": round_metric(safe_divide(first_attempt_success, total_orders) * 100),
        "avg_tardiness_min": round_metric(avg_tardiness),
        "max_tardiness_min": round_metric(max_tardiness),
        "incident_count": incident_count,
        "incident_rate": round_metric(safe_divide(incident_count, total_orders) * 100),
        "alert_count": alert_count,
        "safety_alert_count": safety_alert_count,
        "critical_alert_count": critical_alert_count,
        "replanning_count": replanning_count,
        "replanning_evaluated_count": replanning_evaluated_count,
        "avg_route_duration_min": round_metric(avg_route_duration),
        "total_route_duration_min": round_metric(total_route_duration),
    }


def calculate_kpis_by_iteration(
    order_results: pd.DataFrame,
    vehicle_summary: pd.DataFrame,
    alerts: pd.DataFrame,
    replans: pd.DataFrame,
) -> pd.DataFrame:
    '''
    Calcula KPIs para cada combinación escenario + iteración.
    '''

    if order_results.empty:
        return pd.DataFrame()

    records: list[dict[str, Any]] = []

    grouped = order_results.groupby(["scenario", "iteration"], sort=True)

    for _, group in grouped:
        record = calculate_single_iteration_kpis(
            order_group=group,
            vehicle_summary=vehicle_summary,
            alerts=alerts,
            replans=replans,
        )
        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# 6. KPIs AGREGADOS POR ESCENARIO
# ============================================================

def summarize_kpis_by_scenario(kpis_by_iteration: pd.DataFrame) -> pd.DataFrame:
    '''
    Agrega los KPIs por escenario.

    Para cada KPI se calcula el promedio entre iteraciones.
    También se agregan desviaciones estándar de algunos indicadores clave.
    '''

    if kpis_by_iteration.empty:
        return pd.DataFrame()

    metric_columns = [
        column for column in kpis_by_iteration.columns
        if column not in {"scenario", "iteration"}
    ]

    aggregation: dict[str, list[str] | str] = {}

    for column in metric_columns:
        aggregation[column] = "mean"

    summary = (
        kpis_by_iteration
        .groupby("scenario", as_index=False)
        .agg(aggregation)
    )

    for column in metric_columns:
        if column in summary.columns:
            summary[column] = summary[column].apply(lambda value: round_metric(value))

    # Se agrega número de iteraciones ejecutadas por escenario.
    iterations_count = (
        kpis_by_iteration
        .groupby("scenario", as_index=False)
        .agg(iteraciones=("iteration", "nunique"))
    )

    summary = summary.merge(iterations_count, how="left", on="scenario")

    # Reordenamiento para que la tabla sea más clara.
    preferred_order = [
        "scenario",
        "iteraciones",
        "pedidos_simulados",
        "pedidos_entregados",
        "pedidos_fallidos",
        "window_compliance_rate",
        "otd_rate",
        "otif_rate",
        "first_attempt_success_rate",
        "std_delivery_time",
        "avg_delivery_time",
        "coefficient_variation",
        "planning_time_index",
        "eta_deviation_avg",
        "eta_deviation_abs_avg",
        "avg_tardiness_min",
        "max_tardiness_min",
        "incident_rate",
        "alert_count",
        "safety_alert_count",
        "critical_alert_count",
        "replanning_count",
        "avg_route_duration_min",
        "total_route_duration_min",
    ]

    existing_columns = [column for column in preferred_order if column in summary.columns]
    remaining_columns = [column for column in summary.columns if column not in existing_columns]

    return summary[existing_columns + remaining_columns]


# ============================================================
# 7. COMPARACIÓN ENTRE ESCENARIOS
# ============================================================

def calculate_improvement(
    base_value: float,
    scenario_value: float,
    direction: str,
) -> tuple[float | None, str]:
    '''
    Calcula la mejora porcentual respecto al escenario base.

    Para KPIs donde menor es mejor:
        mejora = (base - escenario) / base

    Para KPIs donde mayor es mejor:
        mejora = (escenario - base) / base

    Si el KPI es contextual, no se calcula mejora porcentual directa.
    '''

    base_value = safe_numeric(base_value, default=np.nan)
    scenario_value = safe_numeric(scenario_value, default=np.nan)

    if pd.isna(base_value) or pd.isna(scenario_value):
        return None, "sin_dato"

    if direction == "context_dependent":
        return None, "contextual"

    if base_value == 0:
        if scenario_value == 0:
            return 0.0, "sin_cambio"
        return None, "base_cero"

    if direction == "lower_is_better":
        improvement = (base_value - scenario_value) / abs(base_value) * 100
    elif direction == "higher_is_better":
        improvement = (scenario_value - base_value) / abs(base_value) * 100
    else:
        return None, "contextual"

    if improvement > 0:
        status = "mejora"
    elif improvement < 0:
        status = "empeora"
    else:
        status = "sin_cambio"

    return round_metric(improvement), status


def compare_scenarios(
    kpis_summary: pd.DataFrame,
    base_scenario: str = "base",
) -> pd.DataFrame:
    '''
    Compara cada escenario contra el escenario base.

    La salida queda en formato largo:
        KPI | valor base | valor escenario | mejora porcentual | estado
    '''

    if kpis_summary.empty:
        return pd.DataFrame()

    if base_scenario not in set(kpis_summary["scenario"]):
        return pd.DataFrame(
            [
                {
                    "mensaje": f"No se encontró el escenario base '{base_scenario}' para comparar."
                }
            ]
        )

    base_row = kpis_summary[kpis_summary["scenario"] == base_scenario].iloc[0]

    comparable_scenarios = [
        scenario for scenario in kpis_summary["scenario"].tolist()
        if scenario != base_scenario
    ]

    metric_columns = [
        column for column in kpis_summary.columns
        if column not in {"scenario", "iteraciones"}
    ]

    records: list[dict[str, Any]] = []

    for scenario in comparable_scenarios:
        scenario_row = kpis_summary[kpis_summary["scenario"] == scenario].iloc[0]

        for metric in metric_columns:
            base_value = safe_numeric(base_row.get(metric), default=np.nan)
            scenario_value = safe_numeric(scenario_row.get(metric), default=np.nan)
            direction = get_metric_direction(metric)

            improvement_pct, status = calculate_improvement(
                base_value=base_value,
                scenario_value=scenario_value,
                direction=direction,
            )

            records.append(
                {
                    "escenario_base": base_scenario,
                    "escenario_comparado": scenario,
                    "kpi": metric,
                    "indicador": get_metric_label(metric),
                    "unidad": get_metric_unit(metric),
                    "direccion_mejora": direction,
                    "valor_base": round_metric(base_value),
                    "valor_escenario": round_metric(scenario_value),
                    "diferencia_absoluta": round_metric(scenario_value - base_value),
                    "mejora_pct": improvement_pct,
                    "estado": status,
                }
            )

    return pd.DataFrame(records)


# ============================================================
# 8. MÉTRICAS POR VEHÍCULO Y POR PEDIDO
# ============================================================

def calculate_vehicle_metrics(vehicle_summary: pd.DataFrame) -> pd.DataFrame:
    '''
    Calcula indicadores agregados por vehículo y escenario.

    Sirve para revisar si una unidad concentra más demoras, alertas o
    replanificaciones.
    '''

    if vehicle_summary.empty:
        return pd.DataFrame()

    df = vehicle_summary.copy()

    required_columns = {"scenario", "vehiculo_id"}
    if not required_columns.issubset(df.columns):
        return pd.DataFrame()

    aggregation = {
        "pedidos_planificados": "mean",
        "pedidos_entregados": "mean",
        "pedidos_fallidos": "mean",
        "duracion_ruta_sim_min": "mean",
        "tiempo_viaje_total_sim_min": "mean",
        "tiempo_servicio_total_sim_min": "mean",
        "tiempo_espera_total_min": "mean",
        "tiempo_incidencia_total_min": "mean",
        "alertas_generadas": "mean",
        "replanificaciones_aplicadas": "mean",
    }

    existing_aggregation = {
        key: value for key, value in aggregation.items()
        if key in df.columns
    }

    metrics = (
        df
        .groupby(["scenario", "vehiculo_id"], as_index=False)
        .agg(existing_aggregation)
    )

    for column in metrics.columns:
        if column not in {"scenario", "vehiculo_id"}:
            metrics[column] = metrics[column].apply(lambda value: round_metric(value))

    return metrics


def build_order_metrics(order_results: pd.DataFrame) -> pd.DataFrame:
    '''
    Genera una tabla limpia por pedido para análisis posterior.

    Esta tabla conserva campos clave para visualizar o auditar los resultados.
    '''

    if order_results.empty:
        return pd.DataFrame()

    preferred_columns = [
        "iteration",
        "scenario",
        "vehiculo_id",
        "orden_plan",
        "orden_ejecucion",
        "pedido_id",
        "cluster",
        "zona",
        "distrito",
        "direccion",
        "ventana_inicio",
        "ventana_fin",
        "llegada_plan",
        "llegada_sim",
        "inicio_servicio_sim",
        "fin_servicio_sim",
        "tiempo_viaje_base_min",
        "tiempo_viaje_sim_min",
        "tiempo_espera_min",
        "tiempo_servicio_sim_min",
        "tiempo_incidencia_min",
        "estado_ventana",
        "tardanza_min",
        "estado_entrega",
        "exito_primer_intento",
        "nivel_seguridad",
        "incidencia",
        "tipo_incidencia",
        "delay_vs_eta_min",
        "tiempo_entrega_desde_inicio_min",
    ]

    existing_columns = [column for column in preferred_columns if column in order_results.columns]
    remaining_columns = [column for column in order_results.columns if column not in existing_columns]

    return order_results[existing_columns + remaining_columns].copy()


# ============================================================
# 9. FUNCIÓN PRINCIPAL DE CÁLCULO DE MÉTRICAS
# ============================================================

def calculate_metrics(simulation_result_or_tables: Any, base_scenario: str = "base") -> MetricsResult:
    '''
    Función principal del módulo.

    Recibe resultados de simulation.py y devuelve KPIs listos para análisis.
    '''

    order_results, vehicle_summary, alerts, replans, extraction_warnings = extract_simulation_tables(
        simulation_result_or_tables
    )

    warnings: list[str] = list(extraction_warnings)
    errors: list[str] = []
    info: list[str] = []

    order_results = clean_order_results(order_results)
    vehicle_summary = clean_vehicle_summary(vehicle_summary)
    alerts = clean_alerts(alerts)
    replans = clean_replans(replans)

    if order_results.empty:
        errors.append("No hay resultados por pedido para calcular KPIs.")
        return MetricsResult(errors=errors, warnings=warnings, info=info)

    kpis_by_iteration = calculate_kpis_by_iteration(
        order_results=order_results,
        vehicle_summary=vehicle_summary,
        alerts=alerts,
        replans=replans,
    )

    if kpis_by_iteration.empty:
        errors.append("No se pudieron calcular KPIs por iteración.")
        return MetricsResult(errors=errors, warnings=warnings, info=info)

    kpis_summary = summarize_kpis_by_scenario(kpis_by_iteration)
    scenario_comparison = compare_scenarios(kpis_summary, base_scenario=base_scenario)
    vehicle_metrics = calculate_vehicle_metrics(vehicle_summary)
    order_metrics = build_order_metrics(order_results)

    info.append(f"KPIs calculados para {kpis_by_iteration['scenario'].nunique()} escenario(s).")
    info.append(f"Iteraciones evaluadas: {len(kpis_by_iteration)}.")
    info.append("Métricas generadas correctamente.")

    return MetricsResult(
        kpis_by_iteration=kpis_by_iteration,
        kpis_summary=kpis_summary,
        scenario_comparison=scenario_comparison,
        vehicle_metrics=vehicle_metrics,
        order_metrics=order_metrics,
        errors=[],
        warnings=warnings,
        info=info,
    )


# ============================================================
# 10. EJECUCIÓN COMPARATIVA DE ESCENARIOS
# ============================================================

def run_scenario_evaluation(
    data: Any,
    clustering_result: Any,
    scenarios: list[str] | None = None,
    iterations: int = 3,
    seed: int | None = None,
) -> MetricsResult:
    '''
    Ejecuta una evaluación completa de escenarios.

    Esta función:
    1. Genera rutas para cada escenario.
    2. Simula cada escenario.
    3. Une los resultados.
    4. Calcula KPIs comparativos.

    Se usa principalmente para la prueba directa de metrics.py y luego puede ser
    llamada desde app.py.
    '''

    from routing import plan_routes
    from simulation import run_simulation

    selected_scenarios = scenarios or ["base", "dss_planificacion", "dss_completo"]
    base_seed = int(seed if seed is not None else SIMULATION.default_seed)

    all_order_results: list[pd.DataFrame] = []
    all_vehicle_summaries: list[pd.DataFrame] = []
    all_alerts: list[pd.DataFrame] = []
    all_replans: list[pd.DataFrame] = []

    errors: list[str] = []
    warnings: list[str] = []
    info: list[str] = []

    for scenario_name in selected_scenarios:
        if scenario_name not in SCENARIOS:
            warnings.append(f"Escenario no reconocido y omitido: {scenario_name}")
            continue

        if scenario_name == "base":
            pedidos_for_routing = data.pedidos_operativos
        else:
            pedidos_for_routing = clustering_result.pedidos_clusterizados

        routing_result = plan_routes(
            data_or_df=data,
            pedidos_df=pedidos_for_routing,
            scenario_name=scenario_name,
        )

        if not routing_result.is_valid:
            errors.append(f"No se pudieron generar rutas válidas para el escenario {scenario_name}.")
            errors.extend(routing_result.errors)
            warnings.extend(routing_result.warnings)
            continue

        simulation_result = run_simulation(
            data=data,
            routing_result_or_routes=routing_result,
            scenario_name=scenario_name,
            iterations=iterations,
            seed=base_seed,
        )

        if simulation_result.has_errors:
            errors.append(f"La simulación tuvo errores en el escenario {scenario_name}.")
            errors.extend(simulation_result.errors)
            warnings.extend(simulation_result.warnings)
            continue

        if not simulation_result.order_results.empty:
            all_order_results.append(simulation_result.order_results)

        if not simulation_result.vehicle_summary.empty:
            all_vehicle_summaries.append(simulation_result.vehicle_summary)

        if not simulation_result.alerts.empty:
            all_alerts.append(simulation_result.alerts)

        if not simulation_result.replanning_evaluations.empty:
            all_replans.append(simulation_result.replanning_evaluations)

        info.append(f"Escenario evaluado correctamente: {scenario_name}.")

    if errors:
        return MetricsResult(errors=errors, warnings=warnings, info=info)

    combined_tables = {
        "order_results": pd.concat(all_order_results, ignore_index=True) if all_order_results else pd.DataFrame(),
        "vehicle_summary": pd.concat(all_vehicle_summaries, ignore_index=True) if all_vehicle_summaries else pd.DataFrame(),
        "alerts": pd.concat(all_alerts, ignore_index=True) if all_alerts else pd.DataFrame(),
        "replanning_evaluations": pd.concat(all_replans, ignore_index=True) if all_replans else pd.DataFrame(),
    }

    metrics_result = calculate_metrics(
        simulation_result_or_tables=combined_tables,
        base_scenario="base",
    )

    metrics_result.info = info + metrics_result.info
    metrics_result.warnings = warnings + metrics_result.warnings

    return metrics_result


# ============================================================
# 11. EXPORTACIÓN DE RESULTADOS
# ============================================================

def save_metrics_outputs(
    result: MetricsResult,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    '''
    Guarda los resultados del módulo metrics.py en archivos CSV.

    Por defecto se guardan en:
        outputs/metrics/
    '''

    ensure_project_directories()

    if output_dir is None:
        output_dir = OUTPUT_SUBDIRS["metrics"]

    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: dict[str, Path] = {}

    files_to_save = {
        "kpis_por_iteracion": (result.kpis_by_iteration, "kpis_por_iteracion.csv"),
        "kpis_resumen": (result.kpis_summary, "kpis_resumen.csv"),
        "comparacion_escenarios": (result.scenario_comparison, "comparacion_escenarios.csv"),
        "metricas_vehiculos": (result.vehicle_metrics, "metricas_vehiculos.csv"),
        "metricas_pedidos": (result.order_metrics, "metricas_pedidos.csv"),
    }

    for key, (df, filename) in files_to_save.items():
        if df is not None and not df.empty:
            path = output_dir / filename
            df.to_csv(path, index=False, encoding="utf-8-sig")
            saved_paths[key] = path

    return saved_paths


# ============================================================
# 12. REPORTE EN CONSOLA
# ============================================================

def format_metrics_report(result: MetricsResult) -> str:
    '''
    Genera un reporte textual para consola o Streamlit.
    '''

    lines: list[str] = []

    if result.errors:
        lines.append("ERRORES:")
        for error in result.errors:
            lines.append(f"  - {error}")

    if result.warnings:
        lines.append("ADVERTENCIAS:")
        for warning in result.warnings:
            lines.append(f"  - {warning}")

    if result.info:
        lines.append("INFO:")
        for message in result.info:
            lines.append(f"  - {message}")

    if not result.kpis_summary.empty:
        lines.append("")
        lines.append("Resumen de KPIs por escenario:")
        lines.append(result.kpis_summary.to_string(index=False))

    if not result.scenario_comparison.empty and "kpi" in result.scenario_comparison.columns:
        lines.append("")
        lines.append("Comparación principal frente al escenario base:")

        key_metrics = [
            "std_delivery_time",
            "coefficient_variation",
            "planning_time_index",
            "window_compliance_rate",
            "otd_rate",
            "otif_rate",
            "first_attempt_success_rate",
            "alert_count",
            "replanning_count",
        ]

        comparison_preview = result.scenario_comparison[
            result.scenario_comparison["kpi"].isin(key_metrics)
        ].copy()

        preview_columns = [
            "escenario_comparado",
            "indicador",
            "valor_base",
            "valor_escenario",
            "mejora_pct",
            "estado",
        ]

        existing_columns = [column for column in preview_columns if column in comparison_preview.columns]
        lines.append(comparison_preview[existing_columns].to_string(index=False))

    return "\n".join(lines)


def print_metrics_report(result: MetricsResult) -> None:
    '''Imprime el reporte de métricas en consola.'''

    print(format_metrics_report(result))


# ============================================================
# 13. PRUEBA DIRECTA DEL MÓDULO
# ============================================================

if __name__ == "__main__":
    '''
    Permite probar este archivo ejecutando:
        python metrics.py

    Esta prueba:
    1. Crea/verifica plantillas de ejemplo.
    2. Carga datos con data.py.
    3. Ejecuta clustering.py.
    4. Genera rutas para tres escenarios.
    5. Simula cada escenario.
    6. Calcula KPIs comparativos.
    7. Guarda resultados en outputs/metrics/.

    Para que la prueba sea rápida, se usan 3 iteraciones por escenario.
    Más adelante, desde app.py, podremos usar 10, 20 o más iteraciones.
    '''

    from data import create_example_templates, load_dss_data
    from clustering import run_clustering

    ensure_project_directories()
    create_example_templates(overwrite=False)

    dss_data = load_dss_data(raise_on_errors=False)

    clustering_result = run_clustering(dss_data)

    if not clustering_result.is_valid:
        print("No se pudo continuar porque clustering.py no generó pedidos válidos.")
        print("Revisa primero el resultado de python clustering.py.")
    else:
        metrics_result = run_scenario_evaluation(
            data=dss_data,
            clustering_result=clustering_result,
            scenarios=["base", "dss_planificacion", "dss_completo"],
            iterations=3,
            seed=SIMULATION.default_seed,
        )

        print_metrics_report(metrics_result)

        if metrics_result.is_valid:
            saved = save_metrics_outputs(metrics_result)

            print("\nArchivos generados:")
            for name, path in saved.items():
                print(f"  - {name}: {path}")

            print("\nResultado: metrics.py funciona correctamente y los KPIs fueron calculados.")
        else:
            print("\nResultado: metrics.py encontró errores. Revisa el reporte anterior.")