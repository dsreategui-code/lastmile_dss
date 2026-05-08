from __future__ import annotations

'''
simulation.py
Módulo de simulación operativa para el DSS de última milla.

Este archivo toma las rutas iniciales generadas por routing.py y simula su
ejecución durante una jornada logística. La simulación usa eventos discretos
con SimPy para representar la salida del vehículo, traslado, llegada al cliente,
espera, atención, incidencias, alertas y posibles replanificaciones.

Responsabilidades principales:
1. Simular la ejecución de rutas por vehículo.
2. Ajustar tiempos de viaje con tráfico dinámico por zona y franja horaria.
3. Aplicar variación triangular a tiempos de viaje.
4. Simular tiempos de servicio variables mediante distribución triangular.
5. Evaluar ventanas horarias.
6. Evaluar seguridad por zona-horario.
7. Generar alertas operativas.
8. Evaluar y aplicar replanificación intra-vehículo cuando corresponda.
9. Generar bitácora de eventos, resultados por pedido y resumen por vehículo.
10. Exportar resultados a outputs/simulation/.
'''

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import math

import numpy as np
import pandas as pd

try:
    import simpy
except ImportError:
    simpy = None

from config import (
    DEPOT,
    SIMULATION,
    TRAVEL_TIME_TRIANGULAR,
    INCIDENT_TYPES,
    DEFAULT_TRAFFIC_FACTOR,
    DEFAULT_TRAFFIC_FACTORS,
    REPLANNING_CONFIG,
    SCENARIOS,
    SCENARIO_SIMULATION_PROFILES,
    OUTPUT_SUBDIRS,
    ensure_project_directories,
    get_safety_penalty,
    hhmm_to_minutes,
    minutes_to_hhmm,
    resolve_time_block,
)


# ============================================================
# 1. ESTRUCTURAS DEL MÓDULO
# ============================================================

@dataclass
class SimulationSettings:
    '''
    Configuración específica de una corrida de simulación.

    scenario_name:
        Escenario que se está simulando: base, dss_planificacion o dss_completo.

    seed:
        Semilla aleatoria para reproducibilidad.

    iteration:
        Número de iteración. Sirve para comparar corridas repetidas.

    use_dynamic_traffic:
        Si está activo, los tiempos de viaje se ajustan por franja horaria.

    use_incidents:
        Si está activo, se simulan incidencias operativas.

    allow_replanning:
        Si está activo, el sistema puede reordenar pedidos pendientes del mismo
        vehículo cuando detecta desviaciones relevantes.

    automatic_replanning_approval:
        En validación automática, se aprueba la replanificación de forma automática
        para poder comparar escenarios sin intervención manual.
    '''

    scenario_name: str = "dss_completo"
    seed: int = 42
    iteration: int = 1
    use_dynamic_traffic: bool = True
    use_incidents: bool = True
    use_safety_rules: bool = True
    allow_replanning: bool = True
    automatic_replanning_approval: bool = True
    max_simulation_minutes: int = 24 * 60
    delay_threshold_min: int = SIMULATION.delay_threshold_min
    supervisor_decision_time_min: int = SIMULATION.supervisor_decision_time_min
    incident_probability: float = SIMULATION.incident_probability
    failed_delivery_probability: float = SIMULATION.failed_delivery_probability
    travel_time_multiplier: float = 1.0
    travel_variability_multiplier: float = 1.0
    service_time_multiplier: float = 1.0
    service_variability_multiplier: float = 1.0


@dataclass
class SimulationResult:
    '''
    Contenedor principal de resultados de simulación.

    event_log:
        Bitácora detallada de eventos simulados.

    order_results:
        Resultado final por pedido.

    vehicle_summary:
        Resumen por vehículo.

    alerts:
        Alertas operativas generadas durante la simulación.

    replanning_evaluations:
        Registro de evaluaciones de replanificación.

    scenario_summary:
        Indicadores resumidos del escenario simulado.

    errors:
        Errores críticos.

    warnings:
        Advertencias.

    info:
        Mensajes informativos del proceso.
    '''

    event_log: pd.DataFrame = field(default_factory=pd.DataFrame)
    order_results: pd.DataFrame = field(default_factory=pd.DataFrame)
    vehicle_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    alerts: pd.DataFrame = field(default_factory=pd.DataFrame)
    replanning_evaluations: pd.DataFrame = field(default_factory=pd.DataFrame)
    scenario_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        '''Devuelve True si la simulación tuvo errores críticos.'''
        return bool(self.errors)

    @property
    def is_valid(self) -> bool:
        '''Devuelve True si la simulación generó resultados utilizables.'''
        return not self.has_errors and not self.order_results.empty


# ============================================================
# 2. FUNCIONES AUXILIARES GENERALES
# ============================================================

def normalize_id(value: Any) -> str:
    '''Normaliza identificadores de pedidos, vehículos, origen y destino.'''

    if value is None or pd.isna(value):
        return ""
    return str(value).strip().upper()


def normalize_zone(value: Any) -> str:
    '''Normaliza nombres de zonas para cruzar tráfico y seguridad.'''

    if value is None or pd.isna(value):
        return "SIN_ZONA"
    return str(value).strip().upper().replace(" ", "_")


def normalize_text(value: Any) -> str:
    '''Normaliza textos simples para comparación interna.'''

    if value is None or pd.isna(value):
        return ""
    return str(value).strip().lower()


def safe_numeric(value: Any, default: float = 0.0) -> float:
    '''Convierte un valor a número. Si no puede, devuelve default.'''

    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def stable_vehicle_seed(base_seed: int, vehicle_id: str, iteration: int) -> int:
    '''
    Genera una semilla estable por vehículo.

    Esto ayuda a que cada vehículo tenga su propia secuencia aleatoria y que la
    simulación sea reproducible entre corridas.
    '''

    vehicle_value = sum(ord(char) for char in str(vehicle_id))
    return int(base_seed + iteration * 10_000 + vehicle_value)


def triangular_random(
    rng: np.random.Generator,
    min_value: float,
    mode_value: float,
    max_value: float,
) -> float:
    '''
    Genera un valor aleatorio con distribución triangular.

    Si los parámetros vienen mal ordenados, se corrigen de forma segura para
    evitar que la simulación se detenga.
    '''

    a = float(min_value)
    b = float(mode_value)
    c = float(max_value)

    if a > b:
        a, b = b, a

    if b > c:
        b, c = c, b

    if a > c:
        a, c = c, a

    if a == c:
        return a

    b = min(max(b, a), c)
    return float(rng.triangular(a, b, c))


def safe_minutes_to_hhmm(value: Any) -> str:
    '''Convierte minutos a HH:MM, controlando valores nulos.'''

    if value is None or pd.isna(value):
        return ""
    return minutes_to_hhmm(float(value))


# ============================================================
# 3. VALIDACIÓN DE ENTRADAS
# ============================================================

def validate_simulation_input(
    routes_df: pd.DataFrame,
    route_summary_df: pd.DataFrame,
    data: Any,
) -> tuple[list[str], list[str], list[str]]:
    '''
    Valida que existan los elementos mínimos para ejecutar la simulación.
    '''

    errors: list[str] = []
    warnings: list[str] = []
    info: list[str] = []

    if simpy is None:
        errors.append("No se pudo importar SimPy. Verifica que la librería simpy esté instalada.")

    if routes_df is None or routes_df.empty:
        errors.append("La tabla de rutas está vacía. No se puede simular la operación.")

    if route_summary_df is None or route_summary_df.empty:
        warnings.append("No se recibió resumen de rutas. Se inferirán datos básicos desde rutas.")

    required_route_columns = [
        "vehiculo_id",
        "orden_ruta",
        "pedido_id",
        "zona",
        "llegada_plan_min",
        "salida_plan_min",
    ]

    if routes_df is not None and not routes_df.empty:
        missing_columns = [column for column in required_route_columns if column not in routes_df.columns]
        if missing_columns:
            errors.append(
                "Faltan columnas obligatorias en rutas para simulación: "
                + ", ".join(missing_columns)
                + "."
            )

    if not hasattr(data, "matriz_tiempos"):
        errors.append("El objeto de datos no contiene matriz_tiempos.")

    if not hasattr(data, "factores_trafico"):
        warnings.append("El objeto de datos no contiene factores_trafico. Se usarán factores por defecto.")

    if not hasattr(data, "matriz_seguridad"):
        warnings.append("El objeto de datos no contiene matriz_seguridad. Se asumirá seguridad permitida.")

    if not errors and routes_df is not None:
        info.append(f"Pedidos en rutas recibidos para simulación: {routes_df['pedido_id'].nunique()}.")

    return errors, warnings, info


# ============================================================
# 4. LOOKUPS DE DATOS OPERATIVOS
# ============================================================

def build_time_lookup(matriz_tiempos_df: pd.DataFrame) -> dict[tuple[str, str], float]:
    '''
    Convierte la matriz de tiempos a un diccionario de consulta rápida.

    Clave:
        (origen_id, destino_id)

    Valor:
        tiempo_min
    '''

    lookup: dict[tuple[str, str], float] = {}

    if matriz_tiempos_df is None or matriz_tiempos_df.empty:
        return lookup

    required_columns = {"origen_id", "destino_id", "tiempo_min"}
    if not required_columns.issubset(matriz_tiempos_df.columns):
        return lookup

    for _, row in matriz_tiempos_df.iterrows():
        origin = normalize_id(row["origen_id"])
        destination = normalize_id(row["destino_id"])
        time_value = safe_numeric(row["tiempo_min"], default=np.nan)

        if origin and destination and pd.notna(time_value):
            lookup[(origin, destination)] = float(time_value)

    return lookup


def build_traffic_lookup(factores_trafico_df: pd.DataFrame) -> dict[tuple[str, str, str], dict[str, float]]:
    '''
    Convierte factores de tráfico a diccionario.

    Clave:
        (zona_origen, zona_destino, franja_horaria)

    Valor:
        factor_trafico y parámetros triangulares de variación.
    '''

    lookup: dict[tuple[str, str, str], dict[str, float]] = {}

    if factores_trafico_df is None or factores_trafico_df.empty:
        return lookup

    required_columns = {"zona_origen", "zona_destino", "franja_horaria", "factor_trafico"}
    if not required_columns.issubset(factores_trafico_df.columns):
        return lookup

    for _, row in factores_trafico_df.iterrows():
        zone_origin = normalize_zone(row.get("zona_origen"))
        zone_destination = normalize_zone(row.get("zona_destino"))
        time_block = normalize_text(row.get("franja_horaria"))

        lookup[(zone_origin, zone_destination, time_block)] = {
            "factor_trafico": safe_numeric(row.get("factor_trafico"), default=DEFAULT_TRAFFIC_FACTOR),
            "variacion_min": safe_numeric(row.get("variacion_min"), default=TRAVEL_TIME_TRIANGULAR["min"]),
            "variacion_moda": safe_numeric(row.get("variacion_moda"), default=TRAVEL_TIME_TRIANGULAR["mode"]),
            "variacion_max": safe_numeric(row.get("variacion_max"), default=TRAVEL_TIME_TRIANGULAR["max"]),
        }

    return lookup


def build_safety_lookup(matriz_seguridad_df: pd.DataFrame) -> dict[tuple[str, str], dict[str, Any]]:
    '''
    Convierte matriz de seguridad a diccionario.

    Clave:
        (zona, franja_horaria)

    Valor:
        nivel_seguridad, penalizacion_min y permitido.
    '''

    lookup: dict[tuple[str, str], dict[str, Any]] = {}

    if matriz_seguridad_df is None or matriz_seguridad_df.empty:
        return lookup

    required_columns = {"zona", "franja_horaria"}
    if not required_columns.issubset(matriz_seguridad_df.columns):
        return lookup

    for _, row in matriz_seguridad_df.iterrows():
        zone = normalize_zone(row.get("zona"))
        time_block = normalize_text(row.get("franja_horaria"))
        safety_level = normalize_text(row.get("nivel_seguridad", "permitido"))

        if "penalizacion_min" in matriz_seguridad_df.columns and pd.notna(row.get("penalizacion_min")):
            penalty = int(round(safe_numeric(row.get("penalizacion_min"), default=0)))
        else:
            penalty = get_safety_penalty(safety_level)

        permitido = True
        if "permitido" in matriz_seguridad_df.columns:
            value = row.get("permitido")
            if isinstance(value, bool):
                permitido = value
            else:
                permitido = normalize_text(value) in {"si", "sí", "true", "verdadero", "1", "permitido"}

        lookup[(zone, time_block)] = {
            "nivel_seguridad": safety_level if safety_level else "permitido",
            "penalizacion_min": max(0, penalty),
            "permitido": permitido,
        }

    return lookup


def build_order_lookup(data: Any, routes_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    '''
    Construye un diccionario con información enriquecida de pedidos.

    Se prioriza pedidos_operativos de data.py porque ya incluye tiempos de servicio
    preparados. Si no existe, se usa la información disponible en rutas.
    '''

    source_df = pd.DataFrame()

    if hasattr(data, "pedidos_operativos") and not data.pedidos_operativos.empty:
        source_df = data.pedidos_operativos.copy()
    elif hasattr(data, "pedidos") and not data.pedidos.empty:
        source_df = data.pedidos.copy()
    else:
        source_df = routes_df.copy()

    lookup: dict[str, dict[str, Any]] = {}

    for _, row in source_df.iterrows():
        pedido_id = normalize_id(row.get("pedido_id"))
        if pedido_id:
            lookup[pedido_id] = row.to_dict()

    # Asegura que todos los pedidos de rutas existan en el lookup.
    for _, row in routes_df.iterrows():
        pedido_id = normalize_id(row.get("pedido_id"))
        if pedido_id and pedido_id not in lookup:
            lookup[pedido_id] = row.to_dict()

    return lookup


# ============================================================
# 5. CÁLCULO DE TIEMPOS DINÁMICOS
# ============================================================

def estimate_fallback_travel_time(
    origin_id: str,
    destination_id: str,
    route_row: dict[str, Any] | pd.Series | None = None,
) -> float:
    '''
    Tiempo de viaje de respaldo si no existe el par origen-destino en matriz_tiempos.

    En caso de emergencia, se toma el tiempo planificado de la ruta. Si tampoco
    existe, se usa 20 minutos como valor referencial.
    '''

    if route_row is not None:
        planned = safe_numeric(
            route_row.get("tiempo_viaje_plan_min") if isinstance(route_row, dict) else route_row.get("tiempo_viaje_plan_min"),
            default=np.nan,
        )
        if pd.notna(planned) and planned > 0:
            return planned

    if origin_id == destination_id:
        return 0.0

    return 20.0


def get_traffic_parameters(
    traffic_lookup: dict[tuple[str, str, str], dict[str, float]],
    origin_zone: str,
    destination_zone: str,
    time_block: str,
) -> dict[str, float]:
    '''
    Obtiene factor de tráfico y variación triangular.

    Si no existe una combinación exacta zona-origen/zona-destino/franja, se usa
    un factor por defecto de config.py.
    '''

    origin = normalize_zone(origin_zone)
    destination = normalize_zone(destination_zone)
    block = normalize_text(time_block)

    if (origin, destination, block) in traffic_lookup:
        return traffic_lookup[(origin, destination, block)]

    default_factor = DEFAULT_TRAFFIC_FACTORS.get(block, DEFAULT_TRAFFIC_FACTOR)

    return {
        "factor_trafico": default_factor,
        "variacion_min": TRAVEL_TIME_TRIANGULAR["min"],
        "variacion_moda": TRAVEL_TIME_TRIANGULAR["mode"],
        "variacion_max": TRAVEL_TIME_TRIANGULAR["max"],
    }


def calculate_dynamic_travel_time(
    origin_id: str,
    destination_id: str,
    origin_zone: str,
    destination_zone: str,
    departure_time_min: float,
    time_lookup: dict[tuple[str, str], float],
    traffic_lookup: dict[tuple[str, str, str], dict[str, float]],
    rng: np.random.Generator,
    route_row: dict[str, Any] | pd.Series | None = None,
    use_dynamic_traffic: bool = True,
    travel_time_multiplier: float = 1.0,
    travel_variability_multiplier: float = 1.0,
) -> dict[str, Any]:
    '''
    Calcula el tiempo de viaje simulado.

    Fórmula general:
        tiempo_simulado =
            tiempo_base
            * factor_trafico
            * factor_triangular_ajustado
            * multiplicador_operativo_escenario

    La diferencia frente a la versión inicial es que ahora el comportamiento
    cambia según el escenario:
    - base: mayor tiempo y mayor variabilidad;
    - DSS con planificación: variabilidad moderada;
    - DSS completo: menor exposición a variabilidad por monitoreo y respuesta.
    '''

    origin = normalize_id(origin_id)
    destination = normalize_id(destination_id)

    base_time = time_lookup.get(
        (origin, destination),
        estimate_fallback_travel_time(origin, destination, route_row),
    )

    time_block = resolve_time_block(int(round(departure_time_min)))

    if use_dynamic_traffic:
        traffic_params = get_traffic_parameters(
            traffic_lookup=traffic_lookup,
            origin_zone=origin_zone,
            destination_zone=destination_zone,
            time_block=time_block,
        )
        traffic_factor = traffic_params["factor_trafico"]
        raw_triangular_factor = triangular_random(
            rng,
            traffic_params["variacion_min"],
            traffic_params["variacion_moda"],
            traffic_params["variacion_max"],
        )
    else:
        traffic_factor = 1.0
        raw_triangular_factor = 1.0

    variability_multiplier = max(0.0, safe_numeric(travel_variability_multiplier, default=1.0))

    adjusted_triangular_factor = 1.0 + ((raw_triangular_factor - 1.0) * variability_multiplier)
    adjusted_triangular_factor = max(0.10, adjusted_triangular_factor)

    operational_multiplier = max(0.10, safe_numeric(travel_time_multiplier, default=1.0))

    simulated_time = base_time * traffic_factor * adjusted_triangular_factor * operational_multiplier
    simulated_time = max(1.0, simulated_time) if origin != destination else 0.0

    return {
        "origin_id": origin,
        "destination_id": destination,
        "origin_zone": normalize_zone(origin_zone),
        "destination_zone": normalize_zone(destination_zone),
        "departure_time_min": float(departure_time_min),
        "time_block": time_block,
        "base_time_min": round(float(base_time), 2),
        "traffic_factor": round(float(traffic_factor), 4),
        "raw_triangular_factor": round(float(raw_triangular_factor), 4),
        "triangular_factor": round(float(adjusted_triangular_factor), 4),
        "travel_time_multiplier": round(float(operational_multiplier), 4),
        "travel_variability_multiplier": round(float(variability_multiplier), 4),
        "travel_time_sim_min": round(float(simulated_time), 2),
    }


def calculate_service_time(
    order_info: dict[str, Any],
    rng: np.random.Generator,
    service_time_multiplier: float = 1.0,
    service_variability_multiplier: float = 1.0,
) -> dict[str, Any]:
    '''
    Calcula el tiempo de servicio mediante distribución triangular.

    Ahora también considera el perfil operativo del escenario:
    - base: mayor duración y mayor variabilidad por menor estandarización;
    - DSS planificación: servicio más estable;
    - DSS completo: servicio más controlado por seguimiento y alertas.
    '''

    planned_service = safe_numeric(order_info.get("tiempo_servicio_plan_min"), default=12.0)

    service_min = safe_numeric(order_info.get("servicio_min"), default=max(1.0, planned_service * 0.8))
    service_mode = safe_numeric(order_info.get("servicio_moda"), default=planned_service)
    service_max = safe_numeric(order_info.get("servicio_max"), default=max(service_mode, planned_service * 1.3))

    variability_multiplier = max(0.0, safe_numeric(service_variability_multiplier, default=1.0))
    operational_multiplier = max(0.10, safe_numeric(service_time_multiplier, default=1.0))

    adjusted_min = service_mode + ((service_min - service_mode) * variability_multiplier)
    adjusted_mode = service_mode
    adjusted_max = service_mode + ((service_max - service_mode) * variability_multiplier)

    low = min(adjusted_min, adjusted_mode, adjusted_max)
    mode = adjusted_mode
    high = max(adjusted_min, adjusted_mode, adjusted_max)

    raw_service_time = triangular_random(rng, low, mode, high)
    service_time = raw_service_time * operational_multiplier

    return {
        "servicio_min": round(low * operational_multiplier, 2),
        "servicio_moda": round(mode * operational_multiplier, 2),
        "servicio_max": round(high * operational_multiplier, 2),
        "service_time_multiplier": round(float(operational_multiplier), 4),
        "service_variability_multiplier": round(float(variability_multiplier), 4),
        "service_time_sim_min": round(service_time, 2),
    }


# ============================================================
# 6. SEGURIDAD, INCIDENCIAS Y ALERTAS
# ============================================================

def evaluate_safety(
    zone: str,
    arrival_time_min: float,
    safety_lookup: dict[tuple[str, str], dict[str, Any]],
    use_safety_rules: bool = True,
) -> dict[str, Any]:
    '''
    Evalúa la seguridad de una entrega según zona y franja horaria.
    '''

    time_block = resolve_time_block(int(round(arrival_time_min)))
    normalized_zone = normalize_zone(zone)

    if not use_safety_rules:
        return {
            "zona": normalized_zone,
            "franja_horaria": time_block,
            "nivel_seguridad": "permitido",
            "penalizacion_min": 0,
            "permitido": True,
            "safety_alert": False,
        }

    safety = safety_lookup.get(
        (normalized_zone, time_block),
        {
            "nivel_seguridad": "permitido",
            "penalizacion_min": 0,
            "permitido": True,
        },
    )

    level = normalize_text(safety.get("nivel_seguridad", "permitido"))
    penalty = int(round(safe_numeric(safety.get("penalizacion_min"), default=0)))
    permitted = bool(safety.get("permitido", True))

    return {
        "zona": normalized_zone,
        "franja_horaria": time_block,
        "nivel_seguridad": level,
        "penalizacion_min": penalty,
        "permitido": permitted,
        "safety_alert": (level in {"sensible", "critico"}) or not permitted or penalty > 0,
    }


def simulate_incident(
    rng: np.random.Generator,
    probability: float,
    use_incidents: bool = True,
) -> dict[str, Any]:
    '''
    Simula una incidencia operativa.

    La incidencia puede representar espera por cliente, acceso complicado o demora
    por estacionamiento.
    '''

    if not use_incidents:
        return {
            "has_incident": False,
            "incident_type": "",
            "incident_label": "",
            "incident_delay_min": 0.0,
        }

    random_value = float(rng.random())

    if random_value > probability:
        return {
            "has_incident": False,
            "incident_type": "",
            "incident_label": "",
            "incident_delay_min": 0.0,
        }

    incident_keys = list(INCIDENT_TYPES.keys())
    selected_key = str(rng.choice(incident_keys))
    incident_config = INCIDENT_TYPES[selected_key]

    duration_values = incident_config.get("duration_triangular", (5, 10, 20))
    delay = triangular_random(
        rng,
        float(duration_values[0]),
        float(duration_values[1]),
        float(duration_values[2]),
    )

    return {
        "has_incident": True,
        "incident_type": selected_key,
        "incident_label": incident_config.get("label", selected_key),
        "incident_delay_min": round(delay, 2),
    }


def add_event(
    event_records: list[dict[str, Any]],
    settings: SimulationSettings,
    vehicle_id: str,
    pedido_id: str,
    event_type: str,
    event_time_min: float,
    description: str,
    **kwargs: Any,
) -> None:
    '''
    Agrega un evento a la bitácora de simulación.
    '''

    record = {
        "iteration": settings.iteration,
        "scenario": settings.scenario_name,
        "vehiculo_id": normalize_id(vehicle_id),
        "pedido_id": normalize_id(pedido_id),
        "evento": event_type,
        "tiempo_min": round(float(event_time_min), 2),
        "hora": safe_minutes_to_hhmm(event_time_min),
        "descripcion": description,
    }

    record.update(kwargs)
    event_records.append(record)


def add_alert(
    alert_records: list[dict[str, Any]],
    settings: SimulationSettings,
    vehicle_id: str,
    pedido_id: str,
    alert_type: str,
    level: str,
    alert_time_min: float,
    message: str,
    **kwargs: Any,
) -> None:
    '''
    Agrega una alerta operativa detectada durante la simulación.
    '''

    record = {
        "iteration": settings.iteration,
        "scenario": settings.scenario_name,
        "vehiculo_id": normalize_id(vehicle_id),
        "pedido_id": normalize_id(pedido_id),
        "tipo_alerta": alert_type,
        "nivel_alerta": level,
        "tiempo_min": round(float(alert_time_min), 2),
        "hora": safe_minutes_to_hhmm(alert_time_min),
        "mensaje": message,
    }

    record.update(kwargs)
    alert_records.append(record)


# ============================================================
# 7. REPLANIFICACIÓN INTRA-VEHÍCULO
# ============================================================

def should_trigger_replanning(
    delay_vs_plan_min: float,
    tardiness_min: float,
    safety_result: dict[str, Any],
    incident_result: dict[str, Any],
    pending_count: int,
    settings: SimulationSettings,
) -> tuple[bool, str]:
    '''
    Determina si corresponde evaluar replanificación.

    La replanificación solo se evalúa si quedan pedidos pendientes en el mismo
    vehículo. No se reasignan pedidos entre vehículos.
    '''

    if not settings.allow_replanning:
        return False, ""

    if pending_count < int(REPLANNING_CONFIG.get("min_pending_orders", 2)):
        return False, ""

    if delay_vs_plan_min >= settings.delay_threshold_min:
        return True, "atraso_acumulado"

    if tardiness_min > 0 and bool(REPLANNING_CONFIG.get("trigger_window_risk", True)):
        return True, "incumplimiento_ventana"

    if safety_result.get("nivel_seguridad") == "critico" and bool(REPLANNING_CONFIG.get("trigger_safety_critical", True)):
        return True, "seguridad_critica"

    if incident_result.get("has_incident") and bool(REPLANNING_CONFIG.get("trigger_operational_incident", True)):
        return True, "incidencia_operativa"

    return False, ""


def score_pending_order_for_replanning(
    order_row: dict[str, Any],
    current_time_min: float,
) -> tuple[float, float, str]:
    '''
    Calcula una prioridad simple para reordenar pedidos pendientes.

    La regla prioriza:
    1. Pedidos con ventana de fin más cercana.
    2. Pedidos cuya ventana ya está en riesgo.
    3. Pedido_id como criterio estable de desempate.

    Esta es una replanificación intra-vehículo simple y explicable para el prototipo.
    '''

    window_end = safe_numeric(order_row.get("ventana_fin_min"), default=24 * 60)
    window_start = safe_numeric(order_row.get("ventana_inicio_min"), default=0)
    pedido_id = normalize_id(order_row.get("pedido_id"))

    lateness_risk = max(0.0, current_time_min - window_end)

    return (window_end + lateness_risk * 10, window_start, pedido_id)


def replan_pending_sequence(
    pending_orders: list[dict[str, Any]],
    current_time_min: float,
) -> tuple[list[dict[str, Any]], list[str], list[str], bool]:
    '''
    Reordena la secuencia pendiente del mismo vehículo.

    No cambia el vehículo asignado. Solo reordena los pedidos que todavía no han
    sido atendidos.
    '''

    old_sequence = [normalize_id(row.get("pedido_id")) for row in pending_orders]

    new_pending_orders = sorted(
        pending_orders,
        key=lambda row: score_pending_order_for_replanning(row, current_time_min),
    )

    new_sequence = [normalize_id(row.get("pedido_id")) for row in new_pending_orders]
    changed = old_sequence != new_sequence

    return new_pending_orders, old_sequence, new_sequence, changed


def add_replanning_record(
    replanning_records: list[dict[str, Any]],
    settings: SimulationSettings,
    vehicle_id: str,
    trigger_type: str,
    evaluation_time_min: float,
    old_sequence: list[str],
    new_sequence: list[str],
    approved: bool,
    changed: bool,
    pending_count: int,
) -> None:
    '''
    Registra una evaluación de replanificación.
    '''

    replanning_records.append(
        {
            "iteration": settings.iteration,
            "scenario": settings.scenario_name,
            "vehiculo_id": normalize_id(vehicle_id),
            "trigger": trigger_type,
            "tiempo_evaluacion_min": round(float(evaluation_time_min), 2),
            "hora_evaluacion": safe_minutes_to_hhmm(evaluation_time_min),
            "pedidos_pendientes": pending_count,
            "secuencia_anterior": " -> ".join(old_sequence),
            "secuencia_sugerida": " -> ".join(new_sequence),
            "aprobada": approved,
            "cambio_secuencia": changed,
            "tiempo_decision_supervisor_min": settings.supervisor_decision_time_min if approved else 0,
        }
    )


# ============================================================
# 8. SIMULACIÓN DE VEHÍCULOS
# ============================================================

def infer_route_start_time(vehicle_id: str, route_rows: pd.DataFrame, route_summary_df: pd.DataFrame) -> float:
    '''
    Obtiene la hora de inicio planificada del vehículo.

    Se prioriza route_summary. Si no existe, se usa el mínimo valor disponible
    en la ruta. Si tampoco existe, se usa la hora de salida del almacén.
    '''

    normalized_vehicle = normalize_id(vehicle_id)

    if route_summary_df is not None and not route_summary_df.empty:
        summary = route_summary_df.copy()
        summary["vehiculo_id"] = summary["vehiculo_id"].apply(normalize_id)
        vehicle_summary = summary[summary["vehiculo_id"] == normalized_vehicle]

        if not vehicle_summary.empty and "hora_inicio_min" in vehicle_summary.columns:
            return safe_numeric(
                vehicle_summary.iloc[0]["hora_inicio_min"],
                default=hhmm_to_minutes(DEPOT.hora_salida_default),
            )

    if "llegada_plan_min" in route_rows.columns and not route_rows.empty:
        first_arrival = safe_numeric(route_rows["llegada_plan_min"].min(), default=np.nan)
        first_travel = safe_numeric(route_rows.iloc[0].get("tiempo_viaje_plan_min"), default=0)
        if pd.notna(first_arrival):
            return max(0.0, first_arrival - first_travel)

    return float(hhmm_to_minutes(DEPOT.hora_salida_default))


def vehicle_process(
    env: Any,
    vehicle_id: str,
    route_rows: pd.DataFrame,
    route_summary_df: pd.DataFrame,
    settings: SimulationSettings,
    time_lookup: dict[tuple[str, str], float],
    traffic_lookup: dict[tuple[str, str, str], dict[str, float]],
    safety_lookup: dict[tuple[str, str], dict[str, Any]],
    order_lookup: dict[str, dict[str, Any]],
    event_records: list[dict[str, Any]],
    order_result_records: list[dict[str, Any]],
    vehicle_summary_records: list[dict[str, Any]],
    alert_records: list[dict[str, Any]],
    replanning_records: list[dict[str, Any]],
) -> Any:
    '''
    Proceso SimPy que representa la ejecución de la ruta de un vehículo.

    Cada vehículo avanza de manera independiente, pero todos comparten el mismo
    reloj de simulación.
    '''

    normalized_vehicle = normalize_id(vehicle_id)
    route_rows = route_rows.sort_values("orden_ruta").copy()

    vehicle_seed = stable_vehicle_seed(settings.seed, normalized_vehicle, settings.iteration)
    rng = np.random.default_rng(vehicle_seed)

    start_time = infer_route_start_time(normalized_vehicle, route_rows, route_summary_df)

    if env.now < start_time:
        yield env.timeout(start_time - env.now)

    add_event(
        event_records,
        settings,
        normalized_vehicle,
        "",
        "inicio_jornada",
        env.now,
        f"Inicio de jornada simulada para el vehículo {normalized_vehicle}.",
    )

    pending_orders: list[dict[str, Any]] = route_rows.to_dict("records")

    current_location_id = DEPOT.depot_id
    current_zone = DEPOT.zona

    total_travel_time = 0.0
    total_service_time = 0.0
    total_waiting_time = 0.0
    total_incident_delay = 0.0
    completed_orders = 0
    failed_orders = 0
    replan_count = 0
    sequence_executed = 0

    while pending_orders:
        current_order = pending_orders.pop(0)
        sequence_executed += 1

        pedido_id = normalize_id(current_order.get("pedido_id"))
        destination_id = pedido_id
        destination_zone = normalize_zone(current_order.get("zona", "SIN_ZONA"))

        order_info = order_lookup.get(pedido_id, {}).copy()
        order_info.update(current_order)

        planned_arrival = safe_numeric(current_order.get("llegada_plan_min"), default=np.nan)
        planned_departure = safe_numeric(current_order.get("salida_plan_min"), default=np.nan)

        add_event(
            event_records,
            settings,
            normalized_vehicle,
            pedido_id,
            "salida_hacia_pedido",
            env.now,
            f"Salida hacia el pedido {pedido_id}.",
            origen=current_location_id,
            destino=destination_id,
            zona_origen=current_zone,
            zona_destino=destination_zone,
        )

        travel_result = calculate_dynamic_travel_time(
            origin_id=current_location_id,
            destination_id=destination_id,
            origin_zone=current_zone,
            destination_zone=destination_zone,
            departure_time_min=env.now,
            time_lookup=time_lookup,
            traffic_lookup=traffic_lookup,
            rng=rng,
            route_row=current_order,
            use_dynamic_traffic=settings.use_dynamic_traffic,
            travel_time_multiplier=settings.travel_time_multiplier,
            travel_variability_multiplier=settings.travel_variability_multiplier,
        )

        travel_time = travel_result["travel_time_sim_min"]
        total_travel_time += travel_time

        yield env.timeout(travel_time)

        arrival_time = float(env.now)

        add_event(
            event_records,
            settings,
            normalized_vehicle,
            pedido_id,
            "llegada_cliente",
            arrival_time,
            f"Llegada simulada al pedido {pedido_id}.",
            tiempo_base_min=travel_result["base_time_min"],
            factor_trafico=travel_result["traffic_factor"],
            factor_triangular=travel_result["triangular_factor"],
            tiempo_viaje_sim_min=travel_time,
            franja_horaria=travel_result["time_block"],
        )

        safety_result = evaluate_safety(
            zone=destination_zone,
            arrival_time_min=arrival_time,
            safety_lookup=safety_lookup,
            use_safety_rules=settings.use_safety_rules,
        )

        if safety_result["safety_alert"]:
            level = "critica" if safety_result["nivel_seguridad"] == "critico" else "advertencia"
            add_alert(
                alert_records,
                settings,
                normalized_vehicle,
                pedido_id,
                "seguridad",
                level,
                arrival_time,
                f"Alerta de seguridad en zona {destination_zone} durante franja {safety_result['franja_horaria']}.",
                zona=destination_zone,
                nivel_seguridad=safety_result["nivel_seguridad"],
                penalizacion_min=safety_result["penalizacion_min"],
                permitido=safety_result["permitido"],
            )

        window_start = safe_numeric(order_info.get("ventana_inicio_min"), default=0)
        window_end = safe_numeric(order_info.get("ventana_fin_min"), default=24 * 60)

        waiting_time = 0.0
        if arrival_time < window_start:
            waiting_time = window_start - arrival_time
            total_waiting_time += waiting_time

            add_event(
                event_records,
                settings,
                normalized_vehicle,
                pedido_id,
                "espera_por_ventana",
                arrival_time,
                f"El vehículo llegó antes de la ventana horaria del pedido {pedido_id}.",
                espera_min=round(waiting_time, 2),
            )

            yield env.timeout(waiting_time)

        service_start = float(env.now)

        if service_start <= window_end:
            window_status = "dentro_ventana"
            tardiness_min = 0.0
        else:
            window_status = "fuera_ventana"
            tardiness_min = service_start - window_end

            add_alert(
                alert_records,
                settings,
                normalized_vehicle,
                pedido_id,
                "ventana_horaria",
                "critica",
                service_start,
                f"El pedido {pedido_id} inició atención fuera de la ventana horaria.",
                tardanza_min=round(tardiness_min, 2),
                ventana_fin=safe_minutes_to_hhmm(window_end),
            )

        incident_result = simulate_incident(
            rng=rng,
            probability=settings.incident_probability,
            use_incidents=settings.use_incidents,
        )

        if incident_result["has_incident"]:
            total_incident_delay += incident_result["incident_delay_min"]

            add_event(
                event_records,
                settings,
                normalized_vehicle,
                pedido_id,
                "incidencia_operativa",
                service_start,
                f"Incidencia registrada: {incident_result['incident_label']}.",
                tipo_incidencia=incident_result["incident_type"],
                demora_incidencia_min=incident_result["incident_delay_min"],
            )

            add_alert(
                alert_records,
                settings,
                normalized_vehicle,
                pedido_id,
                "incidencia",
                "advertencia",
                service_start,
                f"Incidencia operativa en el pedido {pedido_id}: {incident_result['incident_label']}.",
                tipo_incidencia=incident_result["incident_type"],
                demora_incidencia_min=incident_result["incident_delay_min"],
            )

        service_result = calculate_service_time(
            order_info=order_info,
            rng=rng,
            service_time_multiplier=settings.service_time_multiplier,
            service_variability_multiplier=settings.service_variability_multiplier,
        )
        service_time = service_result["service_time_sim_min"]
        total_service_time += service_time

        total_attention_time = service_time + incident_result["incident_delay_min"]

        add_event(
            event_records,
            settings,
            normalized_vehicle,
            pedido_id,
            "inicio_atencion",
            service_start,
            f"Inicio de atención del pedido {pedido_id}.",
            tiempo_servicio_sim_min=service_time,
            demora_incidencia_min=incident_result["incident_delay_min"],
        )

        yield env.timeout(total_attention_time)

        service_end = float(env.now)

        failed_random = float(rng.random())
        failed_delivery = failed_random < settings.failed_delivery_probability

        if failed_delivery:
            delivery_status = "fallido"
            first_attempt_success = False
            failed_orders += 1

            add_alert(
                alert_records,
                settings,
                normalized_vehicle,
                pedido_id,
                "entrega_fallida",
                "critica",
                service_end,
                f"El pedido {pedido_id} no fue entregado en el primer intento.",
            )
        else:
            delivery_status = "entregado"
            first_attempt_success = window_status == "dentro_ventana"
            completed_orders += 1

        add_event(
            event_records,
            settings,
            normalized_vehicle,
            pedido_id,
            "fin_atencion",
            service_end,
            f"Fin de atención del pedido {pedido_id}. Estado: {delivery_status}.",
            estado_entrega=delivery_status,
            tiempo_servicio_sim_min=service_time,
            tiempo_total_atencion_min=round(total_attention_time, 2),
        )

        delay_vs_eta = 0.0 if pd.isna(planned_arrival) else arrival_time - planned_arrival
        delay_vs_plan_departure = 0.0 if pd.isna(planned_departure) else service_end - planned_departure
        delivery_time_from_start = service_end - start_time

        order_result_records.append(
            {
                "iteration": settings.iteration,
                "scenario": settings.scenario_name,
                "vehiculo_id": normalized_vehicle,
                "orden_plan": int(safe_numeric(current_order.get("orden_ruta"), default=sequence_executed)),
                "orden_ejecucion": sequence_executed,
                "pedido_id": pedido_id,
                "cluster": current_order.get("cluster", "SIN_CLUSTER"),
                "zona": destination_zone,
                "distrito": current_order.get("distrito", ""),
                "direccion": current_order.get("direccion", ""),
                "latitud": current_order.get("latitud", np.nan),
                "longitud": current_order.get("longitud", np.nan),
                "ventana_inicio_min": window_start,
                "ventana_fin_min": window_end,
                "ventana_inicio": safe_minutes_to_hhmm(window_start),
                "ventana_fin": safe_minutes_to_hhmm(window_end),
                "llegada_plan_min": planned_arrival,
                "llegada_plan": safe_minutes_to_hhmm(planned_arrival),
                "llegada_sim_min": round(arrival_time, 2),
                "llegada_sim": safe_minutes_to_hhmm(arrival_time),
                "inicio_servicio_sim_min": round(service_start, 2),
                "inicio_servicio_sim": safe_minutes_to_hhmm(service_start),
                "fin_servicio_sim_min": round(service_end, 2),
                "fin_servicio_sim": safe_minutes_to_hhmm(service_end),
                "tiempo_viaje_base_min": travel_result["base_time_min"],
                "factor_trafico": travel_result["traffic_factor"],
                "factor_triangular_viaje_bruto": travel_result.get("raw_triangular_factor", travel_result["triangular_factor"]),
                "factor_triangular_viaje": travel_result["triangular_factor"],
                "multiplicador_tiempo_viaje_escenario": settings.travel_time_multiplier,
                "multiplicador_variabilidad_viaje_escenario": settings.travel_variability_multiplier,
                "tiempo_viaje_sim_min": round(travel_time, 2),
                "tiempo_espera_min": round(waiting_time, 2),
                "tiempo_servicio_sim_min": round(service_time, 2),
                "multiplicador_tiempo_servicio_escenario": settings.service_time_multiplier,
                "multiplicador_variabilidad_servicio_escenario": settings.service_variability_multiplier,
                "tiempo_incidencia_min": round(incident_result["incident_delay_min"], 2),
                "tiempo_total_atencion_min": round(total_attention_time, 2),
                "estado_ventana": window_status,
                "tardanza_min": round(tardiness_min, 2),
                "estado_entrega": delivery_status,
                "exito_primer_intento": first_attempt_success,
                "nivel_seguridad": safety_result["nivel_seguridad"],
                "penalizacion_seguridad_min": safety_result["penalizacion_min"],
                "incidencia": incident_result["has_incident"],
                "tipo_incidencia": incident_result["incident_type"],
                "delay_vs_eta_min": round(delay_vs_eta, 2),
                "delay_vs_salida_plan_min": round(delay_vs_plan_departure, 2),
                "tiempo_entrega_desde_inicio_min": round(delivery_time_from_start, 2),
                "replanes_acumulados_vehiculo": replan_count,
            }
        )

        trigger, trigger_type = should_trigger_replanning(
            delay_vs_plan_min=delay_vs_plan_departure,
            tardiness_min=tardiness_min,
            safety_result=safety_result,
            incident_result=incident_result,
            pending_count=len(pending_orders),
            settings=settings,
        )

        if trigger:
            new_pending_orders, old_sequence, new_sequence, changed = replan_pending_sequence(
                pending_orders=pending_orders,
                current_time_min=service_end,
            )

            approved = bool(settings.automatic_replanning_approval)
            replan_count += 1

            add_replanning_record(
                replanning_records=replanning_records,
                settings=settings,
                vehicle_id=normalized_vehicle,
                trigger_type=trigger_type,
                evaluation_time_min=service_end,
                old_sequence=old_sequence,
                new_sequence=new_sequence,
                approved=approved,
                changed=changed,
                pending_count=len(pending_orders),
            )

            add_alert(
                alert_records,
                settings,
                normalized_vehicle,
                pedido_id,
                "replanificacion",
                "advertencia",
                service_end,
                f"Se evaluó replanificación intra-vehículo por {trigger_type}.",
                pedidos_pendientes=len(pending_orders),
                cambio_secuencia=changed,
            )

            if approved:
                if settings.supervisor_decision_time_min > 0:
                    add_event(
                        event_records,
                        settings,
                        normalized_vehicle,
                        pedido_id,
                        "decision_supervisor",
                        service_end,
                        "Tiempo simulado de revisión/aprobación de replanificación.",
                        tiempo_decision_min=settings.supervisor_decision_time_min,
                    )
                    yield env.timeout(settings.supervisor_decision_time_min)

                pending_orders = new_pending_orders

        current_location_id = destination_id
        current_zone = destination_zone

    route_end = float(env.now)

    add_event(
        event_records,
        settings,
        normalized_vehicle,
        "",
        "fin_ruta",
        route_end,
        f"Fin de ruta simulada para el vehículo {normalized_vehicle}.",
    )

    vehicle_alert_count = sum(
        1 for alert in alert_records
        if alert.get("vehiculo_id") == normalized_vehicle
        and alert.get("iteration") == settings.iteration
    )

    vehicle_summary_records.append(
        {
            "iteration": settings.iteration,
            "scenario": settings.scenario_name,
            "vehiculo_id": normalized_vehicle,
            "pedidos_planificados": len(route_rows),
            "pedidos_entregados": completed_orders,
            "pedidos_fallidos": failed_orders,
            "hora_inicio_min": round(start_time, 2),
            "hora_inicio": safe_minutes_to_hhmm(start_time),
            "hora_fin_sim_min": round(route_end, 2),
            "hora_fin_sim": safe_minutes_to_hhmm(route_end),
            "duracion_ruta_sim_min": round(route_end - start_time, 2),
            "tiempo_viaje_total_sim_min": round(total_travel_time, 2),
            "tiempo_servicio_total_sim_min": round(total_service_time, 2),
            "tiempo_espera_total_min": round(total_waiting_time, 2),
            "tiempo_incidencia_total_min": round(total_incident_delay, 2),
            "alertas_generadas": vehicle_alert_count,
            "replanificaciones_aplicadas": replan_count,
        }
    )


# ============================================================
# 9. SIMULACIÓN DE UNA ITERACIÓN
# ============================================================

def simulate_single_iteration(
    data: Any,
    routes_df: pd.DataFrame,
    route_summary_df: pd.DataFrame,
    settings: SimulationSettings,
) -> SimulationResult:
    '''
    Ejecuta una sola iteración de simulación.

    Una iteración representa una jornada operativa simulada con una semilla
    específica.
    '''

    errors, warnings, info = validate_simulation_input(routes_df, route_summary_df, data)

    if errors:
        return SimulationResult(errors=errors, warnings=warnings, info=info)

    time_lookup = build_time_lookup(data.matriz_tiempos)
    traffic_lookup = build_traffic_lookup(getattr(data, "factores_trafico", pd.DataFrame()))
    safety_lookup = build_safety_lookup(getattr(data, "matriz_seguridad", pd.DataFrame()))
    order_lookup = build_order_lookup(data, routes_df)

    event_records: list[dict[str, Any]] = []
    order_result_records: list[dict[str, Any]] = []
    vehicle_summary_records: list[dict[str, Any]] = []
    alert_records: list[dict[str, Any]] = []
    replanning_records: list[dict[str, Any]] = []

    env = simpy.Environment()

    routes = routes_df.copy()
    routes["vehiculo_id"] = routes["vehiculo_id"].apply(normalize_id)

    for vehicle_id, vehicle_routes in routes.groupby("vehiculo_id", sort=True):
        env.process(
            vehicle_process(
                env=env,
                vehicle_id=vehicle_id,
                route_rows=vehicle_routes,
                route_summary_df=route_summary_df,
                settings=settings,
                time_lookup=time_lookup,
                traffic_lookup=traffic_lookup,
                safety_lookup=safety_lookup,
                order_lookup=order_lookup,
                event_records=event_records,
                order_result_records=order_result_records,
                vehicle_summary_records=vehicle_summary_records,
                alert_records=alert_records,
                replanning_records=replanning_records,
            )
        )

    env.run(until=settings.max_simulation_minutes)

    event_log = pd.DataFrame(event_records)
    order_results = pd.DataFrame(order_result_records)
    vehicle_summary = pd.DataFrame(vehicle_summary_records)
    alerts = pd.DataFrame(alert_records)
    replanning_evaluations = pd.DataFrame(replanning_records)

    scenario_summary = build_scenario_summary(
        order_results=order_results,
        vehicle_summary=vehicle_summary,
        alerts=alerts,
        replanning_evaluations=replanning_evaluations,
        settings=settings,
    )

    info.append(f"Iteración {settings.iteration} simulada correctamente.")
    info.append(f"Eventos registrados: {len(event_log)}.")
    info.append(f"Resultados por pedido: {len(order_results)}.")
    info.append(f"Alertas generadas: {len(alerts)}.")

    return SimulationResult(
        event_log=event_log,
        order_results=order_results,
        vehicle_summary=vehicle_summary,
        alerts=alerts,
        replanning_evaluations=replanning_evaluations,
        scenario_summary=scenario_summary,
        errors=[],
        warnings=warnings,
        info=info,
    )


# ============================================================
# 10. SIMULACIÓN GENERAL
# ============================================================

def extract_routes_from_input(routing_result_or_routes: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''
    Permite que run_simulation reciba:
    - un RoutingResult generado por routing.py;
    - o directamente un DataFrame de rutas.

    Devuelve:
        routes_df, route_summary_df
    '''

    if isinstance(routing_result_or_routes, pd.DataFrame):
        return routing_result_or_routes.copy(), pd.DataFrame()

    if hasattr(routing_result_or_routes, "routes"):
        routes_df = routing_result_or_routes.routes.copy()
        route_summary_df = (
            routing_result_or_routes.route_summary.copy()
            if hasattr(routing_result_or_routes, "route_summary")
            else pd.DataFrame()
        )
        return routes_df, route_summary_df

    raise TypeError("Entrada de rutas no reconocida. Se esperaba RoutingResult o DataFrame.")


def build_settings_from_scenario(
    scenario_name: str,
    seed: int,
    iteration: int,
) -> SimulationSettings:
    '''
    Construye la configuración de simulación a partir del escenario.

    Esta función conecta la lógica conceptual del artefacto con el comportamiento
    de la simulación. De esta manera, cada escenario representa condiciones
    operativas distintas y comparables.
    '''

    scenario_config = SCENARIOS.get(scenario_name, SCENARIOS["dss_completo"])
    profile = SCENARIO_SIMULATION_PROFILES.get(
        scenario_name,
        SCENARIO_SIMULATION_PROFILES.get("dss_completo", {}),
    )

    return SimulationSettings(
        scenario_name=scenario_name,
        seed=seed,
        iteration=iteration,
        use_dynamic_traffic=bool(profile.get("use_dynamic_traffic", scenario_config.get("use_dynamic_traffic", True))),
        use_incidents=bool(profile.get("use_incidents", True)),
        use_safety_rules=bool(profile.get("use_safety_rules", scenario_config.get("use_safety_rules", True))),
        allow_replanning=bool(profile.get("allow_replanning", scenario_config.get("allow_replanning", False))),
        automatic_replanning_approval=True,
        max_simulation_minutes=24 * 60,
        delay_threshold_min=SIMULATION.delay_threshold_min,
        supervisor_decision_time_min=SIMULATION.supervisor_decision_time_min,
        incident_probability=float(profile.get("incident_probability", SIMULATION.incident_probability)),
        failed_delivery_probability=float(profile.get("failed_delivery_probability", SIMULATION.failed_delivery_probability)),
        travel_time_multiplier=float(profile.get("travel_time_multiplier", 1.0)),
        travel_variability_multiplier=float(profile.get("travel_variability_multiplier", 1.0)),
        service_time_multiplier=float(profile.get("service_time_multiplier", 1.0)),
        service_variability_multiplier=float(profile.get("service_variability_multiplier", 1.0)),
    )


def run_simulation(
    data: Any,
    routing_result_or_routes: Any,
    scenario_name: str = "dss_completo",
    iterations: int | None = None,
    seed: int | None = None,
) -> SimulationResult:
    '''
    Función principal para ejecutar la simulación.

    Parámetros:
        data:
            Objeto DSSData generado por data.py.

        routing_result_or_routes:
            Resultado de routing.py o DataFrame de rutas.

        scenario_name:
            Escenario a simular.

        iterations:
            Número de corridas. Si no se indica, usa SIMULATION.default_iterations.

        seed:
            Semilla base. Si no se indica, usa SIMULATION.default_seed.
    '''

    try:
        routes_df, route_summary_df = extract_routes_from_input(routing_result_or_routes)
    except Exception as exc:
        return SimulationResult(errors=[str(exc)])

    if routes_df.empty:
        return SimulationResult(errors=["No hay rutas para simular."])

    total_iterations = int(iterations if iterations is not None else 1)
    base_seed = int(seed if seed is not None else SIMULATION.default_seed)

    all_event_logs: list[pd.DataFrame] = []
    all_order_results: list[pd.DataFrame] = []
    all_vehicle_summaries: list[pd.DataFrame] = []
    all_alerts: list[pd.DataFrame] = []
    all_replans: list[pd.DataFrame] = []
    all_scenario_summaries: list[pd.DataFrame] = []

    errors: list[str] = []
    warnings: list[str] = []
    info: list[str] = []

    for iteration in range(1, total_iterations + 1):
        settings = build_settings_from_scenario(
            scenario_name=scenario_name,
            seed=base_seed,
            iteration=iteration,
        )

        result = simulate_single_iteration(
            data=data,
            routes_df=routes_df,
            route_summary_df=route_summary_df,
            settings=settings,
        )

        errors.extend(result.errors)
        warnings.extend(result.warnings)
        info.extend(result.info)

        if not result.event_log.empty:
            all_event_logs.append(result.event_log)

        if not result.order_results.empty:
            all_order_results.append(result.order_results)

        if not result.vehicle_summary.empty:
            all_vehicle_summaries.append(result.vehicle_summary)

        if not result.alerts.empty:
            all_alerts.append(result.alerts)

        if not result.replanning_evaluations.empty:
            all_replans.append(result.replanning_evaluations)

        if not result.scenario_summary.empty:
            all_scenario_summaries.append(result.scenario_summary)

    final_event_log = pd.concat(all_event_logs, ignore_index=True) if all_event_logs else pd.DataFrame()
    final_order_results = pd.concat(all_order_results, ignore_index=True) if all_order_results else pd.DataFrame()
    final_vehicle_summary = pd.concat(all_vehicle_summaries, ignore_index=True) if all_vehicle_summaries else pd.DataFrame()
    final_alerts = pd.concat(all_alerts, ignore_index=True) if all_alerts else pd.DataFrame()
    final_replans = pd.concat(all_replans, ignore_index=True) if all_replans else pd.DataFrame()
    final_scenario_summary = pd.concat(all_scenario_summaries, ignore_index=True) if all_scenario_summaries else pd.DataFrame()

    if errors:
        return SimulationResult(
            event_log=final_event_log,
            order_results=final_order_results,
            vehicle_summary=final_vehicle_summary,
            alerts=final_alerts,
            replanning_evaluations=final_replans,
            scenario_summary=final_scenario_summary,
            errors=errors,
            warnings=warnings,
            info=info,
        )

    info.append(f"Simulación completada para {total_iterations} iteración(es).")

    return SimulationResult(
        event_log=final_event_log,
        order_results=final_order_results,
        vehicle_summary=final_vehicle_summary,
        alerts=final_alerts,
        replanning_evaluations=final_replans,
        scenario_summary=final_scenario_summary,
        errors=[],
        warnings=warnings,
        info=info,
    )


# ============================================================
# 11. RESÚMENES DEL ESCENARIO
# ============================================================

def build_scenario_summary(
    order_results: pd.DataFrame,
    vehicle_summary: pd.DataFrame,
    alerts: pd.DataFrame,
    replanning_evaluations: pd.DataFrame,
    settings: SimulationSettings,
) -> pd.DataFrame:
    '''
    Construye un resumen de resultados de una iteración.

    Este resumen todavía no reemplaza a metrics.py. Más adelante metrics.py
    calculará KPIs más formales. Aquí se genera una vista rápida para validar
    que la simulación funcione correctamente.
    '''

    if order_results.empty:
        return pd.DataFrame(
            [
                {
                    "iteration": settings.iteration,
                    "scenario": settings.scenario_name,
                    "pedidos_simulados": 0,
                }
            ]
        )

    total_orders = len(order_results)
    delivered_orders = int((order_results["estado_entrega"] == "entregado").sum())
    failed_orders = int((order_results["estado_entrega"] == "fallido").sum())
    on_time_orders = int((order_results["estado_ventana"] == "dentro_ventana").sum())
    first_attempt_success = int(order_results["exito_primer_intento"].fillna(False).sum())

    avg_delay = float(order_results["delay_vs_eta_min"].mean()) if "delay_vs_eta_min" in order_results.columns else 0.0
    avg_tardiness = float(order_results["tardanza_min"].mean()) if "tardanza_min" in order_results.columns else 0.0
    std_delivery_time = (
        float(order_results["tiempo_entrega_desde_inicio_min"].std(ddof=0))
        if "tiempo_entrega_desde_inicio_min" in order_results.columns
        else 0.0
    )

    total_alerts = 0 if alerts.empty else len(alerts)
    total_replans = 0 if replanning_evaluations.empty else int(replanning_evaluations["aprobada"].fillna(False).sum())

    total_route_duration = (
        float(vehicle_summary["duracion_ruta_sim_min"].sum())
        if not vehicle_summary.empty and "duracion_ruta_sim_min" in vehicle_summary.columns
        else 0.0
    )

    return pd.DataFrame(
        [
            {
                "iteration": settings.iteration,
                "scenario": settings.scenario_name,
                "pedidos_simulados": total_orders,
                "pedidos_entregados": delivered_orders,
                "pedidos_fallidos": failed_orders,
                "cumplimiento_entrega_pct": round(delivered_orders / total_orders * 100, 2),
                "cumplimiento_ventana_pct": round(on_time_orders / total_orders * 100, 2),
                "exito_primer_intento_pct": round(first_attempt_success / total_orders * 100, 2),
                "delay_promedio_vs_eta_min": round(avg_delay, 2),
                "tardanza_promedio_min": round(avg_tardiness, 2),
                "desviacion_estandar_tiempo_entrega_min": round(std_delivery_time, 2),
                "alertas_totales": total_alerts,
                "replanificaciones_aprobadas": total_replans,
                "duracion_total_rutas_min": round(total_route_duration, 2),
            }
        ]
    )


# ============================================================
# 12. EXPORTACIÓN DE RESULTADOS
# ============================================================

def save_simulation_outputs(
    result: SimulationResult,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    '''
    Guarda las salidas de simulación en archivos CSV.

    Por defecto se guardan en:
        outputs/simulation/
    '''

    ensure_project_directories()

    if output_dir is None:
        output_dir = OUTPUT_SUBDIRS["simulation"]

    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: dict[str, Path] = {}

    files_to_save = {
        "bitacora_simulacion": (result.event_log, "bitacora_simulacion.csv"),
        "resultados_pedidos": (result.order_results, "resultados_pedidos.csv"),
        "resumen_vehiculos_simulacion": (result.vehicle_summary, "resumen_vehiculos_simulacion.csv"),
        "alertas_operativas": (result.alerts, "alertas_operativas.csv"),
        "evaluaciones_replanificacion": (result.replanning_evaluations, "evaluaciones_replanificacion.csv"),
        "resumen_escenario_simulacion": (result.scenario_summary, "resumen_escenario_simulacion.csv"),
    }

    for key, (df, filename) in files_to_save.items():
        if df is not None and not df.empty:
            path = output_dir / filename
            df.to_csv(path, index=False, encoding="utf-8-sig")
            saved_paths[key] = path

    return saved_paths


# ============================================================
# 13. REPORTES EN CONSOLA
# ============================================================

def format_simulation_report(result: SimulationResult) -> str:
    '''
    Genera un reporte textual de simulación para consola o Streamlit.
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

    if not result.scenario_summary.empty:
        lines.append("")
        lines.append("Resumen del escenario simulado:")
        lines.append(result.scenario_summary.to_string(index=False))

    if not result.vehicle_summary.empty:
        lines.append("")
        lines.append("Resumen por vehículo:")
        lines.append(result.vehicle_summary.to_string(index=False))

    if not result.alerts.empty:
        lines.append("")
        lines.append("Primeras alertas generadas:")
        preview_columns = [
            column for column in [
                "iteration",
                "vehiculo_id",
                "pedido_id",
                "tipo_alerta",
                "nivel_alerta",
                "hora",
                "mensaje",
            ]
            if column in result.alerts.columns
        ]
        lines.append(result.alerts[preview_columns].head(10).to_string(index=False))

    return "\n".join(lines)


def print_simulation_report(result: SimulationResult) -> None:
    '''Imprime el reporte de simulación en consola.'''

    print(format_simulation_report(result))


# ============================================================
# 14. PRUEBA DIRECTA DEL MÓDULO
# ============================================================

if __name__ == "__main__":
    '''
    Permite probar este archivo ejecutando:
        python simulation.py

    Esta prueba:
    1. Crea/verifica plantillas de ejemplo.
    2. Carga datos con data.py.
    3. Ejecuta clustering.
    4. Genera rutas con routing.py.
    5. Simula el escenario DSS completo.
    6. Guarda resultados en outputs/simulation/.
    '''

    from data import create_example_templates, load_dss_data
    from clustering import run_clustering
    from routing import plan_routes

    ensure_project_directories()
    create_example_templates(overwrite=False)

    dss_data = load_dss_data(raise_on_errors=False)

    clustering_result = run_clustering(dss_data)

    if not clustering_result.is_valid:
        print("No se pudo continuar porque clustering.py no generó pedidos válidos.")
        print("Revisa primero el resultado de python clustering.py.")
    else:
        routing_result = plan_routes(
            data_or_df=dss_data,
            pedidos_df=clustering_result.pedidos_clusterizados,
            scenario_name="dss_completo",
        )

        if not routing_result.is_valid:
            print("No se pudo continuar porque routing.py no generó rutas válidas.")
            print("Revisa primero el resultado de python routing.py.")
        else:
            simulation_result = run_simulation(
                data=dss_data,
                routing_result_or_routes=routing_result,
                scenario_name="dss_completo",
                iterations=1,
                seed=SIMULATION.default_seed,
            )

            print_simulation_report(simulation_result)

            if simulation_result.is_valid:
                saved = save_simulation_outputs(simulation_result)

                print("\nArchivos generados:")
                for name, path in saved.items():
                    print(f"  - {name}: {path}")

                print("\nResultado: simulation.py funciona correctamente y la jornada fue simulada.")
            else:
                print("\nResultado: simulation.py encontró errores. Revisa el reporte anterior.")
