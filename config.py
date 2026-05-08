from __future__ import annotations

'''
config.py
Archivo central de configuración del DSS basado en simulación para última milla.

Este archivo NO ejecuta la aplicación Streamlit. Su función es concentrar rutas,
nombres de archivos, columnas esperadas, parámetros de simulación, escenarios,
reglas de seguridad, configuración de ruteo, KPIs y utilidades generales.

La idea es que los demás módulos importen esta configuración para evitar valores
repetidos o escritos manualmente en distintos archivos.
'''

from dataclasses import dataclass
from pathlib import Path
from typing import Any


# ============================================================
# 1. RUTAS PRINCIPALES DEL PROYECTO
# ============================================================

# Carpeta raíz del proyecto. Se calcula automáticamente tomando la ubicación de este archivo.
BASE_DIR: Path = Path(__file__).resolve().parent

# Carpeta donde se guardarán o cargarán los archivos de entrada del DSS.
DATA_DIR: Path = BASE_DIR / "data"

# Carpeta donde se guardarán resultados, mapas, reportes y bitácoras generadas por el DSS.
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

# Subcarpetas internas para ordenar mejor los resultados del sistema.
OUTPUT_SUBDIRS: dict[str, Path] = {
    "routes": OUTPUTS_DIR / "routes",
    "simulation": OUTPUTS_DIR / "simulation",
    "metrics": OUTPUTS_DIR / "metrics",
    "maps": OUTPUTS_DIR / "maps",
    "logs": OUTPUTS_DIR / "logs",
}

# Extensiones aceptadas para los archivos de entrada. data.py usará esto para validar cargas.
ACCEPTED_FILE_EXTENSIONS: tuple[str, ...] = (".xlsx", ".xls", ".csv")


# ============================================================
# 2. ARCHIVOS DE ENTRADA ESTÁNDAR
# ============================================================

# Nombres base recomendados para las plantillas de entrada.
# Más adelante podremos cambiar estos nombres sin modificar la lógica de los demás módulos.
INPUT_FILES: dict[str, str] = {
    "pedidos": "pedidos.xlsx",
    "vehiculos": "vehiculos.xlsx",
    "zonas": "zonas.xlsx",
    "matriz_tiempos": "matriz_tiempos.xlsx",
    "factores_trafico": "factores_trafico.xlsx",
    "matriz_seguridad": "matriz_seguridad.xlsx",
    "tiempos_servicio": "tiempos_servicio.xlsx",
    "parametros": "parametros.xlsx",
}

# Nombres sugeridos para archivos de salida.
OUTPUT_FILES: dict[str, str] = {
    "rutas_iniciales": "rutas_iniciales.csv",
    "rutas_replanificadas": "rutas_replanificadas.csv",
    "bitacora_simulacion": "bitacora_simulacion.csv",
    "alertas_operativas": "alertas_operativas.csv",
    "kpis_resumen": "kpis_resumen.csv",
    "comparacion_escenarios": "comparacion_escenarios.csv",
    "mapa_rutas": "mapa_rutas.html",
}


# ============================================================
# 3. COLUMNAS ESPERADAS POR CADA PLANTILLA
# ============================================================

# Columnas obligatorias. Si falta una de estas columnas, data.py debe reportar error crítico.
REQUIRED_COLUMNS: dict[str, list[str]] = {
    "pedidos": [
        "pedido_id",
        "direccion",
        "distrito",
        "latitud",
        "longitud",
        "volumen_m3",
        "ventana_inicio",
        "ventana_fin",
        "tipo_servicio",
        "condicion_acceso",
    ],
    "vehiculos": [
        "vehiculo_id",
        "capacidad_m3",
        "disponible",
        "hora_inicio",
        "hora_fin",
    ],
    "zonas": [
        "distrito",
        "zona",
    ],
    "matriz_tiempos": [
        "origen_id",
        "destino_id",
        "tiempo_min",
    ],
    "factores_trafico": [
        "zona_origen",
        "zona_destino",
        "franja_horaria",
        "factor_trafico",
        "variacion_min",
        "variacion_moda",
        "variacion_max",
    ],
    "matriz_seguridad": [
        "zona",
        "franja_horaria",
        "nivel_seguridad",
        "penalizacion_min",
        "permitido",
    ],
    "tiempos_servicio": [
        "tipo_servicio",
        "condicion_acceso",
        "servicio_min",
        "servicio_moda",
        "servicio_max",
    ],
    "parametros": [
        "parametro",
        "valor",
    ],
}

# Columnas opcionales. Si no existen, el sistema puede seguir funcionando con valores por defecto.
OPTIONAL_COLUMNS: dict[str, list[str]] = {
    "pedidos": [
        "cliente",
        "telefono",
        "prioridad",
        "observacion",
        "orden_manual",
        "zona",
        "cluster",
    ],
    "vehiculos": [
        "conductor",
        "placa",
        "volumen_ocupado_inicial_m3",
    ],
    "zonas": [
        "macro_zona",
        "descripcion",
    ],
    "matriz_tiempos": [
        "distancia_km",
    ],
    "factores_trafico": [
        "descripcion",
    ],
    "matriz_seguridad": [
        "observacion",
    ],
    "tiempos_servicio": [
        "descripcion",
    ],
    "parametros": [
        "descripcion",
    ],
}

# Tipos de datos esperados de manera referencial. data.py puede usarlos para conversiones y validación.
COLUMN_DTYPES: dict[str, dict[str, str]] = {
    "pedidos": {
        "pedido_id": "str",
        "direccion": "str",
        "distrito": "str",
        "latitud": "float",
        "longitud": "float",
        "volumen_m3": "float",
        "ventana_inicio": "time",
        "ventana_fin": "time",
        "tipo_servicio": "str",
        "condicion_acceso": "str",
    },
    "vehiculos": {
        "vehiculo_id": "str",
        "capacidad_m3": "float",
        "disponible": "bool",
        "hora_inicio": "time",
        "hora_fin": "time",
    },
    "matriz_tiempos": {
        "origen_id": "str",
        "destino_id": "str",
        "tiempo_min": "float",
    },
}


# ============================================================
# 4. CONFIGURACIÓN DEL ALMACÉN ÚNICO
# ============================================================

@dataclass(frozen=True)
class DepotConfig:
    '''
    Representa el punto de salida de todas las rutas.

    En el alcance inicial del prototipo se trabaja con un solo almacén en Callao.
    Las coordenadas son referenciales y luego pueden ajustarse con la dirección real.
    '''

    depot_id: str = "DEPOT"
    nombre: str = "Almacén Callao"
    distrito: str = "Callao"
    zona: str = "CALLAO"
    latitud: float = -12.0500
    longitud: float = -77.1250
    hora_salida_default: str = "08:00"


DEPOT = DepotConfig()


# ============================================================
# 5. ESCENARIOS DE EJECUCIÓN DEL DSS
# ============================================================

# Escenarios principales para comparar la operación actual contra el DSS.
SCENARIOS: dict[str, dict[str, Any]] = {
    "base": {
        "label": "Escenario base",
        "description": "Operación tradicional sin optimización ni replanificación.",
        "use_clustering": False,
        "use_optimization": False,
        "use_dynamic_traffic": True,
        "use_simulation": True,
        "use_safety_rules": False,
        "allow_replanning": False,
        "manual_sequence_column": "orden_manual",
    },
    "dss_planificacion": {
        "label": "DSS con planificación",
        "description": "Agrupa pedidos y genera rutas iniciales optimizadas, sin replanificación durante la jornada.",
        "use_clustering": True,
        "use_optimization": True,
        "use_dynamic_traffic": True,
        "use_simulation": True,
        "use_safety_rules": True,
        "allow_replanning": False,
        "manual_sequence_column": None,
    },
    "dss_completo": {
        "label": "DSS completo",
        "description": "Incluye agrupamiento, ruteo, simulación, alertas y replanificación intra-vehículo.",
        "use_clustering": True,
        "use_optimization": True,
        "use_dynamic_traffic": True,
        "use_simulation": True,
        "use_safety_rules": True,
        "allow_replanning": True,
        "manual_sequence_column": None,
    },
}

# Modos de ejecución. El modo validación sirve para comparar; el modo demo sirve para mostrar funcionamiento.
EXECUTION_MODES: dict[str, dict[str, Any]] = {
    "validacion_automatica": {
        "label": "Validación automática",
        "requires_manual_approval": False,
        "show_step_by_step": False,
        "default_iterations": 10,
    },
    "demostracion_interactiva": {
        "label": "Demostración interactiva",
        "requires_manual_approval": True,
        "show_step_by_step": True,
        "default_iterations": 1,
    },
}

# ============================================================
# 5.1 PERFILES DE SIMULACIÓN POR ESCENARIO
# ============================================================

SCENARIO_SIMULATION_PROFILES: dict[str, dict[str, Any]] = {
    "base": {
        "label": "Perfil de simulación del escenario base",
        "description": (
            "Representa una operación manual o tradicional, con menor control "
            "operativo, mayor variabilidad y sin replanificación."
        ),
        "travel_time_multiplier": 1.18,
        "travel_variability_multiplier": 1.60,
        "service_time_multiplier": 1.12,
        "service_variability_multiplier": 1.35,
        "incident_probability": 0.18,
        "failed_delivery_probability": 0.04,
        "use_dynamic_traffic": True,
        "use_incidents": True,
        "use_safety_rules": False,
        "allow_replanning": False,
    },
    "dss_planificacion": {
        "label": "Perfil de simulación del DSS con planificación",
        "description": (
            "Representa el uso de agrupamiento y ruteo optimizado, reduciendo "
            "la dispersión territorial y parte de la variabilidad operativa."
        ),
        "travel_time_multiplier": 1.00,
        "travel_variability_multiplier": 0.95,
        "service_time_multiplier": 1.00,
        "service_variability_multiplier": 0.95,
        "incident_probability": 0.10,
        "failed_delivery_probability": 0.03,
        "use_dynamic_traffic": True,
        "use_incidents": True,
        "use_safety_rules": True,
        "allow_replanning": False,
    },
    "dss_completo": {
        "label": "Perfil de simulación del DSS completo",
        "description": (
            "Representa planificación, monitoreo, alertas y replanificación "
            "intra-vehículo, con mayor capacidad de respuesta ante desviaciones."
        ),
        "travel_time_multiplier": 0.96,
        "travel_variability_multiplier": 0.85,
        "service_time_multiplier": 0.96,
        "service_variability_multiplier": 0.85,
        "incident_probability": 0.08,
        "failed_delivery_probability": 0.02,
        "use_dynamic_traffic": True,
        "use_incidents": True,
        "use_safety_rules": True,
        "allow_replanning": True,
    },
}

# ============================================================
# 6. PARÁMETROS GENERALES DE SIMULACIÓN
# ============================================================

@dataclass(frozen=True)
class SimulationConfig:
    '''
    Parámetros base de SimPy y de la jornada simulada.

    Los tiempos se manejan en minutos para facilitar cálculos de llegada,
    ventanas horarias, atrasos y duración de servicios.
    '''

    default_seed: int = 42
    default_iterations: int = 10
    jornada_inicio: str = "08:00"
    jornada_duracion_horas: int = 10
    max_simulation_minutes: int = 10 * 60
    delay_threshold_min: int = 60
    supervisor_decision_time_min: int = 5
    incident_probability: float = 0.10
    failed_delivery_probability: float = 0.03
    waiting_probability: float = 0.08
    max_waiting_time_min: int = 20
    register_all_events: bool = True


SIMULATION = SimulationConfig()

# Distribución triangular para variación ligera del tiempo de viaje.
# Se aplica sobre el tiempo base ya ajustado por factor de tráfico.
TRAVEL_TIME_TRIANGULAR: dict[str, float] = {
    "min": 0.90,
    "mode": 1.00,
    "max": 1.15,
}

# Valores por defecto para tiempos de servicio cuando no exista coincidencia en tiempos_servicio.xlsx.
# Todos los valores están expresados en minutos.
DEFAULT_SERVICE_TIMES: dict[str, dict[str, float]] = {
    "entrega_simple": {
        "min": 8,
        "mode": 12,
        "max": 18,
    },
    "entrega_con_instalacion": {
        "min": 20,
        "mode": 30,
        "max": 45,
    },
    "acceso_dificil": {
        "min": 15,
        "mode": 25,
        "max": 40,
    },
    "cliente_no_disponible": {
        "min": 5,
        "mode": 10,
        "max": 20,
    },
}

# Incidencias operativas simulables. simulation.py puede elegir una según probabilidad.
INCIDENT_TYPES: dict[str, dict[str, Any]] = {
    "espera_cliente": {
        "label": "Espera por cliente",
        "duration_triangular": (5, 10, 20),
        "affects_service": True,
    },
    "acceso_complicado": {
        "label": "Acceso complicado",
        "duration_triangular": (8, 15, 30),
        "affects_service": True,
    },
    "demora_estacionamiento": {
        "label": "Demora por estacionamiento",
        "duration_triangular": (5, 12, 25),
        "affects_travel": True,
    },
}


# ============================================================
# 7. FRANJAS HORARIAS Y TRÁFICO
# ============================================================

# Las franjas permiten aplicar factores de tráfico y reglas de seguridad por zona-horario.
# Los límites están en formato HH:MM y serán convertidos a minutos cuando sea necesario.
TIME_BLOCKS: dict[str, dict[str, str]] = {
    "madrugada": {"start": "00:00", "end": "06:59"},
    "manana_punta": {"start": "07:00", "end": "09:59"},
    "media_manana": {"start": "10:00", "end": "11:59"},
    "mediodia": {"start": "12:00", "end": "14:59"},
    "tarde_punta": {"start": "15:00", "end": "18:59"},
    "noche": {"start": "19:00", "end": "23:59"},
}

# Factores de tráfico por defecto si no se encuentra una combinación zona-origen, zona-destino y franja.
DEFAULT_TRAFFIC_FACTORS: dict[str, float] = {
    "madrugada": 0.85,
    "manana_punta": 1.35,
    "media_manana": 1.05,
    "mediodia": 1.15,
    "tarde_punta": 1.45,
    "noche": 1.10,
}

# Factor usado como respaldo si una franja no está definida.
DEFAULT_TRAFFIC_FACTOR: float = 1.00


# ============================================================
# 8. CONFIGURACIÓN DE AGRUPAMIENTO K-MEANS
# ============================================================

CLUSTERING_CONFIG: dict[str, Any] = {
    "enabled_by_default": True,
    "algorithm": "kmeans",
    "random_state": 42,
    "n_init": 10,
    "max_iter": 300,
    "min_orders_per_cluster": 3,
    "max_orders_per_cluster": 12,
    "max_clusters_per_zone": 5,
    "coordinate_columns": ["latitud", "longitud"],
    "group_by_zone": True,
    "cluster_column": "cluster",
}


# ============================================================
# 9. CONFIGURACIÓN DE RUTEO CON OR-TOOLS
# ============================================================

ROUTING_CONFIG: dict[str, Any] = {
    "depot_id": DEPOT.depot_id,
    "return_to_depot": False,
    "time_limit_seconds": 15,
    "solution_limit": 1,
    "first_solution_strategy": "PATH_CHEAPEST_ARC",
    "local_search_metaheuristic": "GUIDED_LOCAL_SEARCH",
    "cost_unit": "minutes",
    "allow_dropping_orders": True,
    "drop_penalty": 10_000,
    "capacity_dimension_name": "Capacity",
    "time_dimension_name": "Time",
    "max_route_duration_min": SIMULATION.max_simulation_minutes,
    "waiting_time_allowed": True,
    "max_waiting_time_per_order_min": 60,
    "objective_weights": {
        "travel_time": 1.00,
        "lateness": 4.00,
        "waiting": 0.50,
        "safety_penalty": 2.00,
        "capacity_overload": 10.00,
    },
}


# ============================================================
# 10. REGLAS DE SEGURIDAD POR ZONA-HORARIO
# ============================================================

# Niveles estándar para interpretar la matriz de seguridad.
SAFETY_LEVELS: dict[str, dict[str, Any]] = {
    "permitido": {
        "penalty_min": 0,
        "is_critical": False,
        "message": "Zona y horario permitidos.",
    },
    "sensible": {
        "penalty_min": 15,
        "is_critical": False,
        "message": "Zona sensible; requiere seguimiento del supervisor.",
    },
    "critico": {
        "penalty_min": 45,
        "is_critical": True,
        "message": "Zona crítica; se recomienda evaluar replanificación.",
    },
}

DEFAULT_SAFETY_LEVEL: str = "permitido"
DEFAULT_SAFETY_PENALTY_MIN: int = 0


# ============================================================
# 11. CONFIGURACIÓN DE ALERTAS Y REPLANIFICACIÓN
# ============================================================

ALERT_CONFIG: dict[str, Any] = {
    "delay_alert_threshold_min": SIMULATION.delay_threshold_min,
    "window_risk_margin_min": 30,
    "service_overrun_margin_min": 15,
    "max_alerts_per_vehicle": 20,
    "alert_levels": ["informativa", "advertencia", "critica"],
}

REPLANNING_CONFIG: dict[str, Any] = {
    "enabled_by_default": True,
    "same_vehicle_only": True,
    "requires_supervisor_approval": True,
    "decision_time_min": SIMULATION.supervisor_decision_time_min,
    "min_pending_orders": 2,
    "max_replans_per_vehicle": 3,
    "trigger_delay_min": SIMULATION.delay_threshold_min,
    "trigger_window_risk": True,
    "trigger_safety_critical": True,
    "trigger_operational_incident": True,
    "preserve_completed_orders": True,
    "preserve_assigned_vehicle": True,
}


# ============================================================
# 12. KPIs DEL DSS
# ============================================================

# Diccionario de indicadores. La columna direction indica si conviene que el valor sea mayor o menor.
KPI_CONFIG: dict[str, dict[str, Any]] = {
    "std_delivery_time": {
        "label": "Desviación estándar de tiempos de entrega",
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
    "first_attempt_success_rate": {
        "label": "Tasa de éxito en primer intento",
        "unit": "%",
        "direction": "higher_is_better",
    },
    "alert_count": {
        "label": "Cantidad de alertas operativas",
        "unit": "alertas",
        "direction": "lower_is_better",
    },
    "replanning_count": {
        "label": "Replanificaciones aplicadas",
        "unit": "replanes",
        "direction": "context_dependent",
    },
}


# ============================================================
# 13. VISUALIZACIÓN, MAPAS Y WAZE
# ============================================================

VISUALIZATION_CONFIG: dict[str, Any] = {
    "map_center_lat": DEPOT.latitud,
    "map_center_lon": DEPOT.longitud,
    "default_zoom_start": 11,
    "show_depot_marker": True,
    "show_order_markers": True,
    "show_vehicle_routes": True,
    "show_alert_markers": True,
    "route_colors": [
        "blue",
        "red",
        "green",
        "purple",
        "orange",
        "darkred",
        "lightred",
        "beige",
        "darkblue",
        "darkgreen",
    ],
    "plot_height": 420,
    "table_height": 420,
}

# Plantilla para generar enlaces de navegación hacia Waze.
# visualization.py reemplazará latitud y longitud según el pedido seleccionado.
WAZE_URL_TEMPLATE: str = "https://waze.com/ul?ll={latitud},{longitud}&navigate=yes"


# ============================================================
# 14. TEXTOS Y ETIQUETAS PARA STREAMLIT
# ============================================================

APP_CONFIG: dict[str, Any] = {
    "page_title": "DSS Última Milla - Lima Metropolitana",
    "page_icon": "🚚",
    "layout": "wide",
    "sidebar_state": "expanded",
    "app_title": "DSS basado en simulación para última milla",
    "app_subtitle": "Planificación, simulación, replanificación y evaluación de rutas en Lima Metropolitana",
    "author_label": "Prototipo académico",
}


# ============================================================
# 15. FUNCIONES UTILITARIAS DE CONFIGURACIÓN
# ============================================================

def ensure_project_directories() -> None:
    '''
    Crea las carpetas principales si todavía no existen.

    Esta función se llamará al iniciar app.py para garantizar que data/ y outputs/
    estén disponibles antes de cargar archivos o exportar resultados.
    '''

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    for folder in OUTPUT_SUBDIRS.values():
        folder.mkdir(parents=True, exist_ok=True)


def get_input_path(input_name: str) -> Path:
    '''
    Devuelve la ruta esperada de un archivo de entrada según su nombre lógico.

    Ejemplo:
        get_input_path("pedidos") -> data/pedidos.xlsx
    '''

    if input_name not in INPUT_FILES:
        valid_names = ", ".join(INPUT_FILES.keys())
        raise KeyError(f"Archivo de entrada no reconocido: {input_name}. Opciones válidas: {valid_names}")

    return DATA_DIR / INPUT_FILES[input_name]


def get_output_path(output_name: str, subdir: str | None = None) -> Path:
    '''
    Devuelve una ruta de salida para guardar resultados.

    Si output_name existe en OUTPUT_FILES, usa el nombre estándar.
    Si no existe, asume que output_name ya es un nombre de archivo válido.
    '''

    filename = OUTPUT_FILES.get(output_name, output_name)

    if subdir is None:
        return OUTPUTS_DIR / filename

    if subdir not in OUTPUT_SUBDIRS:
        valid_subdirs = ", ".join(OUTPUT_SUBDIRS.keys())
        raise KeyError(f"Subcarpeta de salida no reconocida: {subdir}. Opciones válidas: {valid_subdirs}")

    return OUTPUT_SUBDIRS[subdir] / filename


def hhmm_to_minutes(value: str) -> int:
    '''
    Convierte una hora en formato HH:MM a minutos desde las 00:00.

    Ejemplo:
        "08:30" -> 510
    '''

    if not isinstance(value, str) or ":" not in value:
        raise ValueError(f"Hora inválida: {value}. Debe estar en formato HH:MM")

    hour_text, minute_text = value.strip().split(":", maxsplit=1)
    hour = int(hour_text)
    minute = int(minute_text)

    if hour < 0 or hour > 23 or minute < 0 or minute > 59:
        raise ValueError(f"Hora fuera de rango: {value}. Debe estar entre 00:00 y 23:59")

    return hour * 60 + minute


def minutes_to_hhmm(minutes: float | int) -> str:
    '''
    Convierte minutos desde las 00:00 a formato HH:MM.

    Si el valor supera 24 horas, se normaliza usando módulo 24 para mantener formato horario.
    '''

    total_minutes = int(round(minutes)) % (24 * 60)
    hour = total_minutes // 60
    minute = total_minutes % 60
    return f"{hour:02d}:{minute:02d}"


def resolve_time_block(minutes_or_hhmm: int | float | str) -> str:
    '''
    Identifica la franja horaria correspondiente a una hora específica.

    Acepta minutos numéricos o texto en formato HH:MM.
    Devuelve una clave de TIME_BLOCKS, por ejemplo: "manana_punta".
    '''

    if isinstance(minutes_or_hhmm, str):
        minutes = hhmm_to_minutes(minutes_or_hhmm)
    else:
        minutes = int(minutes_or_hhmm) % (24 * 60)

    for block_name, limits in TIME_BLOCKS.items():
        start_min = hhmm_to_minutes(limits["start"])
        end_min = hhmm_to_minutes(limits["end"])

        if start_min <= minutes <= end_min:
            return block_name

    return "noche"


def get_default_traffic_factor(time_block: str) -> float:
    '''
    Devuelve el factor de tráfico por defecto para una franja horaria.

    Si la franja no existe, retorna DEFAULT_TRAFFIC_FACTOR.
    '''

    return DEFAULT_TRAFFIC_FACTORS.get(time_block, DEFAULT_TRAFFIC_FACTOR)


def get_safety_penalty(level: str | None) -> int:
    '''
    Devuelve la penalización en minutos asociada a un nivel de seguridad.

    Se usa como criterio adicional para alertas, evaluación de ruta y replanificación.
    '''

    if level is None:
        return DEFAULT_SAFETY_PENALTY_MIN

    normalized_level = str(level).strip().lower()
    return int(SAFETY_LEVELS.get(normalized_level, {}).get("penalty_min", DEFAULT_SAFETY_PENALTY_MIN))


def get_scenario_config(scenario_name: str) -> dict[str, Any]:
    '''
    Devuelve la configuración de un escenario.

    Se lanza error si el escenario no existe, para evitar corridas con nombres mal escritos.
    '''

    if scenario_name not in SCENARIOS:
        valid_scenarios = ", ".join(SCENARIOS.keys())
        raise KeyError(f"Escenario no reconocido: {scenario_name}. Opciones válidas: {valid_scenarios}")

    return SCENARIOS[scenario_name].copy()


def list_required_columns(table_name: str) -> list[str]:
    '''
    Devuelve las columnas obligatorias de una plantilla.

    data.py usará esta función para validar si el archivo cargado tiene la estructura mínima.
    '''

    if table_name not in REQUIRED_COLUMNS:
        valid_tables = ", ".join(REQUIRED_COLUMNS.keys())
        raise KeyError(f"Tabla no reconocida: {table_name}. Opciones válidas: {valid_tables}")

    return REQUIRED_COLUMNS[table_name].copy()


def normalize_text(value: Any) -> str:
    '''
    Normaliza textos simples para comparar nombres de zonas, distritos o categorías.

    Esta función no reemplaza una limpieza avanzada, pero ayuda a reducir errores por
    espacios, mayúsculas o valores nulos.
    '''

    if value is None:
        return ""

    return str(value).strip().lower()


def get_waze_url(latitud: float, longitud: float) -> str:
    '''
    Construye un enlace de navegación hacia Waze para una coordenada específica.
    '''

    return WAZE_URL_TEMPLATE.format(latitud=latitud, longitud=longitud)


def print_config_summary() -> None:
    '''
    Muestra un resumen rápido de configuración en consola.

    Sirve para probar que config.py carga correctamente antes de avanzar con data.py.
    '''

    print("Configuración cargada correctamente.")
    print(f"Carpeta base: {BASE_DIR}")
    print(f"Carpeta data: {DATA_DIR}")
    print(f"Carpeta outputs: {OUTPUTS_DIR}")
    print(f"Escenarios disponibles: {', '.join(SCENARIOS.keys())}")
    print(f"Almacén: {DEPOT.nombre} ({DEPOT.latitud}, {DEPOT.longitud})")


# ============================================================
# 16. EXPORTACIÓN CONTROLADA DE NOMBRES
# ============================================================

__all__ = [
    "BASE_DIR",
    "DATA_DIR",
    "OUTPUTS_DIR",
    "OUTPUT_SUBDIRS",
    "ACCEPTED_FILE_EXTENSIONS",
    "INPUT_FILES",
    "OUTPUT_FILES",
    "REQUIRED_COLUMNS",
    "OPTIONAL_COLUMNS",
    "COLUMN_DTYPES",
    "DEPOT",
    "SCENARIOS",
    "SCENARIO_SIMULATION_PROFILES",
    "EXECUTION_MODES",
    "SIMULATION",
    "TRAVEL_TIME_TRIANGULAR",
    "DEFAULT_SERVICE_TIMES",
    "INCIDENT_TYPES",
    "TIME_BLOCKS",
    "DEFAULT_TRAFFIC_FACTORS",
    "DEFAULT_TRAFFIC_FACTOR",
    "CLUSTERING_CONFIG",
    "ROUTING_CONFIG",
    "SAFETY_LEVELS",
    "DEFAULT_SAFETY_LEVEL",
    "DEFAULT_SAFETY_PENALTY_MIN",
    "ALERT_CONFIG",
    "REPLANNING_CONFIG",
    "KPI_CONFIG",
    "VISUALIZATION_CONFIG",
    "WAZE_URL_TEMPLATE",
    "APP_CONFIG",
    "ensure_project_directories",
    "get_input_path",
    "get_output_path",
    "hhmm_to_minutes",
    "minutes_to_hhmm",
    "resolve_time_block",
    "get_default_traffic_factor",
    "get_safety_penalty",
    "get_scenario_config",
    "list_required_columns",
    "normalize_text",
    "get_waze_url",
]


# Permite probar este archivo ejecutando: python config.py
if __name__ == "__main__":
    ensure_project_directories()
    print_config_summary()
