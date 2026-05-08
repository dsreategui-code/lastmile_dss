from __future__ import annotations

'''
routing.py
Módulo de planificación y replanificación de rutas para el DSS de última milla.

Este archivo convierte los pedidos preparados y clusterizados en rutas operativas
por vehículo. Para ello utiliza OR-Tools, considerando restricciones como:
- capacidad vehicular;
- volumen de pedidos;
- ventanas horarias;
- matriz base de tiempos;
- tiempos de servicio;
- reglas de seguridad por zona-horario;
- posibilidad de dejar pedidos no asignados cuando no existe solución factible.

Este módulo todavía NO simula la operación. La simulación dinámica se hará luego
en simulation.py. Aquí se genera la ruta inicial planificada que servirá como
entrada para la simulación.

Responsabilidades principales:
1. Preparar nodos de ruteo: almacén + pedidos.
2. Preparar vehículos disponibles.
3. Construir matriz de tiempos para OR-Tools.
4. Resolver el problema de ruteo con capacidad y ventanas horarias.
5. Generar rutas iniciales por vehículo.
6. Identificar pedidos no asignados.
7. Guardar resultados en outputs/routes/.
8. Incluir una función base para replanificación intra-vehículo.
'''

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import math

import numpy as np
import pandas as pd

try:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
except ImportError:
    pywrapcp = None
    routing_enums_pb2 = None

from config import (
    DEPOT,
    ROUTING_CONFIG,
    REPLANNING_CONFIG,
    SCENARIOS,
    OUTPUT_SUBDIRS,
    ensure_project_directories,
    get_safety_penalty,
    hhmm_to_minutes,
    minutes_to_hhmm,
    resolve_time_block,
)


# ============================================================
# 1. ESTRUCTURAS DE RESULTADO
# ============================================================

@dataclass
class RoutingModelData:
    '''
    Contiene las estructuras internas que OR-Tools necesita para resolver rutas.

    nodes:
        Tabla de nodos. Incluye el almacén en la posición 0 y los pedidos desde
        la posición 1.

    vehicles:
        Vehículos disponibles para la planificación.

    time_matrix:
        Matriz numérica de tiempos entre nodos, expresada en minutos.

    demands:
        Volumen de cada nodo convertido a unidades enteras.

    vehicle_capacities:
        Capacidad de cada vehículo convertida a unidades enteras.

    service_times:
        Tiempo de servicio de cada nodo. El almacén tiene servicio 0.

    safety_penalties:
        Penalización de seguridad por nodo, en minutos.

    time_windows:
        Ventanas horarias por nodo, expresadas en minutos desde 00:00.

    vehicle_time_windows:
        Horario operativo por vehículo.
    '''

    nodes: pd.DataFrame
    vehicles: pd.DataFrame
    time_matrix: list[list[int]]
    demands: list[int]
    vehicle_capacities: list[int]
    service_times: list[int]
    safety_penalties: list[int]
    time_windows: list[tuple[int, int]]
    vehicle_time_windows: list[tuple[int, int]]
    volume_scale: int = 1000


@dataclass
class RoutingResult:
    '''
    Contenedor principal del resultado de ruteo.

    routes:
        Detalle de cada pedido asignado a cada vehículo.

    route_summary:
        Resumen por vehículo.

    unassigned_orders:
        Pedidos que no pudieron asignarse.

    model_data:
        Estructura utilizada para resolver el ruteo.

    errors:
        Errores críticos.

    warnings:
        Advertencias del proceso.

    info:
        Mensajes informativos.
    '''

    routes: pd.DataFrame = field(default_factory=pd.DataFrame)
    route_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    unassigned_orders: pd.DataFrame = field(default_factory=pd.DataFrame)
    model_data: RoutingModelData | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        '''Devuelve True si el proceso tuvo errores críticos.'''
        return bool(self.errors)

    @property
    def is_valid(self) -> bool:
        '''Devuelve True si se generó al menos una ruta utilizable.'''
        return not self.has_errors and not self.routes.empty


# ============================================================
# 2. FUNCIONES AUXILIARES GENERALES
# ============================================================

def normalize_id(value: Any) -> str:
    '''
    Normaliza identificadores de pedidos, vehículos, origen y destino.

    Esto evita errores por espacios o minúsculas.
    '''

    if value is None or pd.isna(value):
        return ""
    return str(value).strip().upper()


def safe_numeric(value: Any, default: float = 0.0) -> float:
    '''
    Convierte un valor a número.

    Si no puede convertirse, devuelve un valor por defecto.
    '''

    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def safe_time_to_minutes(value: Any, default: int = 0) -> int:
    '''
    Convierte una hora a minutos desde 00:00.

    Acepta valores tipo:
    - "08:00"
    - números
    - valores nulos
    '''

    if value is None or pd.isna(value):
        return default

    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric_value = float(value)

        # Si viene como fracción de día de Excel.
        if 0 <= numeric_value < 1:
            return int(round(numeric_value * 24 * 60))

        return int(round(numeric_value))

    text = str(value).strip()

    try:
        return hhmm_to_minutes(text[:5])
    except Exception:
        return default


def parse_bool(value: Any) -> bool:
    '''
    Interpreta diferentes formas de valores booleanos.

    Ejemplos aceptados como verdadero:
    - True
    - 1
    - "si"
    - "sí"
    - "true"
    - "disponible"
    '''

    if value is None or pd.isna(value):
        return False

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(int(value))

    text = str(value).strip().lower()
    return text in {"si", "sí", "s", "yes", "y", "true", "verdadero", "1", "disponible"}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    '''
    Calcula distancia aproximada en kilómetros entre dos coordenadas.

    Se usa solo como respaldo cuando falta un tiempo en la matriz base.
    '''

    earth_radius_km = 6371.0

    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad

    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1_rad)
        * math.cos(lat2_rad)
        * math.sin(delta_lon / 2) ** 2
    )

    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return earth_radius_km * c


def estimate_fallback_travel_time_min(
    origin_row: pd.Series,
    destination_row: pd.Series,
) -> int:
    '''
    Estima tiempo de viaje cuando no existe el par origen-destino en matriz_tiempos.

    Este respaldo evita que el sistema se detenga durante pruebas. En la versión
    final, lo ideal es que la matriz de tiempos esté completa.
    '''

    origin_lat = safe_numeric(origin_row.get("latitud"), DEPOT.latitud)
    origin_lon = safe_numeric(origin_row.get("longitud"), DEPOT.longitud)
    dest_lat = safe_numeric(destination_row.get("latitud"), DEPOT.latitud)
    dest_lon = safe_numeric(destination_row.get("longitud"), DEPOT.longitud)

    distance_km = haversine_km(origin_lat, origin_lon, dest_lat, dest_lon)

    average_speed_kmh = 22.0
    fixed_access_time_min = 6.0

    travel_time = (distance_km / average_speed_kmh) * 60 + fixed_access_time_min
    return int(round(max(5.0, travel_time)))


def get_ortools_first_solution_strategy(strategy_name: str):
    '''
    Convierte el nombre de estrategia definido en config.py a una constante de OR-Tools.
    '''

    default_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC

    if routing_enums_pb2 is None:
        return None

    return getattr(
        routing_enums_pb2.FirstSolutionStrategy,
        strategy_name,
        default_strategy,
    )


def get_ortools_local_search_metaheuristic(metaheuristic_name: str):
    '''
    Convierte el nombre de metaheurística definido en config.py a una constante de OR-Tools.
    '''

    default_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH

    if routing_enums_pb2 is None:
        return None

    return getattr(
        routing_enums_pb2.LocalSearchMetaheuristic,
        metaheuristic_name,
        default_metaheuristic,
    )


# ============================================================
# 3. PREPARACIÓN DE PEDIDOS Y VEHÍCULOS
# ============================================================

def prepare_orders_for_routing(pedidos_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Prepara la tabla de pedidos para el ruteo.

    Esta función no calcula la ruta. Solo asegura que los campos necesarios
    estén disponibles y en formato adecuado.
    '''

    df = pedidos_df.copy()

    if "pedido_id" in df.columns:
        df["pedido_id"] = df["pedido_id"].apply(normalize_id)

    if "zona" not in df.columns:
        df["zona"] = "SIN_ZONA"
    else:
        df["zona"] = df["zona"].fillna("SIN_ZONA").astype(str).str.strip().str.upper()

    if "cluster" not in df.columns:
        df["cluster"] = "SIN_CLUSTER"

    if "volumen_m3" not in df.columns:
        df["volumen_m3"] = 0.0

    df["volumen_m3"] = pd.to_numeric(df["volumen_m3"], errors="coerce").fillna(0.0)

    if "servicio_moda" not in df.columns:
        df["servicio_moda"] = 12

    df["servicio_moda"] = pd.to_numeric(df["servicio_moda"], errors="coerce").fillna(12)

    if "servicio_min" not in df.columns:
        df["servicio_min"] = df["servicio_moda"]

    if "servicio_max" not in df.columns:
        df["servicio_max"] = df["servicio_moda"]

    if "ventana_inicio_min" not in df.columns:
        df["ventana_inicio_min"] = df.get("ventana_inicio", pd.Series(index=df.index)).apply(
            lambda value: safe_time_to_minutes(value, default=0)
        )

    if "ventana_fin_min" not in df.columns:
        df["ventana_fin_min"] = df.get("ventana_fin", pd.Series(index=df.index)).apply(
            lambda value: safe_time_to_minutes(value, default=24 * 60)
        )

    df["ventana_inicio_min"] = pd.to_numeric(df["ventana_inicio_min"], errors="coerce").fillna(0).astype(int)
    df["ventana_fin_min"] = pd.to_numeric(df["ventana_fin_min"], errors="coerce").fillna(24 * 60).astype(int)

    return df


def prepare_vehicles_for_routing(vehiculos_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Prepara la tabla de vehículos para el ruteo.

    Solo se consideran vehículos disponibles.
    '''

    df = vehiculos_df.copy()

    if "vehiculo_id" in df.columns:
        df["vehiculo_id"] = df["vehiculo_id"].apply(normalize_id)

    if "disponible" in df.columns:
        df["disponible"] = df["disponible"].apply(parse_bool)
        df = df[df["disponible"]].copy()

    if "capacidad_m3" not in df.columns:
        df["capacidad_m3"] = 0.0

    df["capacidad_m3"] = pd.to_numeric(df["capacidad_m3"], errors="coerce").fillna(0.0)

    if "hora_inicio" not in df.columns:
        df["hora_inicio"] = DEPOT.hora_salida_default

    if "hora_fin" not in df.columns:
        df["hora_fin"] = "18:00"

    df["hora_inicio_min"] = df["hora_inicio"].apply(
        lambda value: safe_time_to_minutes(value, default=safe_time_to_minutes(DEPOT.hora_salida_default))
    )
    df["hora_fin_min"] = df["hora_fin"].apply(
        lambda value: safe_time_to_minutes(value, default=18 * 60)
    )

    df = df[df["capacidad_m3"] > 0].copy()

    return df.reset_index(drop=True)


def validate_routing_input(
    pedidos_df: pd.DataFrame,
    vehiculos_df: pd.DataFrame,
    matriz_tiempos_df: pd.DataFrame,
) -> tuple[list[str], list[str], list[str]]:
    '''
    Valida si existen los elementos mínimos para planificar rutas.
    '''

    errors: list[str] = []
    warnings: list[str] = []
    info: list[str] = []

    if pedidos_df is None or pedidos_df.empty:
        errors.append("La tabla de pedidos está vacía. No se puede generar rutas.")

    if vehiculos_df is None or vehiculos_df.empty:
        errors.append("La tabla de vehículos está vacía. No se puede generar rutas.")

    if matriz_tiempos_df is None or matriz_tiempos_df.empty:
        warnings.append(
            "La matriz de tiempos está vacía. El sistema usará tiempos estimados por distancia como respaldo."
        )

    required_order_columns = ["pedido_id", "latitud", "longitud", "volumen_m3"]
    if pedidos_df is not None and not pedidos_df.empty:
        missing_order_columns = [column for column in required_order_columns if column not in pedidos_df.columns]
        if missing_order_columns:
            errors.append(
                "Faltan columnas obligatorias en pedidos para ruteo: "
                + ", ".join(missing_order_columns)
                + "."
            )

    required_vehicle_columns = ["vehiculo_id", "capacidad_m3"]
    if vehiculos_df is not None and not vehiculos_df.empty:
        missing_vehicle_columns = [column for column in required_vehicle_columns if column not in vehiculos_df.columns]
        if missing_vehicle_columns:
            errors.append(
                "Faltan columnas obligatorias en vehículos para ruteo: "
                + ", ".join(missing_vehicle_columns)
                + "."
            )

    if pywrapcp is None or routing_enums_pb2 is None:
        errors.append(
            "No se pudo importar OR-Tools. Verifica que la librería ortools esté instalada."
        )

    if not errors:
        info.append(f"Pedidos recibidos para ruteo: {len(pedidos_df)}.")
        info.append(f"Vehículos disponibles para ruteo: {len(vehiculos_df)}.")

    return errors, warnings, info


# ============================================================
# 4. CONSTRUCCIÓN DE NODOS Y MATRICES
# ============================================================

def build_nodes_dataframe(pedidos_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Construye la tabla de nodos para el modelo.

    El nodo 0 siempre será el almacén. Los demás nodos serán pedidos.
    '''

    depot_row = {
        "node_index": 0,
        "node_id": DEPOT.depot_id,
        "pedido_id": DEPOT.depot_id,
        "direccion": DEPOT.nombre,
        "distrito": DEPOT.distrito,
        "zona": DEPOT.zona,
        "cluster": "DEPOT",
        "latitud": DEPOT.latitud,
        "longitud": DEPOT.longitud,
        "volumen_m3": 0.0,
        "servicio_moda": 0.0,
        "servicio_min": 0.0,
        "servicio_max": 0.0,
        "ventana_inicio_min": 0,
        "ventana_fin_min": 24 * 60,
        "is_depot": True,
    }

    orders = pedidos_df.copy()
    orders = orders.reset_index(drop=True)
    orders.insert(0, "node_index", range(1, len(orders) + 1))
    orders["node_id"] = orders["pedido_id"]
    orders["is_depot"] = False

    depot_df = pd.DataFrame([depot_row])
    nodes = pd.concat([depot_df, orders], ignore_index=True, sort=False)

    nodes["node_id"] = nodes["node_id"].apply(normalize_id)
    nodes["pedido_id"] = nodes["pedido_id"].apply(normalize_id)

    return nodes


def build_time_lookup(matriz_tiempos_df: pd.DataFrame) -> dict[tuple[str, str], float]:
    '''
    Convierte matriz_tiempos en un diccionario rápido de consulta.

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


def build_time_matrix(
    nodes_df: pd.DataFrame,
    matriz_tiempos_df: pd.DataFrame,
    return_to_depot: bool = False,
) -> tuple[list[list[int]], list[str]]:
    '''
    Construye la matriz de tiempos para OR-Tools.

    Si falta un par origen-destino, se estima un tiempo aproximado con coordenadas.
    Además, si return_to_depot=False, el retorno final hacia el almacén se deja
    con tiempo 0 para que OR-Tools pueda cerrar la ruta sin obligar retorno real.
    '''

    time_lookup = build_time_lookup(matriz_tiempos_df)
    warnings: list[str] = []

    node_count = len(nodes_df)
    matrix: list[list[int]] = []

    for i in range(node_count):
        origin_row = nodes_df.iloc[i]
        origin_id = normalize_id(origin_row["node_id"])

        row_values: list[int] = []

        for j in range(node_count):
            destination_row = nodes_df.iloc[j]
            destination_id = normalize_id(destination_row["node_id"])

            if i == j:
                row_values.append(0)
                continue

            # Si no se exige retorno al almacén, el arco hacia DEPOT al final no suma tiempo.
            if not return_to_depot and destination_id == DEPOT.depot_id and origin_id != DEPOT.depot_id:
                row_values.append(0)
                continue

            if (origin_id, destination_id) in time_lookup:
                value = int(round(time_lookup[(origin_id, destination_id)]))
            else:
                value = estimate_fallback_travel_time_min(origin_row, destination_row)
                warnings.append(f"Tiempo estimado por respaldo para {origin_id}->{destination_id}.")

            row_values.append(max(0, value))

        matrix.append(row_values)

    # Se limita el número de advertencias para no saturar consola.
    unique_warnings = sorted(set(warnings))
    if len(unique_warnings) > 10:
        unique_warnings = unique_warnings[:10] + ["Existen más pares estimados por respaldo."]

    return matrix, unique_warnings


def build_demands_and_capacities(
    nodes_df: pd.DataFrame,
    vehicles_df: pd.DataFrame,
    volume_scale: int = 1000,
) -> tuple[list[int], list[int]]:
    '''
    Convierte volumen y capacidad de m3 a enteros.

    OR-Tools trabaja mejor con unidades enteras. Por eso:
        1.25 m3 -> 1250 unidades
    '''

    demands = [
        int(round(safe_numeric(value, default=0.0) * volume_scale))
        for value in nodes_df["volumen_m3"].tolist()
    ]

    vehicle_capacities = [
        int(round(safe_numeric(value, default=0.0) * volume_scale))
        for value in vehicles_df["capacidad_m3"].tolist()
    ]

    return demands, vehicle_capacities


def build_service_times(nodes_df: pd.DataFrame) -> list[int]:
    '''
    Construye la lista de tiempos de servicio por nodo.

    El almacén tiene servicio 0.
    '''

    service_times = []

    for _, row in nodes_df.iterrows():
        if bool(row.get("is_depot", False)):
            service_times.append(0)
        else:
            service_times.append(int(round(safe_numeric(row.get("servicio_moda"), default=12))))

    return service_times


def build_time_windows(nodes_df: pd.DataFrame) -> list[tuple[int, int]]:
    '''
    Construye ventanas horarias por nodo.

    Para pedidos se usa ventana_inicio_min y ventana_fin_min.
    Para almacén se permite todo el día.
    '''

    windows: list[tuple[int, int]] = []

    for _, row in nodes_df.iterrows():
        if bool(row.get("is_depot", False)):
            windows.append((0, 24 * 60))
            continue

        start = int(round(safe_numeric(row.get("ventana_inicio_min"), default=0)))
        end = int(round(safe_numeric(row.get("ventana_fin_min"), default=24 * 60)))

        if end <= start:
            end = min(24 * 60, start + 180)

        windows.append((max(0, start), min(24 * 60, end)))

    return windows


def build_vehicle_time_windows(vehicles_df: pd.DataFrame) -> list[tuple[int, int]]:
    '''
    Construye horarios de disponibilidad por vehículo.
    '''

    vehicle_windows: list[tuple[int, int]] = []

    for _, row in vehicles_df.iterrows():
        start = int(round(safe_numeric(row.get("hora_inicio_min"), default=safe_time_to_minutes(DEPOT.hora_salida_default))))
        end = int(round(safe_numeric(row.get("hora_fin_min"), default=18 * 60)))

        if end <= start:
            end = start + int(ROUTING_CONFIG.get("max_route_duration_min", 600))

        vehicle_windows.append((start, end))

    return vehicle_windows


def build_safety_lookup(matriz_seguridad_df: pd.DataFrame) -> dict[tuple[str, str], int]:
    '''
    Convierte matriz_seguridad en un diccionario de penalización.

    Clave:
        (zona, franja_horaria)

    Valor:
        penalizacion_min
    '''

    lookup: dict[tuple[str, str], int] = {}

    if matriz_seguridad_df is None or matriz_seguridad_df.empty:
        return lookup

    required_columns = {"zona", "franja_horaria"}
    if not required_columns.issubset(matriz_seguridad_df.columns):
        return lookup

    for _, row in matriz_seguridad_df.iterrows():
        zona = str(row.get("zona", "SIN_ZONA")).strip().upper()
        franja = str(row.get("franja_horaria", "")).strip().lower()

        if "penalizacion_min" in matriz_seguridad_df.columns and pd.notna(row.get("penalizacion_min")):
            penalty = int(round(safe_numeric(row.get("penalizacion_min"), default=0)))
        else:
            penalty = get_safety_penalty(row.get("nivel_seguridad"))

        lookup[(zona, franja)] = max(0, penalty)

    return lookup


def build_safety_penalties(
    nodes_df: pd.DataFrame,
    matriz_seguridad_df: pd.DataFrame,
    use_safety_rules: bool = True,
) -> list[int]:
    '''
    Calcula una penalización de seguridad por nodo.

    La planificación inicial usa como referencia la ventana de inicio del pedido.
    La evaluación dinámica más precisa se realizará después en simulation.py.
    '''

    if not use_safety_rules:
        return [0 for _ in range(len(nodes_df))]

    safety_lookup = build_safety_lookup(matriz_seguridad_df)
    penalties: list[int] = []

    for _, row in nodes_df.iterrows():
        if bool(row.get("is_depot", False)):
            penalties.append(0)
            continue

        zona = str(row.get("zona", "SIN_ZONA")).strip().upper()
        window_start = int(round(safe_numeric(row.get("ventana_inicio_min"), default=0)))
        time_block = resolve_time_block(window_start)

        penalty = safety_lookup.get((zona, time_block), 0)
        penalties.append(max(0, int(penalty)))

    return penalties


def build_routing_model_data(
    pedidos_df: pd.DataFrame,
    vehiculos_df: pd.DataFrame,
    matriz_tiempos_df: pd.DataFrame,
    matriz_seguridad_df: pd.DataFrame | None = None,
    use_safety_rules: bool = True,
    return_to_depot: bool = False,
) -> tuple[RoutingModelData, list[str]]:
    '''
    Construye toda la información necesaria para resolver el modelo de rutas.
    '''

    nodes = build_nodes_dataframe(pedidos_df)
    time_matrix, matrix_warnings = build_time_matrix(
        nodes_df=nodes,
        matriz_tiempos_df=matriz_tiempos_df,
        return_to_depot=return_to_depot,
    )

    volume_scale = 1000
    demands, vehicle_capacities = build_demands_and_capacities(
        nodes_df=nodes,
        vehicles_df=vehiculos_df,
        volume_scale=volume_scale,
    )

    service_times = build_service_times(nodes)
    time_windows = build_time_windows(nodes)
    vehicle_time_windows = build_vehicle_time_windows(vehiculos_df)
    safety_penalties = build_safety_penalties(
        nodes_df=nodes,
        matriz_seguridad_df=matriz_seguridad_df if matriz_seguridad_df is not None else pd.DataFrame(),
        use_safety_rules=use_safety_rules,
    )

    model_data = RoutingModelData(
        nodes=nodes,
        vehicles=vehiculos_df,
        time_matrix=time_matrix,
        demands=demands,
        vehicle_capacities=vehicle_capacities,
        service_times=service_times,
        safety_penalties=safety_penalties,
        time_windows=time_windows,
        vehicle_time_windows=vehicle_time_windows,
        volume_scale=volume_scale,
    )

    return model_data, matrix_warnings


# ============================================================
# 5. PLANIFICACIÓN OPTIMIZADA CON OR-TOOLS
# ============================================================

def solve_optimized_routes(
    model_data: RoutingModelData,
    allow_dropping_orders: bool = True,
) -> tuple[Any, Any, Any, list[str], list[str]]:
    '''
    Resuelve el modelo de ruteo con OR-Tools.

    Esta versión ajustada busca que el prototipo asigne la mayor cantidad posible
    de pedidos. Para ello:
    - permite que los vehículos inicien más tarde dentro de su jornada;
    - permite esperas amplias entre pedidos;
    - trata la hora fin de ventana como una restricción blanda;
    - penaliza fuertemente los pedidos no asignados.

    Esto es importante porque, en una operación real de última milla, una entrega
    fuera de ventana no necesariamente desaparece de la ruta; más bien se atiende
    con atraso y luego se evalúa su impacto en simulation.py y metrics.py.
    '''

    warnings: list[str] = []
    info: list[str] = []

    node_count = len(model_data.nodes)
    vehicle_count = len(model_data.vehicles)

    starts = [0 for _ in range(vehicle_count)]
    ends = [0 for _ in range(vehicle_count)]

    manager = pywrapcp.RoutingIndexManager(
        node_count,
        vehicle_count,
        starts,
        ends,
    )

    routing = pywrapcp.RoutingModel(manager)

    def time_callback(from_index: int, to_index: int) -> int:
        '''
        Calcula el tiempo para ir de un nodo a otro.

        Incluye:
        - tiempo de viaje base;
        - tiempo de servicio del nodo de origen;
        - penalización de seguridad del nodo destino.
        '''

        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)

        travel_time = model_data.time_matrix[from_node][to_node]
        service_time = model_data.service_times[from_node]
        safety_penalty = model_data.safety_penalties[to_node]

        return int(travel_time + service_time + safety_penalty)

    transit_callback_index = routing.RegisterTransitCallback(time_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    def demand_callback(from_index: int) -> int:
        '''Devuelve la demanda de volumen del nodo.'''

        from_node = manager.IndexToNode(from_index)
        return int(model_data.demands[from_node])

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)

    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,
        model_data.vehicle_capacities,
        True,
        str(ROUTING_CONFIG.get("capacity_dimension_name", "Capacity")),
    )

    time_dimension_name = str(ROUTING_CONFIG.get("time_dimension_name", "Time"))

    # Se permite una espera amplia porque algunos pedidos tienen ventanas de tarde.
    # Esto evita que OR-Tools descarte pedidos solo porque el vehículo tendría que esperar.
    max_waiting_time = 24 * 60

    # Horizonte completo del día. La jornada real se controla con la disponibilidad del vehículo.
    max_time_horizon = 24 * 60

    routing.AddDimension(
        transit_callback_index,
        max_waiting_time,
        max_time_horizon,
        False,
        time_dimension_name,
    )

    time_dimension = routing.GetDimensionOrDie(time_dimension_name)

    # Penalización por llegar después de la ventana horaria.
    # No bloquea la asignación, pero sí hace que el modelo prefiera rutas puntuales.
    lateness_penalty_per_min = 80

    # Ventanas horarias de pedidos.
    for node_index, (start, end) in enumerate(model_data.time_windows):
        if node_index == 0:
            continue

        index = manager.NodeToIndex(node_index)

        # La llegada no debe ser antes del inicio de ventana, salvo que el vehículo espere.
        # El fin de ventana se maneja como restricción blanda, no como bloqueo absoluto.
        time_dimension.CumulVar(index).SetRange(int(start), max_time_horizon)

        # Si llega después del fin de ventana, OR-Tools aplica penalización por minuto de atraso.
        time_dimension.SetCumulVarSoftUpperBound(
            index,
            int(end),
            lateness_penalty_per_min,
        )

    # Horario de inicio y fin de cada vehículo.
    for vehicle_index, (vehicle_start, vehicle_end) in enumerate(model_data.vehicle_time_windows):
        start_index = routing.Start(vehicle_index)
        end_index = routing.End(vehicle_index)

        # Antes el inicio estaba fijado exactamente a las 08:00.
        # Ahora el vehículo puede salir en cualquier momento dentro de su jornada.
        # Esto permite que un vehículo atienda pedidos de tarde sin esperar desde la mañana.
        time_dimension.CumulVar(start_index).SetRange(
            int(vehicle_start),
            int(vehicle_end),
        )

        time_dimension.CumulVar(end_index).SetRange(
            int(vehicle_start),
            int(vehicle_end),
        )

        routing.AddVariableMinimizedByFinalizer(time_dimension.CumulVar(start_index))
        routing.AddVariableMinimizedByFinalizer(time_dimension.CumulVar(end_index))

    # Permite dejar pedidos sin asignar solo como última alternativa.
    if allow_dropping_orders:
        # Se eleva la penalización para que OR-Tools prefiera usar vehículos disponibles
        # antes que dejar pedidos fuera.
        configured_drop_penalty = int(ROUTING_CONFIG.get("drop_penalty", 10_000))
        drop_penalty = max(configured_drop_penalty, 1_000_000)

        for node_index in range(1, node_count):
            routing.AddDisjunction([manager.NodeToIndex(node_index)], drop_penalty)

        info.append(
            f"Se permitió dejar pedidos no asignados, pero con penalización alta: {drop_penalty}."
        )

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = get_ortools_first_solution_strategy(
        str(ROUTING_CONFIG.get("first_solution_strategy", "PATH_CHEAPEST_ARC"))
    )
    search_parameters.local_search_metaheuristic = get_ortools_local_search_metaheuristic(
        str(ROUTING_CONFIG.get("local_search_metaheuristic", "GUIDED_LOCAL_SEARCH"))
    )

    # Se mantiene un tiempo razonable para que el prototipo responda rápido.
    search_parameters.time_limit.seconds = int(ROUTING_CONFIG.get("time_limit_seconds", 15))
    search_parameters.log_search = False

    solution = routing.SolveWithParameters(search_parameters)

    if solution is None:
        warnings.append("OR-Tools no encontró una solución factible con la configuración actual.")
    else:
        info.append("OR-Tools encontró una solución de ruteo.")

    return manager, routing, solution, warnings, info

def extract_solution_routes(
    manager: Any,
    routing: Any,
    solution: Any,
    model_data: RoutingModelData,
    scenario_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    '''
    Extrae las rutas generadas por OR-Tools y las convierte en DataFrames.

    Esta función transforma la solución técnica de OR-Tools en tablas entendibles
    para el operador, supervisor y módulos posteriores.
    '''

    time_dimension = routing.GetDimensionOrDie(str(ROUTING_CONFIG.get("time_dimension_name", "Time")))

    route_records: list[dict[str, Any]] = []
    summary_records: list[dict[str, Any]] = []

    visited_node_indexes: set[int] = set()

    for vehicle_index, vehicle_row in model_data.vehicles.reset_index(drop=True).iterrows():
        vehiculo_id = normalize_id(vehicle_row["vehiculo_id"])
        index = routing.Start(vehicle_index)

        start_time = solution.Value(time_dimension.CumulVar(index))
        previous_node = manager.IndexToNode(index)

        sequence = 0
        cumulative_volume = 0.0
        route_travel_time = 0
        route_service_time = 0
        route_safety_penalty = 0

        first_order = ""
        last_order = ""

        while True:
            next_index = solution.Value(routing.NextVar(index))

            if routing.IsEnd(next_index):
                end_time = solution.Value(time_dimension.CumulVar(next_index))
                break

            current_node = manager.IndexToNode(next_index)
            node_row = model_data.nodes.iloc[current_node]

            pedido_id = normalize_id(node_row["pedido_id"])
            visited_node_indexes.add(current_node)

            sequence += 1

            travel_time = int(model_data.time_matrix[previous_node][current_node])
            service_time = int(model_data.service_times[current_node])
            safety_penalty = int(model_data.safety_penalties[current_node])

            arrival_time = solution.Value(time_dimension.CumulVar(next_index))
            departure_time = arrival_time + service_time

            volume = safe_numeric(node_row.get("volumen_m3"), default=0.0)
            cumulative_volume += volume

            window_start = int(model_data.time_windows[current_node][0])
            window_end = int(model_data.time_windows[current_node][1])

            if arrival_time <= window_end:
                status = "a_tiempo"
            else:
                status = "tarde"

            if sequence == 1:
                first_order = pedido_id

            last_order = pedido_id

            route_travel_time += travel_time
            route_service_time += service_time
            route_safety_penalty += safety_penalty

            route_records.append(
                {
                    "scenario": scenario_name,
                    "vehiculo_id": vehiculo_id,
                    "orden_ruta": sequence,
                    "pedido_id": pedido_id,
                    "node_id": normalize_id(node_row["node_id"]),
                    "cluster": node_row.get("cluster", "SIN_CLUSTER"),
                    "zona": node_row.get("zona", "SIN_ZONA"),
                    "distrito": node_row.get("distrito", ""),
                    "direccion": node_row.get("direccion", ""),
                    "latitud": node_row.get("latitud", np.nan),
                    "longitud": node_row.get("longitud", np.nan),
                    "volumen_m3": round(volume, 3),
                    "volumen_acumulado_m3": round(cumulative_volume, 3),
                    "capacidad_vehiculo_m3": safe_numeric(vehicle_row.get("capacidad_m3"), default=0.0),
                    "utilizacion_capacidad_pct": round(
                        cumulative_volume / safe_numeric(vehicle_row.get("capacidad_m3"), default=1.0) * 100,
                        2,
                    ),
                    "origen_anterior": normalize_id(model_data.nodes.iloc[previous_node]["node_id"]),
                    "tiempo_viaje_plan_min": travel_time,
                    "tiempo_servicio_plan_min": service_time,
                    "penalizacion_seguridad_min": safety_penalty,
                    "ventana_inicio_min": window_start,
                    "ventana_fin_min": window_end,
                    "ventana_inicio": minutes_to_hhmm(window_start),
                    "ventana_fin": minutes_to_hhmm(window_end),
                    "llegada_plan_min": arrival_time,
                    "salida_plan_min": departure_time,
                    "llegada_plan": minutes_to_hhmm(arrival_time),
                    "salida_plan": minutes_to_hhmm(departure_time),
                    "estado_plan": status,
                    "metodo_ruteo": "ortools",
                }
            )

            previous_node = current_node
            index = next_index

        assigned_orders = sequence
        total_capacity = safe_numeric(vehicle_row.get("capacidad_m3"), default=0.0)
        utilization = 0.0 if total_capacity <= 0 else cumulative_volume / total_capacity * 100

        summary_records.append(
            {
                "scenario": scenario_name,
                "vehiculo_id": vehiculo_id,
                "pedidos_asignados": assigned_orders,
                "primer_pedido": first_order,
                "ultimo_pedido": last_order,
                "volumen_total_m3": round(cumulative_volume, 3),
                "capacidad_m3": round(total_capacity, 3),
                "utilizacion_capacidad_pct": round(utilization, 2),
                "hora_inicio_min": start_time,
                "hora_fin_plan_min": end_time,
                "hora_inicio": minutes_to_hhmm(start_time),
                "hora_fin_plan": minutes_to_hhmm(end_time),
                "duracion_ruta_plan_min": max(0, end_time - start_time),
                "tiempo_viaje_total_plan_min": route_travel_time,
                "tiempo_servicio_total_plan_min": route_service_time,
                "penalizacion_seguridad_total_min": route_safety_penalty,
                "estado_ruta": "con_pedidos" if assigned_orders > 0 else "sin_pedidos",
                "metodo_ruteo": "ortools",
            }
        )

    unassigned_records: list[dict[str, Any]] = []

    for node_index in range(1, len(model_data.nodes)):
        index = manager.NodeToIndex(node_index)

        if solution.Value(routing.NextVar(index)) == index:
            node_row = model_data.nodes.iloc[node_index]

            unassigned_records.append(
                {
                    "scenario": scenario_name,
                    "pedido_id": normalize_id(node_row["pedido_id"]),
                    "cluster": node_row.get("cluster", "SIN_CLUSTER"),
                    "zona": node_row.get("zona", "SIN_ZONA"),
                    "distrito": node_row.get("distrito", ""),
                    "direccion": node_row.get("direccion", ""),
                    "volumen_m3": safe_numeric(node_row.get("volumen_m3"), default=0.0),
                    "motivo": "No asignado por restricciones o penalización del modelo.",
                }
            )

    routes_df = pd.DataFrame(route_records)
    summary_df = pd.DataFrame(summary_records)
    unassigned_df = pd.DataFrame(unassigned_records)

    return routes_df, summary_df, unassigned_df


def plan_routes_optimized(
    pedidos_df: pd.DataFrame,
    vehiculos_df: pd.DataFrame,
    matriz_tiempos_df: pd.DataFrame,
    matriz_seguridad_df: pd.DataFrame | None = None,
    scenario_name: str = "dss_planificacion",
    use_safety_rules: bool = True,
) -> RoutingResult:
    '''
    Ejecuta la planificación optimizada de rutas con OR-Tools.
    '''

    pedidos = prepare_orders_for_routing(pedidos_df)
    vehiculos = prepare_vehicles_for_routing(vehiculos_df)

    errors, warnings, info = validate_routing_input(
        pedidos_df=pedidos,
        vehiculos_df=vehiculos,
        matriz_tiempos_df=matriz_tiempos_df,
    )

    if errors:
        return RoutingResult(errors=errors, warnings=warnings, info=info)

    return_to_depot = bool(ROUTING_CONFIG.get("return_to_depot", False))

    model_data, matrix_warnings = build_routing_model_data(
        pedidos_df=pedidos,
        vehiculos_df=vehiculos,
        matriz_tiempos_df=matriz_tiempos_df,
        matriz_seguridad_df=matriz_seguridad_df,
        use_safety_rules=use_safety_rules,
        return_to_depot=return_to_depot,
    )

    warnings.extend(matrix_warnings)

    manager, routing, solution, solver_warnings, solver_info = solve_optimized_routes(
        model_data=model_data,
        allow_dropping_orders=bool(ROUTING_CONFIG.get("allow_dropping_orders", True)),
    )

    warnings.extend(solver_warnings)
    info.extend(solver_info)

    if solution is None:
        return RoutingResult(
            model_data=model_data,
            errors=["No se pudo generar una solución de ruteo optimizada."],
            warnings=warnings,
            info=info,
        )

    routes_df, summary_df, unassigned_df = extract_solution_routes(
        manager=manager,
        routing=routing,
        solution=solution,
        model_data=model_data,
        scenario_name=scenario_name,
    )

    assigned_count = 0 if routes_df.empty else routes_df["pedido_id"].nunique()
    unassigned_count = 0 if unassigned_df.empty else len(unassigned_df)

    info.append(f"Pedidos asignados: {assigned_count}.")
    info.append(f"Pedidos no asignados: {unassigned_count}.")

    if routes_df.empty:
        warnings.append("La solución no asignó pedidos a los vehículos.")

    return RoutingResult(
        routes=routes_df,
        route_summary=summary_df,
        unassigned_orders=unassigned_df,
        model_data=model_data,
        errors=[],
        warnings=warnings,
        info=info,
    )


# ============================================================
# 6. PLANIFICACIÓN MANUAL BASE
# ============================================================

def plan_routes_manual(
    pedidos_df: pd.DataFrame,
    vehiculos_df: pd.DataFrame,
    matriz_tiempos_df: pd.DataFrame,
    scenario_name: str = "base",
) -> RoutingResult:
    '''
    Genera rutas simples para el escenario base.

    Este método representa una operación menos sofisticada. No usa OR-Tools.
    Asigna pedidos según orden manual, ventana horaria o código de pedido,
    respetando capacidad vehicular de forma básica.

    Sirve como punto de comparación frente al DSS optimizado.
    '''

    pedidos = prepare_orders_for_routing(pedidos_df)
    vehiculos = prepare_vehicles_for_routing(vehiculos_df)

    errors: list[str] = []
    warnings: list[str] = []
    info: list[str] = []

    if pedidos.empty:
        errors.append("No hay pedidos para construir rutas base.")

    if vehiculos.empty:
        errors.append("No hay vehículos disponibles para construir rutas base.")

    if errors:
        return RoutingResult(errors=errors, warnings=warnings, info=info)

    if "orden_manual" in pedidos.columns:
        pedidos = pedidos.sort_values(["orden_manual", "ventana_inicio_min", "pedido_id"]).copy()
    else:
        pedidos = pedidos.sort_values(["ventana_inicio_min", "pedido_id"]).copy()

    nodes = build_nodes_dataframe(pedidos)
    time_matrix, matrix_warnings = build_time_matrix(
        nodes_df=nodes,
        matriz_tiempos_df=matriz_tiempos_df,
        return_to_depot=False,
    )
    warnings.extend(matrix_warnings)

    # Relación pedido_id -> node_index para consultar matriz de tiempos.
    node_index_by_order = {
        normalize_id(row["pedido_id"]): int(row["node_index"])
        for _, row in nodes.iterrows()
    }

    vehicle_routes: dict[str, list[str]] = {
        normalize_id(row["vehiculo_id"]): []
        for _, row in vehiculos.iterrows()
    }

    vehicle_remaining_capacity: dict[str, float] = {
        normalize_id(row["vehiculo_id"]): safe_numeric(row["capacidad_m3"], default=0.0)
        for _, row in vehiculos.iterrows()
    }

    unassigned_records: list[dict[str, Any]] = []

    vehicle_ids = list(vehicle_routes.keys())
    vehicle_pointer = 0

    for _, order_row in pedidos.iterrows():
        pedido_id = normalize_id(order_row["pedido_id"])
        volume = safe_numeric(order_row["volumen_m3"], default=0.0)

        assigned = False

        for offset in range(len(vehicle_ids)):
            vehicle_id = vehicle_ids[(vehicle_pointer + offset) % len(vehicle_ids)]

            if vehicle_remaining_capacity[vehicle_id] >= volume:
                vehicle_routes[vehicle_id].append(pedido_id)
                vehicle_remaining_capacity[vehicle_id] -= volume
                vehicle_pointer = (vehicle_pointer + offset + 1) % len(vehicle_ids)
                assigned = True
                break

        if not assigned:
            unassigned_records.append(
                {
                    "scenario": scenario_name,
                    "pedido_id": pedido_id,
                    "cluster": order_row.get("cluster", "SIN_CLUSTER"),
                    "zona": order_row.get("zona", "SIN_ZONA"),
                    "distrito": order_row.get("distrito", ""),
                    "direccion": order_row.get("direccion", ""),
                    "volumen_m3": volume,
                    "motivo": "No asignado por capacidad vehicular en planificación base.",
                }
            )

    route_records: list[dict[str, Any]] = []
    summary_records: list[dict[str, Any]] = []

    for _, vehicle_row in vehiculos.iterrows():
        vehiculo_id = normalize_id(vehicle_row["vehiculo_id"])
        sequence_orders = vehicle_routes[vehiculo_id]

        current_time = int(vehicle_row["hora_inicio_min"])
        start_time = current_time
        previous_node = 0

        cumulative_volume = 0.0
        total_travel_time = 0
        total_service_time = 0

        first_order = ""
        last_order = ""

        for sequence, pedido_id in enumerate(sequence_orders, start=1):
            node_index = node_index_by_order[pedido_id]
            node_row = nodes[nodes["pedido_id"] == pedido_id].iloc[0]

            travel_time = int(time_matrix[previous_node][node_index])
            service_time = int(round(safe_numeric(node_row.get("servicio_moda"), default=12)))

            arrival_time = current_time + travel_time

            window_start = int(round(safe_numeric(node_row.get("ventana_inicio_min"), default=0)))
            window_end = int(round(safe_numeric(node_row.get("ventana_fin_min"), default=24 * 60)))

            # En planificación base se permite esperar si el vehículo llega antes.
            if arrival_time < window_start:
                arrival_time = window_start

            departure_time = arrival_time + service_time
            current_time = departure_time

            status = "a_tiempo" if arrival_time <= window_end else "tarde"

            volume = safe_numeric(node_row.get("volumen_m3"), default=0.0)
            cumulative_volume += volume

            if sequence == 1:
                first_order = pedido_id

            last_order = pedido_id

            total_travel_time += travel_time
            total_service_time += service_time

            route_records.append(
                {
                    "scenario": scenario_name,
                    "vehiculo_id": vehiculo_id,
                    "orden_ruta": sequence,
                    "pedido_id": pedido_id,
                    "node_id": pedido_id,
                    "cluster": node_row.get("cluster", "SIN_CLUSTER"),
                    "zona": node_row.get("zona", "SIN_ZONA"),
                    "distrito": node_row.get("distrito", ""),
                    "direccion": node_row.get("direccion", ""),
                    "latitud": node_row.get("latitud", np.nan),
                    "longitud": node_row.get("longitud", np.nan),
                    "volumen_m3": round(volume, 3),
                    "volumen_acumulado_m3": round(cumulative_volume, 3),
                    "capacidad_vehiculo_m3": safe_numeric(vehicle_row.get("capacidad_m3"), default=0.0),
                    "utilizacion_capacidad_pct": round(
                        cumulative_volume / safe_numeric(vehicle_row.get("capacidad_m3"), default=1.0) * 100,
                        2,
                    ),
                    "origen_anterior": normalize_id(nodes.iloc[previous_node]["node_id"]),
                    "tiempo_viaje_plan_min": travel_time,
                    "tiempo_servicio_plan_min": service_time,
                    "penalizacion_seguridad_min": 0,
                    "ventana_inicio_min": window_start,
                    "ventana_fin_min": window_end,
                    "ventana_inicio": minutes_to_hhmm(window_start),
                    "ventana_fin": minutes_to_hhmm(window_end),
                    "llegada_plan_min": arrival_time,
                    "salida_plan_min": departure_time,
                    "llegada_plan": minutes_to_hhmm(arrival_time),
                    "salida_plan": minutes_to_hhmm(departure_time),
                    "estado_plan": status,
                    "metodo_ruteo": "manual_base",
                }
            )

            previous_node = node_index

        total_capacity = safe_numeric(vehicle_row.get("capacidad_m3"), default=0.0)
        utilization = 0.0 if total_capacity <= 0 else cumulative_volume / total_capacity * 100

        summary_records.append(
            {
                "scenario": scenario_name,
                "vehiculo_id": vehiculo_id,
                "pedidos_asignados": len(sequence_orders),
                "primer_pedido": first_order,
                "ultimo_pedido": last_order,
                "volumen_total_m3": round(cumulative_volume, 3),
                "capacidad_m3": round(total_capacity, 3),
                "utilizacion_capacidad_pct": round(utilization, 2),
                "hora_inicio_min": start_time,
                "hora_fin_plan_min": current_time,
                "hora_inicio": minutes_to_hhmm(start_time),
                "hora_fin_plan": minutes_to_hhmm(current_time),
                "duracion_ruta_plan_min": max(0, current_time - start_time),
                "tiempo_viaje_total_plan_min": total_travel_time,
                "tiempo_servicio_total_plan_min": total_service_time,
                "penalizacion_seguridad_total_min": 0,
                "estado_ruta": "con_pedidos" if sequence_orders else "sin_pedidos",
                "metodo_ruteo": "manual_base",
            }
        )

    routes_df = pd.DataFrame(route_records)
    summary_df = pd.DataFrame(summary_records)
    unassigned_df = pd.DataFrame(unassigned_records)

    info.append("Se generaron rutas base mediante asignación manual simplificada.")
    info.append(f"Pedidos asignados: {0 if routes_df.empty else routes_df['pedido_id'].nunique()}.")
    info.append(f"Pedidos no asignados: {len(unassigned_df)}.")

    return RoutingResult(
        routes=routes_df,
        route_summary=summary_df,
        unassigned_orders=unassigned_df,
        errors=[],
        warnings=warnings,
        info=info,
    )


# ============================================================
# 7. FUNCIÓN PRINCIPAL DE RUTEO
# ============================================================

def plan_routes(
    data_or_df: Any,
    pedidos_df: pd.DataFrame | None = None,
    scenario_name: str = "dss_planificacion",
) -> RoutingResult:
    '''
    Función principal para generar rutas.

    Puede recibir:
    - un objeto DSSData de data.py;
    - o un DataFrame de pedidos junto con tablas adicionales.

    Uso recomendado:
        routing_result = plan_routes(dss_data, pedidos_df=pedidos_clusterizados)

    Si scenario_name = "base", se usa planificación manual simplificada.
    Si scenario_name = "dss_planificacion" o "dss_completo", se usa OR-Tools.
    '''

    if scenario_name not in SCENARIOS:
        return RoutingResult(
            errors=[
                f"Escenario no reconocido: {scenario_name}. "
                f"Opciones válidas: {', '.join(SCENARIOS.keys())}."
            ]
        )

    scenario_config = SCENARIOS[scenario_name]

    if hasattr(data_or_df, "vehiculos"):
        vehiculos = data_or_df.vehiculos
        matriz_tiempos = data_or_df.matriz_tiempos
        matriz_seguridad = data_or_df.matriz_seguridad

        if pedidos_df is None:
            if hasattr(data_or_df, "pedidos_operativos"):
                pedidos = data_or_df.pedidos_operativos
            else:
                pedidos = data_or_df.pedidos
        else:
            pedidos = pedidos_df

    elif isinstance(data_or_df, pd.DataFrame):
        pedidos = data_or_df if pedidos_df is None else pedidos_df
        return RoutingResult(
            errors=[
                "Cuando se entrega solo un DataFrame, también se necesitan vehículos, matriz de tiempos "
                "y matriz de seguridad. Usa preferentemente el objeto DSSData generado por data.py."
            ]
        )
    else:
        return RoutingResult(
            errors=[
                "Entrada no reconocida. Se esperaba un objeto DSSData o un DataFrame de pedidos."
            ]
        )

    use_optimization = bool(scenario_config.get("use_optimization", True))
    use_safety_rules = bool(scenario_config.get("use_safety_rules", True))

    if not use_optimization:
        return plan_routes_manual(
            pedidos_df=pedidos,
            vehiculos_df=vehiculos,
            matriz_tiempos_df=matriz_tiempos,
            scenario_name=scenario_name,
        )

    return plan_routes_optimized(
        pedidos_df=pedidos,
        vehiculos_df=vehiculos,
        matriz_tiempos_df=matriz_tiempos,
        matriz_seguridad_df=matriz_seguridad,
        scenario_name=scenario_name,
        use_safety_rules=use_safety_rules,
    )


# ============================================================
# 8. REPLANIFICACIÓN INTRA-VEHÍCULO
# ============================================================

def replan_pending_orders_for_vehicle(
    data: Any,
    vehiculo_id: str,
    pending_orders_df: pd.DataFrame,
    current_location_id: str | None = None,
    current_time_min: int | None = None,
) -> RoutingResult:
    '''
    Replanifica únicamente los pedidos pendientes de un vehículo.

    Esta función respeta el alcance del prototipo:
    - no transfiere pedidos entre vehículos;
    - no cambia la carga asignada;
    - solo reordena la secuencia pendiente del mismo vehículo.

    Parámetros:
        data:
            Objeto DSSData.

        vehiculo_id:
            Vehículo afectado.

        pending_orders_df:
            Pedidos pendientes del vehículo.

        current_location_id:
            Punto actual del vehículo. Por ahora se conserva como dato informativo.

        current_time_min:
            Hora actual simulada en minutos. Si se entrega, se ajusta la hora de inicio
            del vehículo para la replanificación.
    '''

    normalized_vehicle_id = normalize_id(vehiculo_id)

    if pending_orders_df is None or pending_orders_df.empty:
        return RoutingResult(
            warnings=["No hay pedidos pendientes para replanificar."],
            info=[f"Vehículo evaluado: {normalized_vehicle_id}."],
        )

    if not hasattr(data, "vehiculos"):
        return RoutingResult(errors=["No se recibió un objeto DSSData válido para replanificación."])

    vehiculos = data.vehiculos.copy()
    vehiculos["vehiculo_id"] = vehiculos["vehiculo_id"].apply(normalize_id)
    vehiculo_filtrado = vehiculos[vehiculos["vehiculo_id"] == normalized_vehicle_id].copy()

    if vehiculo_filtrado.empty:
        return RoutingResult(errors=[f"No se encontró el vehículo {normalized_vehicle_id} para replanificar."])

    if current_time_min is not None:
        vehiculo_filtrado["hora_inicio"] = minutes_to_hhmm(current_time_min)
        vehiculo_filtrado["hora_inicio_min"] = int(current_time_min)

    max_replans = int(REPLANNING_CONFIG.get("max_replans_per_vehicle", 3))

    result = plan_routes_optimized(
        pedidos_df=pending_orders_df,
        vehiculos_df=vehiculo_filtrado,
        matriz_tiempos_df=data.matriz_tiempos,
        matriz_seguridad_df=data.matriz_seguridad,
        scenario_name="replanificacion",
        use_safety_rules=True,
    )

    result.info.append(f"Replanificación intra-vehículo para {normalized_vehicle_id}.")
    result.info.append(f"Punto actual reportado: {current_location_id or 'no especificado'}.")
    result.info.append(f"Máximo de replanificaciones sugerido por vehículo: {max_replans}.")

    return result


# ============================================================
# 9. EXPORTACIÓN DE RESULTADOS
# ============================================================

def save_routing_outputs(
    result: RoutingResult,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    '''
    Guarda las salidas del ruteo en archivos CSV.

    Por defecto se guardan en:
        outputs/routes/
    '''

    ensure_project_directories()

    if output_dir is None:
        output_dir = OUTPUT_SUBDIRS["routes"]

    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: dict[str, Path] = {}

    routes_path = output_dir / "rutas_iniciales.csv"
    summary_path = output_dir / "resumen_rutas.csv"
    unassigned_path = output_dir / "pedidos_no_asignados.csv"

    if not result.routes.empty:
        result.routes.to_csv(routes_path, index=False, encoding="utf-8-sig")
        saved_paths["rutas_iniciales"] = routes_path

    if not result.route_summary.empty:
        result.route_summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
        saved_paths["resumen_rutas"] = summary_path

    if not result.unassigned_orders.empty:
        result.unassigned_orders.to_csv(unassigned_path, index=False, encoding="utf-8-sig")
        saved_paths["pedidos_no_asignados"] = unassigned_path

    return saved_paths


# ============================================================
# 10. REPORTES EN CONSOLA
# ============================================================

def format_routing_report(result: RoutingResult) -> str:
    '''
    Genera un reporte textual del ruteo para consola o Streamlit.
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

    if not result.route_summary.empty:
        lines.append("")
        lines.append("Resumen de rutas:")
        lines.append(result.route_summary.to_string(index=False))

    if not result.unassigned_orders.empty:
        lines.append("")
        lines.append("Pedidos no asignados:")
        lines.append(result.unassigned_orders.to_string(index=False))

    return "\n".join(lines)


def print_routing_report(result: RoutingResult) -> None:
    '''Imprime el reporte de ruteo en consola.'''

    print(format_routing_report(result))


# ============================================================
# 11. PRUEBA DIRECTA DEL MÓDULO
# ============================================================

if __name__ == "__main__":
    '''
    Permite probar este archivo ejecutando:
        python routing.py

    Esta prueba:
    1. Crea/verifica las plantillas de ejemplo.
    2. Carga datos con data.py.
    3. Ejecuta clustering con clustering.py.
    4. Genera rutas iniciales con OR-Tools.
    5. Guarda resultados en outputs/routes/.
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
        routing_result = plan_routes(
            data_or_df=dss_data,
            pedidos_df=clustering_result.pedidos_clusterizados,
            scenario_name="dss_planificacion",
        )

        print_routing_report(routing_result)

        if routing_result.is_valid:
            saved = save_routing_outputs(routing_result)

            print("\nArchivos generados:")
            for name, path in saved.items():
                print(f"  - {name}: {path}")

            print("\nResultado: routing.py funciona correctamente y las rutas iniciales fueron generadas.")
        else:
            print("\nResultado: routing.py encontró errores. Revisa el reporte anterior.")
