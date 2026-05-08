from __future__ import annotations

'''
data.py
Módulo de carga, validación, limpieza y preparación de datos para el DSS.

Este archivo se encarga de convertir los archivos Excel/CSV ubicados en data/
en tablas limpias y listas para los siguientes módulos del proyecto:
clustering.py, routing.py, simulation.py, metrics.py y visualization.py.

Responsabilidades principales:
1. Leer archivos Excel o CSV.
2. Normalizar nombres de columnas.
3. Validar columnas obligatorias.
4. Convertir tipos de datos importantes.
5. Relacionar pedidos con zonas operativas.
6. Preparar una base operativa enriquecida.
7. Crear plantillas de ejemplo para probar el sistema.
'''

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any
import math
import re
import unicodedata

import numpy as np
import pandas as pd

from config import (
    ACCEPTED_FILE_EXTENSIONS,
    DATA_DIR,
    DEFAULT_SAFETY_LEVEL,
    DEFAULT_SERVICE_TIMES,
    DEFAULT_TRAFFIC_FACTORS,
    DEPOT,
    INPUT_FILES,
    REQUIRED_COLUMNS,
    SAFETY_LEVELS,
    TIME_BLOCKS,
    TRAVEL_TIME_TRIANGULAR,
    ensure_project_directories,
    get_input_path,
    get_safety_penalty,
    get_waze_url,
    hhmm_to_minutes,
    minutes_to_hhmm,
)


# ============================================================
# 1. ALIAS DE COLUMNAS
# ============================================================

'''
Este diccionario permite que el sistema sea tolerante con algunos nombres
alternativos de columnas. Por ejemplo, si una plantilla usa "codigo_pedido",
el sistema lo puede interpretar como "pedido_id".

La recomendación es usar los nombres estándar definidos en config.py, pero estos
alias ayudan durante la etapa inicial del prototipo.
'''
COLUMN_ALIASES: dict[str, str] = {
    # Pedidos
    "codigo_pedido": "pedido_id",
    "cod_pedido": "pedido_id",
    "id_pedido": "pedido_id",
    "pedido": "pedido_id",
    "direccion_cliente": "direccion",
    "ubicacion": "direccion",
    "lat": "latitud",
    "latitude": "latitud",
    "lon": "longitud",
    "lng": "longitud",
    "longitude": "longitud",
    "volumen": "volumen_m3",
    "m3": "volumen_m3",
    "ventana_inicio_hora": "ventana_inicio",
    "inicio_ventana": "ventana_inicio",
    "ventana_fin_hora": "ventana_fin",
    "fin_ventana": "ventana_fin",
    "servicio": "tipo_servicio",
    "tipo_atencion": "tipo_servicio",
    "acceso": "condicion_acceso",

    # Vehículos
    "codigo_vehiculo": "vehiculo_id",
    "id_vehiculo": "vehiculo_id",
    "vehiculo": "vehiculo_id",
    "capacidad": "capacidad_m3",
    "disponibilidad": "disponible",
    "inicio_jornada": "hora_inicio",
    "fin_jornada": "hora_fin",

    # Matriz de tiempos
    "origen": "origen_id",
    "destino": "destino_id",
    "tiempo": "tiempo_min",
    "tiempo_base": "tiempo_min",
    "tiempo_base_min": "tiempo_min",

    # Tráfico
    "origen_zona": "zona_origen",
    "destino_zona": "zona_destino",
    "franja": "franja_horaria",
    "bloque_horario": "franja_horaria",
    "factor": "factor_trafico",

    # Seguridad
    "nivel": "nivel_seguridad",
    "penalizacion": "penalizacion_min",

    # Tiempos de servicio
    "servicio_minimo": "servicio_min",
    "servicio_probable": "servicio_moda",
    "servicio_mas_probable": "servicio_moda",
    "servicio_maximo": "servicio_max",
}


# ============================================================
# 2. ESTRUCTURAS DE DATOS DEL MÓDULO
# ============================================================

@dataclass
class TableValidationResult:
    '''
    Guarda el resultado de validación de una tabla específica.

    errors: errores críticos que deben corregirse.
    warnings: advertencias que no siempre detienen el sistema, pero deben revisarse.
    info: mensajes informativos sobre acciones realizadas automáticamente.
    '''

    table_name: str
    rows: int = 0
    columns: list[str] = field(default_factory=list)
    missing_required_columns: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        '''Devuelve True si la tabla tiene errores críticos.'''
        return bool(self.errors or self.missing_required_columns)

    @property
    def is_valid(self) -> bool:
        '''Devuelve True si la tabla no tiene errores críticos.'''
        return not self.has_errors


@dataclass
class DSSData:
    '''
    Contenedor central de datos ya preparados.

    Este objeto permite pasar todas las tablas limpias entre módulos sin tener
    que manejar muchos DataFrames separados en app.py.
    '''

    pedidos: pd.DataFrame = field(default_factory=pd.DataFrame)
    pedidos_operativos: pd.DataFrame = field(default_factory=pd.DataFrame)
    vehiculos: pd.DataFrame = field(default_factory=pd.DataFrame)
    zonas: pd.DataFrame = field(default_factory=pd.DataFrame)
    matriz_tiempos: pd.DataFrame = field(default_factory=pd.DataFrame)
    factores_trafico: pd.DataFrame = field(default_factory=pd.DataFrame)
    matriz_seguridad: pd.DataFrame = field(default_factory=pd.DataFrame)
    tiempos_servicio: pd.DataFrame = field(default_factory=pd.DataFrame)
    parametros: dict[str, Any] = field(default_factory=dict)
    validation_results: list[TableValidationResult] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        '''Devuelve True si alguna tabla presentó errores críticos.'''
        return any(result.has_errors for result in self.validation_results)

    def get_table(self, table_name: str) -> pd.DataFrame:
        '''Permite obtener una tabla por nombre lógico.'''
        if not hasattr(self, table_name):
            raise KeyError(f"Tabla no reconocida dentro de DSSData: {table_name}")
        value = getattr(self, table_name)
        if not isinstance(value, pd.DataFrame):
            raise TypeError(f"El atributo {table_name} no es un DataFrame.")
        return value


# ============================================================
# 3. FUNCIONES DE NORMALIZACIÓN GENERAL
# ============================================================

def standardize_text(value: Any) -> str:
    '''
    Convierte un texto a una forma simple para comparaciones internas.

    Ejemplo:
        "San Martín de Porres" -> "san_martin_de_porres"
    '''

    if value is None or pd.isna(value):
        return ""

    text = str(value).strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_")


def normalize_key(value: Any) -> str:
    '''
    Genera una clave en mayúsculas para zonas, distritos e identificadores.

    Se usa para unir tablas aunque existan diferencias de mayúsculas, espacios
    o tildes.
    '''

    return standardize_text(value).upper()


def standardize_column_name(column_name: Any) -> str:
    '''Normaliza el nombre de una columna y aplica alias si existe.'''

    clean_name = standardize_text(column_name)
    return COLUMN_ALIASES.get(clean_name, clean_name)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Devuelve una copia del DataFrame con nombres de columnas normalizados.

    No modifica el DataFrame original para evitar efectos secundarios.
    '''

    df_clean = df.copy()
    new_columns: list[str] = []
    repeated_counter: dict[str, int] = {}

    for column in df_clean.columns:
        clean_column = standardize_column_name(column)

        # Si dos columnas terminan con el mismo nombre, se agrega un sufijo.
        if clean_column in repeated_counter:
            repeated_counter[clean_column] += 1
            clean_column = f"{clean_column}_{repeated_counter[clean_column]}"
        else:
            repeated_counter[clean_column] = 0

        new_columns.append(clean_column)

    df_clean.columns = new_columns
    return df_clean


def normalize_category(value: Any) -> str:
    '''Normaliza categorías como tipo_servicio, condicion_acceso o franja_horaria.'''

    return standardize_text(value)


def normalize_identifier(value: Any) -> str:
    '''Normaliza identificadores de pedidos, vehículos, origen y destino.'''

    if value is None or pd.isna(value):
        return ""
    return str(value).strip().upper()


# ============================================================
# 4. LECTURA DE ARCHIVOS EXCEL / CSV
# ============================================================

def get_source_extension(source: Any) -> str:
    '''Obtiene la extensión de un archivo local o archivo cargado desde Streamlit.'''

    source_name = getattr(source, "name", str(source))
    return Path(source_name).suffix.lower()


def source_exists(source: Any) -> bool:
    '''Valida si una fuente de datos existe cuando es una ruta local.'''

    if source is None:
        return False

    if isinstance(source, (str, Path)):
        return Path(source).exists()

    # Si es un archivo cargado desde Streamlit, se asume disponible.
    return True


def reset_file_pointer(source: Any) -> None:
    '''
    Reinicia el puntero de lectura de un archivo cargado, cuando es posible.

    Esto es útil en Streamlit, porque un archivo cargado puede leerse más de una vez.
    '''

    if hasattr(source, "seek"):
        try:
            source.seek(0)
        except Exception:
            pass


def read_table(source: Any, sheet_name: int | str = 0) -> pd.DataFrame:
    '''
    Lee un archivo Excel o CSV y devuelve un DataFrame.

    Parámetros:
        source: ruta local o archivo cargado desde Streamlit.
        sheet_name: hoja de Excel a leer. Por defecto, la primera hoja.
    '''

    extension = get_source_extension(source)

    if extension not in ACCEPTED_FILE_EXTENSIONS:
        raise ValueError(
            f"Extensión no aceptada: {extension}. "
            f"Extensiones válidas: {', '.join(ACCEPTED_FILE_EXTENSIONS)}"
        )

    reset_file_pointer(source)

    if extension in (".xlsx", ".xls"):
        return pd.read_excel(source, sheet_name=sheet_name)

    if extension == ".csv":
        try:
            return pd.read_csv(source, sep=None, engine="python", encoding="utf-8-sig")
        except UnicodeDecodeError:
            reset_file_pointer(source)
            return pd.read_csv(source, sep=None, engine="python", encoding="latin-1")

    raise ValueError(f"No se pudo leer la fuente de datos: {source}")


# ============================================================
# 5. CONVERSIONES DE TIPOS DE DATOS
# ============================================================

def to_hhmm(value: Any) -> str | None:
    '''
    Convierte diferentes formatos de hora a texto HH:MM.

    Acepta valores como:
        "08:00", "8:00", "08:00:00", datetime.time, pandas Timestamp
        o fracciones de día de Excel.
    '''

    if value is None or pd.isna(value):
        return None

    if isinstance(value, time):
        return f"{value.hour:02d}:{value.minute:02d}"

    if isinstance(value, (datetime, pd.Timestamp)):
        return f"{value.hour:02d}:{value.minute:02d}"

    if isinstance(value, timedelta):
        total_minutes = int(value.total_seconds() // 60)
        return minutes_to_hhmm(total_minutes)

    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric_value = float(value)

        # En Excel, una hora puede venir como fracción del día: 0.5 = 12:00.
        if 0 <= numeric_value < 1:
            return minutes_to_hhmm(numeric_value * 24 * 60)

        # Si viene como número mayor, se interpreta como minutos desde 00:00.
        return minutes_to_hhmm(numeric_value)

    text = str(value).strip()

    # Captura formatos tipo 8:00, 08:00 o 08:00:00.
    match = re.match(r"^(\d{1,2}):(\d{2})", text)
    if match:
        hour = int(match.group(1))
        minute = int(match.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return f"{hour:02d}:{minute:02d}"

    # Último intento usando pandas.
    try:
        parsed = pd.to_datetime(text)
        return f"{parsed.hour:02d}:{parsed.minute:02d}"
    except Exception:
        return None


def coerce_numeric_column(
    df: pd.DataFrame,
    column: str,
    result: TableValidationResult,
    allow_negative: bool = False,
) -> pd.DataFrame:
    '''Convierte una columna a numérica y registra advertencias si hay valores inválidos.'''

    if column not in df.columns:
        return df

    df[column] = pd.to_numeric(df[column], errors="coerce")

    null_count = int(df[column].isna().sum())
    if null_count > 0:
        result.warnings.append(f"La columna '{column}' tiene {null_count} valores no numéricos o vacíos.")

    if not allow_negative:
        negative_count = int((df[column] < 0).sum())
        if negative_count > 0:
            result.warnings.append(f"La columna '{column}' tiene {negative_count} valores negativos.")

    return df


def coerce_time_column(df: pd.DataFrame, column: str, result: TableValidationResult) -> pd.DataFrame:
    '''Convierte una columna de hora al formato HH:MM.'''

    if column not in df.columns:
        return df

    df[column] = df[column].apply(to_hhmm)
    invalid_count = int(df[column].isna().sum())

    if invalid_count > 0:
        result.warnings.append(f"La columna '{column}' tiene {invalid_count} horas inválidas o vacías.")

    return df


def parse_bool(value: Any) -> bool:
    '''Convierte valores frecuentes a booleano.'''

    if value is None or pd.isna(value):
        return False

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(int(value))

    text = standardize_text(value)
    return text in {"si", "sí", "s", "yes", "y", "true", "verdadero", "1", "disponible"}


def parse_parameter_value(value: Any) -> Any:
    '''
    Convierte valores de la tabla parametros a tipos simples.

    Ejemplo:
        "42" -> 42
        "0.10" -> 0.10
        "true" -> True
        "08:00" -> "08:00"
    '''

    if value is None or pd.isna(value):
        return None

    if isinstance(value, (int, float, bool)):
        return value

    text = str(value).strip()
    normalized = standardize_text(text)

    if normalized in {"true", "verdadero", "si", "sí", "1"}:
        return True
    if normalized in {"false", "falso", "no", "0"}:
        return False

    # Evita convertir horas como 08:00 a número.
    if re.match(r"^\d{1,2}:\d{2}", text):
        return to_hhmm(text)

    try:
        number = float(text)
        if number.is_integer():
            return int(number)
        return number
    except ValueError:
        return text


# ============================================================
# 6. VALIDACIÓN GENERAL DE TABLAS
# ============================================================

def validate_table_structure(df: pd.DataFrame, table_name: str) -> TableValidationResult:
    '''
    Valida estructura básica de una tabla.

    Revisa:
    - si la tabla está vacía;
    - si tiene las columnas obligatorias;
    - si hay valores vacíos en columnas obligatorias.
    '''

    result = TableValidationResult(
        table_name=table_name,
        rows=int(len(df)),
        columns=list(df.columns),
    )

    if df.empty:
        result.errors.append(f"La tabla '{table_name}' está vacía.")
        return result

    required = REQUIRED_COLUMNS.get(table_name, [])
    result.missing_required_columns = [column for column in required if column not in df.columns]

    if result.missing_required_columns:
        result.errors.append(
            f"Faltan columnas obligatorias en '{table_name}': "
            f"{', '.join(result.missing_required_columns)}."
        )

    for column in required:
        if column in df.columns:
            null_count = int(df[column].isna().sum())
            if null_count > 0:
                result.warnings.append(
                    f"La columna obligatoria '{column}' tiene {null_count} valores vacíos."
                )

    return result


def format_validation_report(results: list[TableValidationResult]) -> str:
    '''Genera un reporte textual de validación para mostrar en consola o Streamlit.'''

    lines: list[str] = []

    for result in results:
        status = "OK" if result.is_valid else "ERROR"
        lines.append(f"[{status}] {result.table_name} | filas: {result.rows} | columnas: {len(result.columns)}")

        for error in result.errors:
            lines.append(f"  - Error: {error}")

        for warning in result.warnings:
            lines.append(f"  - Advertencia: {warning}")

        for info in result.info:
            lines.append(f"  - Info: {info}")

    return "\n".join(lines)


def print_validation_report(results: list[TableValidationResult]) -> None:
    '''Imprime el reporte de validación en consola.'''

    print(format_validation_report(results))


# ============================================================
# 7. PREPARACIÓN DE CADA TABLA
# ============================================================

def prepare_zonas(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, TableValidationResult]:
    '''Prepara la tabla de zonas operativas.'''

    df = standardize_columns(raw_df)
    result = validate_table_structure(df, "zonas")

    if "distrito" in df.columns:
        df["distrito"] = df["distrito"].astype(str).str.strip()
        df["distrito_key"] = df["distrito"].apply(normalize_key)

    if "zona" in df.columns:
        df["zona"] = df["zona"].apply(normalize_key)

    if "distrito_key" in df.columns:
        duplicated = int(df["distrito_key"].duplicated().sum())
        if duplicated > 0:
            result.warnings.append(f"Existen {duplicated} distritos duplicados en la tabla zonas.")
        df = df.drop_duplicates(subset=["distrito_key"], keep="first")

    result.rows = int(len(df))
    result.columns = list(df.columns)
    return df, result


def prepare_pedidos(raw_df: pd.DataFrame, zonas_df: pd.DataFrame) -> tuple[pd.DataFrame, TableValidationResult]:
    '''
    Prepara pedidos y los cruza con zonas operativas.

    La salida incluye columnas útiles para módulos posteriores:
    - distrito_key
    - zona
    - ventana_inicio_min
    - ventana_fin_min
    - waze_url
    '''

    df = standardize_columns(raw_df)
    result = validate_table_structure(df, "pedidos")

    if "pedido_id" in df.columns:
        df["pedido_id"] = df["pedido_id"].apply(normalize_identifier)

    if "distrito" in df.columns:
        df["distrito"] = df["distrito"].astype(str).str.strip()
        df["distrito_key"] = df["distrito"].apply(normalize_key)

    for column in ["tipo_servicio", "condicion_acceso"]:
        if column in df.columns:
            df[column] = df[column].apply(normalize_category)

    for column in ["latitud", "longitud"]:
        df = coerce_numeric_column(df, column, result, allow_negative=True)

    df = coerce_numeric_column(df, "volumen_m3", result)

    df = coerce_time_column(df, "ventana_inicio", result)
    df = coerce_time_column(df, "ventana_fin", result)

    if "ventana_inicio" in df.columns:
        df["ventana_inicio_min"] = df["ventana_inicio"].apply(
            lambda value: hhmm_to_minutes(value) if value else np.nan
        )

    if "ventana_fin" in df.columns:
        df["ventana_fin_min"] = df["ventana_fin"].apply(
            lambda value: hhmm_to_minutes(value) if value else np.nan
        )

    if {"ventana_inicio_min", "ventana_fin_min"}.issubset(df.columns):
        invalid_windows = int((df["ventana_fin_min"] <= df["ventana_inicio_min"]).sum())
        if invalid_windows > 0:
            result.warnings.append(
                f"Existen {invalid_windows} pedidos con ventana_fin menor o igual a ventana_inicio."
            )

    if "volumen_m3" in df.columns:
        invalid_volume = int((df["volumen_m3"] <= 0).sum())
        if invalid_volume > 0:
            result.warnings.append(f"Existen {invalid_volume} pedidos con volumen_m3 menor o igual a cero.")

    if {"latitud", "longitud"}.issubset(df.columns):
        invalid_coordinates = int(
            (~df["latitud"].between(-90, 90) | ~df["longitud"].between(-180, 180)).sum()
        )
        if invalid_coordinates > 0:
            result.warnings.append(f"Existen {invalid_coordinates} pedidos con coordenadas fuera de rango.")

        df["waze_url"] = df.apply(
            lambda row: get_waze_url(row["latitud"], row["longitud"])
            if pd.notna(row["latitud"]) and pd.notna(row["longitud"])
            else "",
            axis=1,
        )

    # Asignación de zona operativa por distrito.
    if "zona" in df.columns:
        df["zona"] = df["zona"].apply(lambda value: normalize_key(value) if pd.notna(value) else "")
    else:
        df["zona"] = ""

    if not zonas_df.empty and {"distrito_key", "zona"}.issubset(zonas_df.columns) and "distrito_key" in df.columns:
        zone_lookup = zonas_df[["distrito_key", "zona"]].drop_duplicates()
        df = df.merge(zone_lookup, how="left", on="distrito_key", suffixes=("", "_desde_zonas"))
        df["zona"] = df["zona"].mask(df["zona"].astype(str).str.strip() == "", np.nan)
        df["zona"] = df["zona"].combine_first(df["zona_desde_zonas"])
        df = df.drop(columns=["zona_desde_zonas"])
        result.info.append("Pedidos cruzados con zonas operativas mediante el distrito.")

    if "zona" in df.columns:
        missing_zone = int(df["zona"].isna().sum() + (df["zona"].astype(str).str.strip() == "").sum())
        if missing_zone > 0:
            result.warnings.append(
                f"Existen {missing_zone} pedidos sin zona asignada. Se usará 'SIN_ZONA'."
            )
            df["zona"] = df["zona"].fillna("SIN_ZONA").replace("", "SIN_ZONA")

    if "pedido_id" in df.columns:
        duplicated = int(df["pedido_id"].duplicated().sum())
        if duplicated > 0:
            result.errors.append(f"Existen {duplicated} pedido_id duplicados. Deben ser únicos.")

    result.rows = int(len(df))
    result.columns = list(df.columns)
    return df, result


def prepare_vehiculos(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, TableValidationResult]:
    '''Prepara la tabla de vehículos disponibles.'''

    df = standardize_columns(raw_df)
    result = validate_table_structure(df, "vehiculos")

    if "vehiculo_id" in df.columns:
        df["vehiculo_id"] = df["vehiculo_id"].apply(normalize_identifier)

    df = coerce_numeric_column(df, "capacidad_m3", result)

    if "disponible" in df.columns:
        df["disponible"] = df["disponible"].apply(parse_bool)

    df = coerce_time_column(df, "hora_inicio", result)
    df = coerce_time_column(df, "hora_fin", result)

    if "capacidad_m3" in df.columns:
        invalid_capacity = int((df["capacidad_m3"] <= 0).sum())
        if invalid_capacity > 0:
            result.errors.append(f"Existen {invalid_capacity} vehículos con capacidad_m3 menor o igual a cero.")

    if "volumen_ocupado_inicial_m3" not in df.columns:
        df["volumen_ocupado_inicial_m3"] = 0.0
    else:
        df = coerce_numeric_column(df, "volumen_ocupado_inicial_m3", result)
        df["volumen_ocupado_inicial_m3"] = df["volumen_ocupado_inicial_m3"].fillna(0.0)

    if "vehiculo_id" in df.columns:
        duplicated = int(df["vehiculo_id"].duplicated().sum())
        if duplicated > 0:
            result.errors.append(f"Existen {duplicated} vehiculo_id duplicados. Deben ser únicos.")

    result.rows = int(len(df))
    result.columns = list(df.columns)
    return df, result


def prepare_matriz_tiempos(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, TableValidationResult]:
    '''Prepara la matriz base de tiempos en formato largo: origen, destino y tiempo.'''

    df = standardize_columns(raw_df)
    result = validate_table_structure(df, "matriz_tiempos")

    for column in ["origen_id", "destino_id"]:
        if column in df.columns:
            df[column] = df[column].apply(normalize_identifier)

    df = coerce_numeric_column(df, "tiempo_min", result)

    if "distancia_km" in df.columns:
        df = coerce_numeric_column(df, "distancia_km", result)

    if "tiempo_min" in df.columns:
        invalid_time = int((df["tiempo_min"] < 0).sum())
        if invalid_time > 0:
            result.errors.append(f"Existen {invalid_time} tramos con tiempo_min negativo.")

    if {"origen_id", "destino_id"}.issubset(df.columns):
        duplicated = int(df[["origen_id", "destino_id"]].duplicated().sum())
        if duplicated > 0:
            result.warnings.append(f"Existen {duplicated} pares origen-destino duplicados.")
            df = df.drop_duplicates(subset=["origen_id", "destino_id"], keep="first")

    result.rows = int(len(df))
    result.columns = list(df.columns)
    return df, result


def prepare_factores_trafico(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, TableValidationResult]:
    '''Prepara factores de tráfico por zona origen, zona destino y franja horaria.'''

    df = standardize_columns(raw_df)
    result = validate_table_structure(df, "factores_trafico")

    for column in ["zona_origen", "zona_destino"]:
        if column in df.columns:
            df[column] = df[column].apply(normalize_key)

    if "franja_horaria" in df.columns:
        df["franja_horaria"] = df["franja_horaria"].apply(normalize_category)
        invalid_blocks = sorted(set(df["franja_horaria"]) - set(TIME_BLOCKS.keys()))
        if invalid_blocks:
            result.warnings.append(
                f"Existen franjas horarias no definidas en config.py: {', '.join(invalid_blocks)}."
            )

    for column in ["factor_trafico", "variacion_min", "variacion_moda", "variacion_max"]:
        df = coerce_numeric_column(df, column, result)

    # Valores de respaldo si algunas variaciones vienen vacías.
    if "variacion_min" in df.columns:
        df["variacion_min"] = df["variacion_min"].fillna(TRAVEL_TIME_TRIANGULAR["min"])
    if "variacion_moda" in df.columns:
        df["variacion_moda"] = df["variacion_moda"].fillna(TRAVEL_TIME_TRIANGULAR["mode"])
    if "variacion_max" in df.columns:
        df["variacion_max"] = df["variacion_max"].fillna(TRAVEL_TIME_TRIANGULAR["max"])

    if "factor_trafico" in df.columns:
        invalid_factor = int((df["factor_trafico"] <= 0).sum())
        if invalid_factor > 0:
            result.errors.append(f"Existen {invalid_factor} factores de tráfico menores o iguales a cero.")

    result.rows = int(len(df))
    result.columns = list(df.columns)
    return df, result


def prepare_matriz_seguridad(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, TableValidationResult]:
    '''Prepara matriz de seguridad por zona y franja horaria.'''

    df = standardize_columns(raw_df)
    result = validate_table_structure(df, "matriz_seguridad")

    if "zona" in df.columns:
        df["zona"] = df["zona"].apply(normalize_key)

    if "franja_horaria" in df.columns:
        df["franja_horaria"] = df["franja_horaria"].apply(normalize_category)

    if "nivel_seguridad" in df.columns:
        df["nivel_seguridad"] = df["nivel_seguridad"].apply(normalize_category)
        df["nivel_seguridad"] = df["nivel_seguridad"].replace("", DEFAULT_SAFETY_LEVEL)
        invalid_levels = sorted(set(df["nivel_seguridad"]) - set(SAFETY_LEVELS.keys()))
        if invalid_levels:
            result.warnings.append(
                f"Existen niveles de seguridad no definidos en config.py: {', '.join(invalid_levels)}."
            )

    if "penalizacion_min" in df.columns:
        df = coerce_numeric_column(df, "penalizacion_min", result)
        df["penalizacion_min"] = df.apply(
            lambda row: get_safety_penalty(row.get("nivel_seguridad"))
            if pd.isna(row.get("penalizacion_min"))
            else row.get("penalizacion_min"),
            axis=1,
        )

    if "permitido" in df.columns:
        df["permitido"] = df["permitido"].apply(parse_bool)

    result.rows = int(len(df))
    result.columns = list(df.columns)
    return df, result


def prepare_tiempos_servicio(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, TableValidationResult]:
    '''Prepara tiempos de servicio por tipo de atención y condición de acceso.'''

    df = standardize_columns(raw_df)
    result = validate_table_structure(df, "tiempos_servicio")

    for column in ["tipo_servicio", "condicion_acceso"]:
        if column in df.columns:
            df[column] = df[column].apply(normalize_category)

    for column in ["servicio_min", "servicio_moda", "servicio_max"]:
        df = coerce_numeric_column(df, column, result)

    if {"servicio_min", "servicio_moda", "servicio_max"}.issubset(df.columns):
        invalid_triangular = int(
            (
                (df["servicio_min"] > df["servicio_moda"])
                | (df["servicio_moda"] > df["servicio_max"])
            ).sum()
        )
        if invalid_triangular > 0:
            result.errors.append(
                f"Existen {invalid_triangular} filas con distribución triangular inválida en tiempos_servicio."
            )

    result.rows = int(len(df))
    result.columns = list(df.columns)
    return df, result


def prepare_parametros(raw_df: pd.DataFrame) -> tuple[dict[str, Any], TableValidationResult]:
    '''Convierte la tabla parametros a un diccionario de configuración.'''

    df = standardize_columns(raw_df)
    result = validate_table_structure(df, "parametros")
    parametros: dict[str, Any] = {}

    if {"parametro", "valor"}.issubset(df.columns):
        for _, row in df.iterrows():
            key = normalize_category(row["parametro"])
            if key:
                parametros[key] = parse_parameter_value(row["valor"])

        result.info.append(f"Se cargaron {len(parametros)} parámetros generales.")

    result.rows = int(len(df))
    result.columns = list(df.columns)
    return parametros, result


# ============================================================
# 8. VALIDACIONES CRUZADAS ENTRE TABLAS
# ============================================================

def validate_time_matrix_coverage(
    pedidos_df: pd.DataFrame,
    matriz_tiempos_df: pd.DataFrame,
) -> TableValidationResult:
    '''
    Verifica si la matriz de tiempos contiene los pares origen-destino necesarios.

    Esta validación es importante porque OR-Tools necesita tiempos entre los puntos
    que serán ruteados.
    '''

    result = TableValidationResult(table_name="matriz_tiempos_cobertura")

    if pedidos_df.empty or matriz_tiempos_df.empty:
        result.warnings.append("No se pudo validar cobertura de matriz de tiempos por falta de datos.")
        return result

    if "pedido_id" not in pedidos_df.columns:
        result.warnings.append("No existe pedido_id en pedidos para validar cobertura de matriz.")
        return result

    required_ids = [DEPOT.depot_id] + pedidos_df["pedido_id"].dropna().astype(str).tolist()
    existing_pairs = set(zip(matriz_tiempos_df["origen_id"], matriz_tiempos_df["destino_id"]))
    required_pairs = {(origin, destination) for origin in required_ids for destination in required_ids}
    missing_pairs = sorted(required_pairs - existing_pairs)

    result.rows = len(matriz_tiempos_df)
    result.columns = list(matriz_tiempos_df.columns)

    if missing_pairs:
        preview = ", ".join([f"{origin}->{destination}" for origin, destination in missing_pairs[:10]])
        result.warnings.append(
            f"Faltan {len(missing_pairs)} pares origen-destino en matriz_tiempos. "
            f"Ejemplos: {preview}."
        )
    else:
        result.info.append("La matriz de tiempos cubre todos los pares requeridos.")

    return result


def validate_service_time_coverage(
    pedidos_df: pd.DataFrame,
    tiempos_servicio_df: pd.DataFrame,
) -> TableValidationResult:
    '''Valida que cada tipo de servicio usado en pedidos tenga parámetros de servicio.'''

    result = TableValidationResult(table_name="tiempos_servicio_cobertura")

    if pedidos_df.empty or tiempos_servicio_df.empty:
        result.warnings.append("No se pudo validar cobertura de tiempos de servicio por falta de datos.")
        return result

    required_columns = {"tipo_servicio", "condicion_acceso"}
    if not required_columns.issubset(pedidos_df.columns) or not required_columns.issubset(tiempos_servicio_df.columns):
        result.warnings.append("Faltan columnas para validar cobertura de tiempos de servicio.")
        return result

    required_pairs = set(zip(pedidos_df["tipo_servicio"], pedidos_df["condicion_acceso"]))
    existing_pairs = set(zip(tiempos_servicio_df["tipo_servicio"], tiempos_servicio_df["condicion_acceso"]))
    missing_pairs = sorted(required_pairs - existing_pairs)

    result.rows = len(tiempos_servicio_df)
    result.columns = list(tiempos_servicio_df.columns)

    if missing_pairs:
        preview = ", ".join([f"{service}/{access}" for service, access in missing_pairs[:10]])
        result.warnings.append(
            f"Faltan tiempos de servicio para {len(missing_pairs)} combinaciones. "
            f"Se podrán usar valores por defecto. Ejemplos: {preview}."
        )
    else:
        result.info.append("Los tiempos de servicio cubren todas las combinaciones usadas en pedidos.")

    return result


# ============================================================
# 9. BASE OPERATIVA ENRIQUECIDA
# ============================================================

def get_default_service_value(tipo_servicio: str, field_name: str) -> float:
    '''
    Devuelve un valor de servicio por defecto según el tipo de servicio.

    field_name debe ser: min, mode o max.
    '''

    service_key = normalize_category(tipo_servicio)
    defaults = DEFAULT_SERVICE_TIMES.get(service_key, DEFAULT_SERVICE_TIMES["entrega_simple"])
    return float(defaults[field_name])


def build_operational_orders(
    pedidos_df: pd.DataFrame,
    tiempos_servicio_df: pd.DataFrame,
) -> pd.DataFrame:
    '''
    Une pedidos con tiempos de servicio para generar una base operativa lista.

    Esta tabla será especialmente útil para simulation.py, porque cada pedido ya
    tendrá servicio_min, servicio_moda y servicio_max.
    '''

    if pedidos_df.empty:
        return pedidos_df.copy()

    pedidos = pedidos_df.copy()

    if tiempos_servicio_df.empty:
        pedidos["servicio_min"] = pedidos["tipo_servicio"].apply(lambda value: get_default_service_value(value, "min"))
        pedidos["servicio_moda"] = pedidos["tipo_servicio"].apply(lambda value: get_default_service_value(value, "mode"))
        pedidos["servicio_max"] = pedidos["tipo_servicio"].apply(lambda value: get_default_service_value(value, "max"))
        return pedidos

    service_cols = ["tipo_servicio", "condicion_acceso", "servicio_min", "servicio_moda", "servicio_max"]
    service_lookup = tiempos_servicio_df[service_cols].drop_duplicates(
        subset=["tipo_servicio", "condicion_acceso"],
        keep="first",
    )

    pedidos = pedidos.merge(
        service_lookup,
        how="left",
        on=["tipo_servicio", "condicion_acceso"],
    )

    pedidos["servicio_min"] = pedidos.apply(
        lambda row: get_default_service_value(row["tipo_servicio"], "min")
        if pd.isna(row.get("servicio_min"))
        else row["servicio_min"],
        axis=1,
    )
    pedidos["servicio_moda"] = pedidos.apply(
        lambda row: get_default_service_value(row["tipo_servicio"], "mode")
        if pd.isna(row.get("servicio_moda"))
        else row["servicio_moda"],
        axis=1,
    )
    pedidos["servicio_max"] = pedidos.apply(
        lambda row: get_default_service_value(row["tipo_servicio"], "max")
        if pd.isna(row.get("servicio_max"))
        else row["servicio_max"],
        axis=1,
    )

    return pedidos


# ============================================================
# 10. CARGA INTEGRAL DE DATOS DEL DSS
# ============================================================

def load_raw_tables(input_sources: dict[str, Any] | None = None) -> tuple[dict[str, pd.DataFrame], list[TableValidationResult]]:
    '''
    Carga todas las tablas requeridas por el DSS.

    input_sources puede usarse luego desde Streamlit para pasar archivos cargados.
    Si input_sources es None, se usan las rutas estándar de la carpeta data/.
    '''

    raw_tables: dict[str, pd.DataFrame] = {}
    results: list[TableValidationResult] = []

    for table_name in INPUT_FILES.keys():
        source = input_sources.get(table_name) if input_sources else get_input_path(table_name)

        if not source_exists(source):
            result = TableValidationResult(table_name=table_name)
            result.errors.append(f"No se encontró el archivo de entrada para '{table_name}': {source}")
            raw_tables[table_name] = pd.DataFrame()
            results.append(result)
            continue

        try:
            df = read_table(source)
            raw_tables[table_name] = df
            result = TableValidationResult(
                table_name=f"lectura_{table_name}",
                rows=len(df),
                columns=list(df.columns),
            )
            result.info.append(f"Archivo leído correctamente: {getattr(source, 'name', source)}")
            results.append(result)
        except Exception as exc:
            result = TableValidationResult(table_name=table_name)
            result.errors.append(f"Error al leer '{table_name}': {exc}")
            raw_tables[table_name] = pd.DataFrame()
            results.append(result)

    return raw_tables, results


def load_dss_data(
    input_sources: dict[str, Any] | None = None,
    raise_on_errors: bool = False,
) -> DSSData:
    '''
    Carga, valida y prepara todos los datos del DSS.

    Este será uno de los puntos principales que usará app.py.
    '''

    raw_tables, validation_results = load_raw_tables(input_sources=input_sources)

    zonas, zonas_result = prepare_zonas(raw_tables.get("zonas", pd.DataFrame()))
    pedidos, pedidos_result = prepare_pedidos(raw_tables.get("pedidos", pd.DataFrame()), zonas)
    vehiculos, vehiculos_result = prepare_vehiculos(raw_tables.get("vehiculos", pd.DataFrame()))
    matriz_tiempos, matriz_tiempos_result = prepare_matriz_tiempos(raw_tables.get("matriz_tiempos", pd.DataFrame()))
    factores_trafico, factores_trafico_result = prepare_factores_trafico(raw_tables.get("factores_trafico", pd.DataFrame()))
    matriz_seguridad, matriz_seguridad_result = prepare_matriz_seguridad(raw_tables.get("matriz_seguridad", pd.DataFrame()))
    tiempos_servicio, tiempos_servicio_result = prepare_tiempos_servicio(raw_tables.get("tiempos_servicio", pd.DataFrame()))
    parametros, parametros_result = prepare_parametros(raw_tables.get("parametros", pd.DataFrame()))

    pedidos_operativos = build_operational_orders(pedidos, tiempos_servicio)

    validation_results.extend(
        [
            zonas_result,
            pedidos_result,
            vehiculos_result,
            matriz_tiempos_result,
            factores_trafico_result,
            matriz_seguridad_result,
            tiempos_servicio_result,
            parametros_result,
            validate_time_matrix_coverage(pedidos, matriz_tiempos),
            validate_service_time_coverage(pedidos, tiempos_servicio),
        ]
    )

    data = DSSData(
        pedidos=pedidos,
        pedidos_operativos=pedidos_operativos,
        vehiculos=vehiculos,
        zonas=zonas,
        matriz_tiempos=matriz_tiempos,
        factores_trafico=factores_trafico,
        matriz_seguridad=matriz_seguridad,
        tiempos_servicio=tiempos_servicio,
        parametros=parametros,
        validation_results=validation_results,
    )

    if raise_on_errors and data.has_errors:
        raise ValueError(format_validation_report(validation_results))

    return data


# ============================================================
# 11. CREACIÓN DE PLANTILLAS DE EJEMPLO
# ============================================================

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    '''Calcula distancia aproximada entre dos coordenadas geográficas.'''

    earth_radius_km = 6371.0
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad

    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return earth_radius_km * c


def estimate_base_travel_time_min(distance_km: float) -> float:
    '''
    Estima un tiempo base de viaje referencial para Lima Metropolitana.

    No reemplaza datos reales; solo permite probar el prototipo.
    '''

    average_speed_kmh = 22.0
    fixed_access_time_min = 6.0
    travel_time = (distance_km / average_speed_kmh) * 60 + fixed_access_time_min
    return round(max(5.0, travel_time), 1)


def create_example_dataframes() -> dict[str, pd.DataFrame]:
    '''Crea DataFrames de ejemplo para probar el DSS sin datos reales.'''

    zonas = pd.DataFrame(
        [
            {"distrito": "Callao",            "zona": "CALLAO",      "macro_zona": "Callao"},
            {"distrito": "San Miguel",        "zona": "LIMA_OESTE",  "macro_zona": "Oeste"},
            {"distrito": "Magdalena del Mar", "zona": "LIMA_OESTE",  "macro_zona": "Oeste"},
            {"distrito": "Pueblo Libre",      "zona": "LIMA_CENTRO", "macro_zona": "Centro"},
            {"distrito": "Jesús María",       "zona": "LIMA_CENTRO", "macro_zona": "Centro"},
            {"distrito": "Lince",             "zona": "LIMA_CENTRO", "macro_zona": "Centro"},
            {"distrito": "San Isidro",        "zona": "LIMA_CENTRO", "macro_zona": "Centro"},
            {"distrito": "San Borja",         "zona": "LIMA_CENTRO", "macro_zona": "Centro"},
            {"distrito": "La Victoria",       "zona": "LIMA_CENTRO", "macro_zona": "Centro"},
            {"distrito": "Miraflores",        "zona": "LIMA_SUR",    "macro_zona": "Sur"},
            {"distrito": "Barranco",          "zona": "LIMA_SUR",    "macro_zona": "Sur"},
            {"distrito": "Santiago de Surco", "zona": "LIMA_SUR",    "macro_zona": "Sur"},
            {"distrito": "Ate",               "zona": "LIMA_ESTE",   "macro_zona": "Este"},
            {"distrito": "Santa Anita",       "zona": "LIMA_ESTE",   "macro_zona": "Este"},
            {"distrito": "La Molina",         "zona": "LIMA_ESTE",   "macro_zona": "Este"},
            {"distrito": "Los Olivos",        "zona": "LIMA_NORTE",  "macro_zona": "Norte"},
            {"distrito": "Independencia",     "zona": "LIMA_NORTE",  "macro_zona": "Norte"},
        ]
    )

    pedidos = pd.DataFrame(
        [
            # Lima Centro / San Isidro / San Borja / La Victoria / Lince / Jesús María
            {"pedido_id": "P001", "cliente": "Mueblería Andrade",       "direccion": "Av. Camino Real 348",         "distrito": "San Isidro",        "latitud": -12.0972, "longitud": -77.0365, "volumen_m3": 0.90, "ventana_inicio": "09:00", "ventana_fin": "12:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "alta",  "orden_manual":  1},
            {"pedido_id": "P002", "cliente": "Hogar Confort SAC",       "direccion": "Av. Aviación 2492",          "distrito": "San Borja",         "latitud": -12.1002, "longitud": -77.0017, "volumen_m3": 1.20, "ventana_inicio": "09:00", "ventana_fin": "12:00", "tipo_servicio": "entrega_con_instalacion", "condicion_acceso": "normal",          "prioridad": "alta",  "orden_manual":  2},
            {"pedido_id": "P003", "cliente": "Distribuidora Río",       "direccion": "Av. San Luis 2270",          "distrito": "San Borja",         "latitud": -12.0888, "longitud": -76.9994, "volumen_m3": 0.80, "ventana_inicio": "10:00", "ventana_fin": "13:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "media", "orden_manual":  3},
            {"pedido_id": "P004", "cliente": "Sleep Center Perú",       "direccion": "Av. Arequipa 2625",          "distrito": "Lince",             "latitud": -12.0844, "longitud": -77.0356, "volumen_m3": 1.00, "ventana_inicio": "09:30", "ventana_fin": "12:30", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "media", "orden_manual":  4},
            {"pedido_id": "P005", "cliente": "Casa Bella Decor",         "direccion": "Av. Salaverry 2300",         "distrito": "Jesús María",       "latitud": -12.0863, "longitud": -77.0526, "volumen_m3": 1.40, "ventana_inicio": "10:00", "ventana_fin": "13:00", "tipo_servicio": "entrega_con_instalacion", "condicion_acceso": "normal",          "prioridad": "alta",  "orden_manual":  5},

            # Miraflores / Barranco (Lima Sur)
            {"pedido_id": "P006", "cliente": "Boutique Larco",           "direccion": "Av. Larco 880",              "distrito": "Miraflores",        "latitud": -12.1213, "longitud": -77.0297, "volumen_m3": 1.30, "ventana_inicio": "11:00", "ventana_fin": "14:00", "tipo_servicio": "entrega_con_instalacion", "condicion_acceso": "acceso_dificil", "prioridad": "alta",  "orden_manual":  6},
            {"pedido_id": "P007", "cliente": "Residencial Pardo",        "direccion": "Av. Pardo 1330",             "distrito": "Miraflores",        "latitud": -12.1232, "longitud": -77.0341, "volumen_m3": 0.95, "ventana_inicio": "11:00", "ventana_fin": "14:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "media", "orden_manual":  7},
            {"pedido_id": "P008", "cliente": "Hotel Bohemia",            "direccion": "Av. Grau 460",               "distrito": "Barranco",          "latitud": -12.1462, "longitud": -77.0226, "volumen_m3": 1.10, "ventana_inicio": "12:00", "ventana_fin": "15:00", "tipo_servicio": "entrega_con_instalacion", "condicion_acceso": "acceso_dificil", "prioridad": "alta",  "orden_manual":  8},

            # Surco / La Molina (Lima Sur / Este)
            {"pedido_id": "P009", "cliente": "Condominio El Olivar",     "direccion": "Av. Primavera 1352",         "distrito": "Santiago de Surco", "latitud": -12.1098, "longitud": -76.9920, "volumen_m3": 1.50, "ventana_inicio": "12:00", "ventana_fin": "15:00", "tipo_servicio": "entrega_con_instalacion", "condicion_acceso": "normal",          "prioridad": "alta",  "orden_manual":  9},
            {"pedido_id": "P010", "cliente": "Centro Empresarial Surco", "direccion": "Av. Caminos del Inca 1820",  "distrito": "Santiago de Surco", "latitud": -12.1336, "longitud": -76.9885, "volumen_m3": 0.85, "ventana_inicio": "13:00", "ventana_fin": "16:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "media", "orden_manual": 10},
            {"pedido_id": "P011", "cliente": "Casa Club Las Lagunas",    "direccion": "Av. La Encalada 1257",       "distrito": "Santiago de Surco", "latitud": -12.1162, "longitud": -76.9748, "volumen_m3": 1.20, "ventana_inicio": "13:00", "ventana_fin": "16:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "media", "orden_manual": 11},
            {"pedido_id": "P012", "cliente": "Universidad Privada",      "direccion": "Av. Javier Prado Este 4600", "distrito": "La Molina",         "latitud": -12.0857, "longitud": -76.9533, "volumen_m3": 1.60, "ventana_inicio": "14:00", "ventana_fin": "17:00", "tipo_servicio": "entrega_con_instalacion", "condicion_acceso": "normal",          "prioridad": "alta",  "orden_manual": 12},
            {"pedido_id": "P013", "cliente": "Residencial Rinconada",    "direccion": "Av. La Molina 1850",         "distrito": "La Molina",         "latitud": -12.0794, "longitud": -76.9395, "volumen_m3": 1.30, "ventana_inicio": "14:00", "ventana_fin": "17:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "acceso_dificil", "prioridad": "media", "orden_manual": 13},
            {"pedido_id": "P014", "cliente": "Mansión Camacho",           "direccion": "Av. Raúl Ferrero 1290",      "distrito": "La Molina",         "latitud": -12.0766, "longitud": -76.9651, "volumen_m3": 0.95, "ventana_inicio": "15:00", "ventana_fin": "18:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "media", "orden_manual": 14},

            # Lima Oeste — San Miguel / Magdalena / Pueblo Libre
            {"pedido_id": "P015", "cliente": "Plaza San Miguel",          "direccion": "Av. La Marina 2355",         "distrito": "San Miguel",        "latitud": -12.0772, "longitud": -77.0918, "volumen_m3": 1.10, "ventana_inicio": "09:00", "ventana_fin": "12:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "media", "orden_manual": 15},
            {"pedido_id": "P016", "cliente": "Edificio Costa Mar",        "direccion": "Av. Universitaria 1801",     "distrito": "San Miguel",        "latitud": -12.0686, "longitud": -77.0833, "volumen_m3": 0.90, "ventana_inicio": "09:30", "ventana_fin": "12:30", "tipo_servicio": "entrega_con_instalacion", "condicion_acceso": "normal",          "prioridad": "alta",  "orden_manual": 16},
            {"pedido_id": "P017", "cliente": "Casa Magdalena",            "direccion": "Av. Brasil 3950",            "distrito": "Magdalena del Mar", "latitud": -12.0926, "longitud": -77.0744, "volumen_m3": 1.00, "ventana_inicio": "10:00", "ventana_fin": "13:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "media", "orden_manual": 17},
            {"pedido_id": "P018", "cliente": "Centro Comercial Brasil",   "direccion": "Av. Brasil 1245",            "distrito": "Pueblo Libre",      "latitud": -12.0758, "longitud": -77.0628, "volumen_m3": 1.40, "ventana_inicio": "10:00", "ventana_fin": "13:00", "tipo_servicio": "entrega_con_instalacion", "condicion_acceso": "normal",          "prioridad": "alta",  "orden_manual": 18},

            # Callao
            {"pedido_id": "P019", "cliente": "Distribuidora Argentina",   "direccion": "Av. Argentina 4180",         "distrito": "Callao",            "latitud": -12.0395, "longitud": -77.1133, "volumen_m3": 1.20, "ventana_inicio": "08:30", "ventana_fin": "11:30", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "media", "orden_manual": 19},
            {"pedido_id": "P020", "cliente": "Almacén Bellavista",         "direccion": "Av. Faucett 1650",           "distrito": "Callao",            "latitud": -12.0590, "longitud": -77.1016, "volumen_m3": 0.80, "ventana_inicio": "08:30", "ventana_fin": "11:30", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "baja",  "orden_manual": 20},

            # La Victoria
            {"pedido_id": "P021", "cliente": "Galería Gamarra",            "direccion": "Av. México 1280",            "distrito": "La Victoria",       "latitud": -12.0709, "longitud": -77.0140, "volumen_m3": 1.10, "ventana_inicio": "15:00", "ventana_fin": "18:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "acceso_dificil", "prioridad": "media", "orden_manual": 21},
            {"pedido_id": "P022", "cliente": "Hotel Canadá",              "direccion": "Av. Canadá 2480",            "distrito": "La Victoria",       "latitud": -12.0738, "longitud": -77.0185, "volumen_m3": 0.85, "ventana_inicio": "15:00", "ventana_fin": "18:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "media", "orden_manual": 22},

            # Lima Norte — Los Olivos / Independencia
            {"pedido_id": "P023", "cliente": "Mall Mega Plaza",            "direccion": "Av. Alfredo Mendiola 3698", "distrito": "Los Olivos",        "latitud": -11.9920, "longitud": -77.0590, "volumen_m3": 1.50, "ventana_inicio": "13:00", "ventana_fin": "16:00", "tipo_servicio": "entrega_con_instalacion", "condicion_acceso": "normal",          "prioridad": "alta",  "orden_manual": 23},
            {"pedido_id": "P024", "cliente": "Residencial Pro",           "direccion": "Av. Antúnez de Mayolo 1950","distrito": "Los Olivos",        "latitud": -11.9812, "longitud": -77.0703, "volumen_m3": 1.00, "ventana_inicio": "13:00", "ventana_fin": "16:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "acceso_dificil", "prioridad": "media", "orden_manual": 24},
            {"pedido_id": "P025", "cliente": "Centro Naranjal",           "direccion": "Av. Túpac Amaru 4940",       "distrito": "Independencia",     "latitud": -11.9968, "longitud": -77.0518, "volumen_m3": 0.95, "ventana_inicio": "14:00", "ventana_fin": "17:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "baja",  "orden_manual": 25},

            # Lima Este — Ate / Santa Anita
            {"pedido_id": "P026", "cliente": "Industrial Ceres",          "direccion": "Av. Separadora Industrial 1450","distrito": "Ate",            "latitud": -12.0552, "longitud": -76.9412, "volumen_m3": 1.40, "ventana_inicio": "14:00", "ventana_fin": "17:00", "tipo_servicio": "entrega_simple",          "condicion_acceso": "acceso_dificil", "prioridad": "media", "orden_manual": 26},
            {"pedido_id": "P027", "cliente": "Casa Mayorazgo",            "direccion": "Av. Los Frutales 220",        "distrito": "Ate",               "latitud": -12.0688, "longitud": -76.9498, "volumen_m3": 1.10, "ventana_inicio": "15:00", "ventana_fin": "18:00", "tipo_servicio": "entrega_con_instalacion", "condicion_acceso": "normal",          "prioridad": "alta",  "orden_manual": 27},
            {"pedido_id": "P028", "cliente": "Outlet Santa Anita",        "direccion": "Av. Carretera Central 111",   "distrito": "Santa Anita",       "latitud": -12.0451, "longitud": -76.9728, "volumen_m3": 0.90, "ventana_inicio": "15:30", "ventana_fin": "18:30", "tipo_servicio": "entrega_simple",          "condicion_acceso": "normal",          "prioridad": "media", "orden_manual": 28},
        ]
    )

    vehiculos = pd.DataFrame(
        [
            {"vehiculo_id": "V01", "conductor": "Carlos Quispe", "placa": "ABC-123", "capacidad_m3": 7.0, "disponible": True,  "hora_inicio": "08:00", "hora_fin": "18:00"},
            {"vehiculo_id": "V02", "conductor": "Luis Mendoza",  "placa": "DEF-456", "capacidad_m3": 6.5, "disponible": True,  "hora_inicio": "08:00", "hora_fin": "18:00"},
            {"vehiculo_id": "V03", "conductor": "José Ramírez",  "placa": "GHI-789", "capacidad_m3": 6.0, "disponible": True,  "hora_inicio": "08:00", "hora_fin": "18:00"},
            {"vehiculo_id": "V04", "conductor": "Pedro Salazar", "placa": "JKL-321", "capacidad_m3": 5.5, "disponible": True,  "hora_inicio": "08:00", "hora_fin": "18:00"},
            {"vehiculo_id": "V05", "conductor": "Diego Huamán",  "placa": "MNO-654", "capacidad_m3": 5.0, "disponible": False, "hora_inicio": "08:00", "hora_fin": "18:00"},
        ]
    )

    # Matriz de tiempos completa entre DEPOT y pedidos.
    locations = [
        {
            "punto_id": DEPOT.depot_id,
            "latitud": DEPOT.latitud,
            "longitud": DEPOT.longitud,
        }
    ]
    locations.extend(
        pedidos[["pedido_id", "latitud", "longitud"]]
        .rename(columns={"pedido_id": "punto_id"})
        .to_dict("records")
    )

    matriz_records: list[dict[str, Any]] = []
    for origin in locations:
        for destination in locations:
            distance = haversine_km(
                origin["latitud"],
                origin["longitud"],
                destination["latitud"],
                destination["longitud"],
            )
            time_min = 0.0 if origin["punto_id"] == destination["punto_id"] else estimate_base_travel_time_min(distance)
            matriz_records.append(
                {
                    "origen_id": origin["punto_id"],
                    "destino_id": destination["punto_id"],
                    "tiempo_min": time_min,
                    "distancia_km": round(distance, 2),
                }
            )
    matriz_tiempos = pd.DataFrame(matriz_records)

    zonas_unicas = sorted(set(zonas["zona"].apply(normalize_key).tolist()))
    factores_records: list[dict[str, Any]] = []
    for zona_origen in zonas_unicas:
        for zona_destino in zonas_unicas:
            for franja, base_factor in DEFAULT_TRAFFIC_FACTORS.items():
                factor = base_factor
                if "ESTE" in zona_destino or "ESTE" in zona_origen:
                    factor += 0.05
                if franja in {"manana_punta", "tarde_punta"} and zona_destino in {"LIMA_CENTRO", "LIMA_SUR"}:
                    factor += 0.10

                factores_records.append(
                    {
                        "zona_origen": zona_origen,
                        "zona_destino": zona_destino,
                        "franja_horaria": franja,
                        "factor_trafico": round(factor, 2),
                        "variacion_min": TRAVEL_TIME_TRIANGULAR["min"],
                        "variacion_moda": TRAVEL_TIME_TRIANGULAR["mode"],
                        "variacion_max": TRAVEL_TIME_TRIANGULAR["max"],
                    }
                )
    factores_trafico = pd.DataFrame(factores_records)

    seguridad_records: list[dict[str, Any]] = []
    for zona in zonas_unicas:
        for franja in TIME_BLOCKS.keys():
            nivel = "permitido"
            permitido = True

            if franja == "noche" and zona in {"LIMA_CENTRO", "LIMA_NORTE"}:
                nivel = "sensible"
            if franja == "noche" and zona == "LIMA_ESTE":
                nivel = "critico"
                permitido = False

            seguridad_records.append(
                {
                    "zona": zona,
                    "franja_horaria": franja,
                    "nivel_seguridad": nivel,
                    "penalizacion_min": get_safety_penalty(nivel),
                    "permitido": permitido,
                }
            )
    matriz_seguridad = pd.DataFrame(seguridad_records)

    tiempos_servicio = pd.DataFrame(
        [
            {"tipo_servicio": "entrega_simple", "condicion_acceso": "normal", "servicio_min": 8, "servicio_moda": 12, "servicio_max": 18},
            {"tipo_servicio": "entrega_simple", "condicion_acceso": "acceso_dificil", "servicio_min": 12, "servicio_moda": 20, "servicio_max": 30},
            {"tipo_servicio": "entrega_con_instalacion", "condicion_acceso": "normal", "servicio_min": 20, "servicio_moda": 30, "servicio_max": 45},
            {"tipo_servicio": "entrega_con_instalacion", "condicion_acceso": "acceso_dificil", "servicio_min": 30, "servicio_moda": 40, "servicio_max": 60},
            {"tipo_servicio": "cliente_no_disponible", "condicion_acceso": "normal", "servicio_min": 5, "servicio_moda": 10, "servicio_max": 20},
        ]
    )

    parametros = pd.DataFrame(
        [
            {"parametro": "escenario_default", "valor": "dss_completo", "descripcion": "Escenario recomendado para demostración integral."},
            {"parametro": "modo_default", "valor": "validacion_automatica", "descripcion": "Modo recomendado para comparar resultados."},
            {"parametro": "semilla", "valor": 42, "descripcion": "Semilla para reproducibilidad."},
            {"parametro": "iteraciones", "valor": 10, "descripcion": "Número inicial de corridas."},
            {"parametro": "hora_inicio", "valor": "08:00", "descripcion": "Hora de inicio de jornada."},
            {"parametro": "duracion_jornada_horas", "valor": 10, "descripcion": "Duración de jornada simulada."},
            {"parametro": "umbral_atraso_min", "valor": 60, "descripcion": "Umbral para activar alerta por atraso."},
            {"parametro": "tiempo_decision_supervisor_min", "valor": 5, "descripcion": "Tiempo de aprobación de replanificación."},
            {"parametro": "probabilidad_incidencia", "valor": 0.10, "descripcion": "Probabilidad base de incidencia operativa."},
        ]
    )

    return {
        "pedidos": pedidos,
        "vehiculos": vehiculos,
        "zonas": zonas,
        "matriz_tiempos": matriz_tiempos,
        "factores_trafico": factores_trafico,
        "matriz_seguridad": matriz_seguridad,
        "tiempos_servicio": tiempos_servicio,
        "parametros": parametros,
    }


def create_example_templates(overwrite: bool = False) -> dict[str, Path]:
    '''
    Crea archivos Excel de ejemplo en la carpeta data/.

    overwrite=False evita borrar archivos existentes. Esto protege tus datos reales
    cuando más adelante reemplaces las plantillas de prueba.
    '''

    ensure_project_directories()
    dataframes = create_example_dataframes()
    written_paths: dict[str, Path] = {}

    for table_name, df in dataframes.items():
        path = get_input_path(table_name)

        if path.exists() and not overwrite:
            written_paths[table_name] = path
            continue

        df.to_excel(path, index=False)
        written_paths[table_name] = path

    return written_paths


# ============================================================
# 12. RESÚMENES PARA CONSOLA O STREAMLIT
# ============================================================

def get_data_summary(data: DSSData) -> pd.DataFrame:
    '''Devuelve un resumen simple de filas y columnas por tabla.'''

    records = []
    table_names = [
        "pedidos",
        "pedidos_operativos",
        "vehiculos",
        "zonas",
        "matriz_tiempos",
        "factores_trafico",
        "matriz_seguridad",
        "tiempos_servicio",
    ]

    for table_name in table_names:
        df = data.get_table(table_name)
        records.append(
            {
                "tabla": table_name,
                "filas": len(df),
                "columnas": len(df.columns),
            }
        )

    records.append(
        {
            "tabla": "parametros",
            "filas": len(data.parametros),
            "columnas": 2,
        }
    )

    return pd.DataFrame(records)


def print_data_summary(data: DSSData) -> None:
    '''Imprime un resumen de datos cargados.'''

    summary = get_data_summary(data)
    print("\nResumen de tablas cargadas:")
    print(summary.to_string(index=False))


# ============================================================
# 13. PRUEBA DIRECTA DEL MÓDULO
# ============================================================

if __name__ == "__main__":
    '''
    Permite probar este archivo ejecutando:
        python data.py

    Esta prueba crea plantillas de ejemplo si no existen, luego las carga,
    valida y muestra un resumen en consola.
    '''

    ensure_project_directories()
    create_example_templates(overwrite=False)

    dss_data = load_dss_data(raise_on_errors=False)

    print("Plantillas verificadas en la carpeta data/.")
    print("Carga y validación ejecutadas.\n")
    print_validation_report(dss_data.validation_results)
    print_data_summary(dss_data)

    if dss_data.has_errors:
        print("\nResultado: existen errores críticos que deben corregirse antes de continuar.")
    else:
        print("\nResultado: data.py funciona correctamente y los datos están listos para el DSS.")
