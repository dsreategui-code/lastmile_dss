from __future__ import annotations

'''
clustering.py
Módulo de agrupamiento de pedidos para el DSS de última milla.

Este archivo se encarga de organizar los pedidos en grupos logísticos usando
K-Means. El agrupamiento se realiza principalmente con base en las coordenadas
geográficas de los pedidos y, de forma recomendada, dentro de cada zona operativa.

El objetivo de este módulo NO es calcular la ruta final. Su función es preparar
la demanda para que routing.py pueda generar rutas más coherentes y menos
dispersas territorialmente.

Responsabilidades principales:
1. Validar que los pedidos tengan coordenadas.
2. Agrupar pedidos por zona operativa.
3. Aplicar K-Means dentro de cada zona cuando corresponda.
4. Crear una columna cluster para cada pedido.
5. Generar resumen de clusters y centroides.
6. Exportar resultados para revisión.
'''

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from sklearn.cluster import KMeans
except ImportError:
    KMeans = None

from config import (
    CLUSTERING_CONFIG,
    OUTPUT_SUBDIRS,
    ensure_project_directories,
    get_output_path,
    minutes_to_hhmm,
)


# ============================================================
# 1. ESTRUCTURA DE RESULTADO DEL MÓDULO
# ============================================================

@dataclass
class ClusteringResult:
    '''
    Contenedor del resultado de clustering.

    pedidos_clusterizados:
        Tabla de pedidos con la columna cluster generada.

    resumen_clusters:
        Resumen por cluster, útil para revisar cantidad de pedidos, volumen,
        zona y centroides.

    centroides_clusters:
        Tabla con la ubicación promedio de cada cluster.

    errors:
        Errores críticos que impiden usar el resultado.

    warnings:
        Advertencias que no necesariamente detienen el proceso, pero deben revisarse.

    info:
        Mensajes informativos sobre decisiones tomadas por el sistema.
    '''

    pedidos_clusterizados: pd.DataFrame = field(default_factory=pd.DataFrame)
    resumen_clusters: pd.DataFrame = field(default_factory=pd.DataFrame)
    centroides_clusters: pd.DataFrame = field(default_factory=pd.DataFrame)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        '''Devuelve True si el resultado tiene errores críticos.'''
        return bool(self.errors)

    @property
    def is_valid(self) -> bool:
        '''Devuelve True si el resultado puede usarse en los siguientes módulos.'''
        return not self.has_errors and not self.pedidos_clusterizados.empty


# ============================================================
# 2. FUNCIONES AUXILIARES
# ============================================================

def normalize_cluster_text(value: Any) -> str:
    '''
    Normaliza textos para crear nombres de clusters.

    Ejemplo:
        "LIMA SUR" -> "LIMA_SUR"
    '''

    if value is None or pd.isna(value):
        return "SIN_ZONA"

    text = str(value).strip().upper()
    text = text.replace(" ", "_")
    text = text.replace("-", "_")

    while "__" in text:
        text = text.replace("__", "_")

    return text if text else "SIN_ZONA"


def has_valid_coordinates(df: pd.DataFrame) -> pd.Series:
    '''
    Identifica qué pedidos tienen coordenadas válidas.

    La latitud debe estar entre -90 y 90.
    La longitud debe estar entre -180 y 180.
    '''

    if "latitud" not in df.columns or "longitud" not in df.columns:
        return pd.Series(False, index=df.index)

    lat = pd.to_numeric(df["latitud"], errors="coerce")
    lon = pd.to_numeric(df["longitud"], errors="coerce")

    return lat.between(-90, 90) & lon.between(-180, 180)


def get_numeric_column_or_zero(df: pd.DataFrame, column: str) -> pd.Series:
    '''
    Devuelve una columna numérica si existe; si no existe, devuelve ceros.

    Esto permite calcular resúmenes aunque algunas columnas aún no estén presentes.
    '''

    if column not in df.columns:
        return pd.Series(0.0, index=df.index)

    return pd.to_numeric(df[column], errors="coerce").fillna(0.0)


def choose_cluster_count(
    order_count: int,
    min_orders_per_cluster: int | None = None,
    max_orders_per_cluster: int | None = None,
    max_clusters: int | None = None,
) -> int:
    '''
    Define cuántos clusters crear para un grupo de pedidos.

    La lógica busca evitar dos extremos:
    - crear demasiados clusters con pocos pedidos;
    - crear un solo cluster demasiado grande.

    Ejemplo:
        Si una zona tiene 13 pedidos y el máximo recomendado es 12,
        entonces se proponen 2 clusters.
    '''

    if order_count <= 0:
        return 0

    min_orders = min_orders_per_cluster or int(CLUSTERING_CONFIG["min_orders_per_cluster"])
    max_orders = max_orders_per_cluster or int(CLUSTERING_CONFIG["max_orders_per_cluster"])
    max_allowed_clusters = max_clusters or int(CLUSTERING_CONFIG["max_clusters_per_zone"])

    if order_count <= min_orders:
        return 1

    clusters = int(np.ceil(order_count / max_orders))
    clusters = max(1, clusters)
    clusters = min(clusters, max_allowed_clusters)
    clusters = min(clusters, order_count)

    return clusters


def relabel_clusters_by_position(
    group_df: pd.DataFrame,
    label_column: str = "cluster_local_id",
) -> pd.DataFrame:
    '''
    Reordena etiquetas internas de clusters según ubicación del centroide.

    K-Means puede devolver etiquetas 0, 1, 2 sin un orden intuitivo. Esta función
    las reordena para que sean más estables y fáciles de revisar.
    '''

    if group_df.empty or label_column not in group_df.columns:
        return group_df

    centroids = (
        group_df
        .groupby(label_column, as_index=False)
        .agg(
            latitud_centroide=("latitud", "mean"),
            longitud_centroide=("longitud", "mean"),
        )
        .sort_values(["latitud_centroide", "longitud_centroide"], ascending=[False, True])
        .reset_index(drop=True)
    )

    label_mapping = {
        old_label: new_label
        for new_label, old_label in enumerate(centroids[label_column].tolist(), start=1)
    }

    df = group_df.copy()
    df[label_column] = df[label_column].map(label_mapping).astype(int)

    return df


def build_cluster_name(zone_name: Any, local_cluster_id: int) -> str:
    '''
    Construye el nombre final del cluster.

    Ejemplo:
        zona: LIMA_SUR, id local: 1 -> LIMA_SUR_C01
    '''

    zone = normalize_cluster_text(zone_name)
    return f"{zone}_C{int(local_cluster_id):02d}"


# ============================================================
# 3. VALIDACIÓN DE ENTRADA
# ============================================================

def validate_clustering_input(pedidos_df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    '''
    Valida que la tabla de pedidos tenga lo mínimo para aplicar clustering.

    Devuelve:
        errors, warnings, info
    '''

    errors: list[str] = []
    warnings: list[str] = []
    info: list[str] = []

    if pedidos_df is None or pedidos_df.empty:
        errors.append("La tabla de pedidos está vacía. No se puede aplicar clustering.")
        return errors, warnings, info

    required_columns = ["pedido_id", "latitud", "longitud"]
    missing_columns = [column for column in required_columns if column not in pedidos_df.columns]

    if missing_columns:
        errors.append(
            "Faltan columnas obligatorias para clustering: "
            + ", ".join(missing_columns)
            + "."
        )

    if "zona" not in pedidos_df.columns:
        warnings.append("La columna 'zona' no existe. Todos los pedidos se agruparán como SIN_ZONA.")

    if KMeans is None:
        errors.append(
            "No se pudo importar KMeans desde scikit-learn. "
            "Verifica que la librería scikit-learn esté instalada."
        )

    if not errors:
        valid_coordinates = has_valid_coordinates(pedidos_df)
        invalid_count = int((~valid_coordinates).sum())

        if invalid_count > 0:
            warnings.append(
                f"Existen {invalid_count} pedidos sin coordenadas válidas. "
                "Serán marcados como SIN_CLUSTER."
            )

        info.append(f"Pedidos recibidos para clustering: {len(pedidos_df)}.")

    return errors, warnings, info


# ============================================================
# 4. CLUSTERING DE UN GRUPO DE PEDIDOS
# ============================================================

def cluster_single_group(
    group_df: pd.DataFrame,
    zone_name: str,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    '''
    Aplica clustering a un grupo específico de pedidos.

    Normalmente este grupo corresponde a una zona operativa. Si el grupo tiene
    pocos pedidos, todos se asignan a un solo cluster. Si tiene más pedidos, se
    aplica K-Means.
    '''

    cfg = config or CLUSTERING_CONFIG
    df = group_df.copy()

    coordinate_columns = cfg.get("coordinate_columns", ["latitud", "longitud"])
    cluster_column = cfg.get("cluster_column", "cluster")

    order_count = len(df)
    n_clusters = choose_cluster_count(
        order_count=order_count,
        min_orders_per_cluster=int(cfg.get("min_orders_per_cluster", 3)),
        max_orders_per_cluster=int(cfg.get("max_orders_per_cluster", 12)),
        max_clusters=int(cfg.get("max_clusters_per_zone", 5)),
    )

    if order_count == 0:
        return df

    if n_clusters <= 1:
        df["cluster_local_id"] = 1
        df["cluster_method"] = "single_cluster"
    else:
        coordinates = df[coordinate_columns].astype(float).to_numpy()

        model = KMeans(
            n_clusters=n_clusters,
            random_state=int(cfg.get("random_state", 42)),
            n_init=int(cfg.get("n_init", 10)),
            max_iter=int(cfg.get("max_iter", 300)),
        )

        labels = model.fit_predict(coordinates)

        # Primero se guarda la etiqueta original de K-Means.
        df["cluster_local_id"] = labels.astype(int)

        # Luego se reetiqueta para que los clusters tengan un orden más entendible.
        df = relabel_clusters_by_position(df, label_column="cluster_local_id")
        df["cluster_method"] = "kmeans"

    df[cluster_column] = df["cluster_local_id"].apply(
        lambda local_id: build_cluster_name(zone_name, local_id)
    )

    return df


# ============================================================
# 5. CLUSTERING GENERAL DE PEDIDOS
# ============================================================

def run_order_clustering(
    pedidos_df: pd.DataFrame,
    group_by_zone: bool | None = None,
    config: dict[str, Any] | None = None,
) -> ClusteringResult:
    '''
    Ejecuta el agrupamiento de pedidos.

    Parámetros:
        pedidos_df:
            Tabla de pedidos preparada por data.py.

        group_by_zone:
            Si es True, aplica K-Means dentro de cada zona.
            Si es False, aplica K-Means sobre todos los pedidos juntos.
            Si es None, toma el valor de CLUSTERING_CONFIG.

        config:
            Diccionario de configuración. Por defecto usa CLUSTERING_CONFIG.

    Resultado:
        ClusteringResult con pedidos clusterizados, resumen y centroides.
    '''

    cfg = config or CLUSTERING_CONFIG
    cluster_column = cfg.get("cluster_column", "cluster")

    errors, warnings, info = validate_clustering_input(pedidos_df)

    if errors:
        return ClusteringResult(errors=errors, warnings=warnings, info=info)

    df = pedidos_df.copy()

    if cluster_column in df.columns:
        info.append(f"La columna '{cluster_column}' ya existía y será reemplazada por el nuevo clustering.")

    df[cluster_column] = "SIN_CLUSTER"
    df["cluster_local_id"] = np.nan
    df["cluster_method"] = "not_clustered"

    if "zona" not in df.columns:
        df["zona"] = "SIN_ZONA"

    df["zona"] = df["zona"].apply(normalize_cluster_text)

    valid_coordinates = has_valid_coordinates(df)
    valid_df = df.loc[valid_coordinates].copy()
    invalid_df = df.loc[~valid_coordinates].copy()

    if valid_df.empty:
        errors.append("Ningún pedido tiene coordenadas válidas. No se pudo aplicar clustering.")
        return ClusteringResult(
            pedidos_clusterizados=df,
            errors=errors,
            warnings=warnings,
            info=info,
        )

    use_group_by_zone = (
        bool(cfg.get("group_by_zone", True))
        if group_by_zone is None
        else bool(group_by_zone)
    )

    clustered_parts: list[pd.DataFrame] = []

    if use_group_by_zone:
        info.append("Clustering configurado por zona operativa.")

        for zone_name, zone_group in valid_df.groupby("zona", sort=True):
            clustered_group = cluster_single_group(
                group_df=zone_group,
                zone_name=zone_name,
                config=cfg,
            )
            clustered_parts.append(clustered_group)
    else:
        info.append("Clustering configurado de forma global, sin separar por zona.")

        global_group = valid_df.copy()
        global_group["zona"] = "GLOBAL"

        clustered_group = cluster_single_group(
            group_df=global_group,
            zone_name="GLOBAL",
            config=cfg,
        )
        clustered_parts.append(clustered_group)

    clustered_valid_df = pd.concat(clustered_parts, ignore_index=False)

    if not invalid_df.empty:
        invalid_df[cluster_column] = "SIN_CLUSTER"
        invalid_df["cluster_local_id"] = 0
        invalid_df["cluster_method"] = "invalid_coordinates"

        final_df = pd.concat([clustered_valid_df, invalid_df], ignore_index=False)
    else:
        final_df = clustered_valid_df

    final_df = final_df.sort_index().copy()
    final_df = add_cluster_statistics_to_orders(final_df, cluster_column=cluster_column)
    final_df = add_preliminary_order_sequence(final_df, cluster_column=cluster_column)

    resumen = build_cluster_summary(final_df, cluster_column=cluster_column)
    centroides = build_cluster_centroids(final_df, cluster_column=cluster_column)

    info.append(f"Clusters generados: {resumen[cluster_column].nunique() if not resumen.empty else 0}.")
    info.append("Pedidos clusterizados correctamente.")

    return ClusteringResult(
        pedidos_clusterizados=final_df,
        resumen_clusters=resumen,
        centroides_clusters=centroides,
        errors=errors,
        warnings=warnings,
        info=info,
    )


def run_clustering(
    data_or_df: Any,
    group_by_zone: bool | None = None,
    config: dict[str, Any] | None = None,
) -> ClusteringResult:
    '''
    Función flexible para ejecutar clustering desde app.py.

    Puede recibir:
    - un DataFrame de pedidos;
    - un objeto DSSData generado por data.py.

    Esto facilita la integración posterior con la aplicación Streamlit.
    '''

    if isinstance(data_or_df, pd.DataFrame):
        pedidos_df = data_or_df
    elif hasattr(data_or_df, "pedidos_operativos"):
        pedidos_df = data_or_df.pedidos_operativos
    elif hasattr(data_or_df, "pedidos"):
        pedidos_df = data_or_df.pedidos
    else:
        return ClusteringResult(
            errors=[
                "Entrada no reconocida. Se esperaba un DataFrame o un objeto DSSData con pedidos_operativos."
            ]
        )

    return run_order_clustering(
        pedidos_df=pedidos_df,
        group_by_zone=group_by_zone,
        config=config,
    )


# ============================================================
# 6. ESTADÍSTICAS Y RESÚMENES DE CLUSTERS
# ============================================================

def add_cluster_statistics_to_orders(
    pedidos_df: pd.DataFrame,
    cluster_column: str = "cluster",
) -> pd.DataFrame:
    '''
    Agrega estadísticas del cluster a cada pedido.

    Esto ayuda a routing.py porque cada pedido ya conoce:
    - cuántos pedidos tiene su cluster;
    - cuánto volumen total contiene su cluster.
    '''

    df = pedidos_df.copy()

    if df.empty or cluster_column not in df.columns:
        return df

    df["_volumen_calc"] = get_numeric_column_or_zero(df, "volumen_m3")

    stats = (
        df
        .groupby(cluster_column, as_index=False)
        .agg(
            cluster_n_pedidos=("pedido_id", "count"),
            cluster_volumen_total_m3=("_volumen_calc", "sum"),
        )
    )

    df = df.merge(stats, how="left", on=cluster_column)
    df = df.drop(columns=["_volumen_calc"])

    return df


def add_preliminary_order_sequence(
    pedidos_df: pd.DataFrame,
    cluster_column: str = "cluster",
) -> pd.DataFrame:
    '''
    Agrega un orden preliminar dentro de cada cluster.

    Este orden NO es la ruta final. Solo organiza los pedidos por ventana horaria
    e identificador, para que la revisión sea más clara antes del ruteo.
    '''

    df = pedidos_df.copy()

    sort_columns: list[str] = [cluster_column]

    if "ventana_inicio_min" in df.columns:
        sort_columns.append("ventana_inicio_min")

    if "pedido_id" in df.columns:
        sort_columns.append("pedido_id")

    existing_sort_columns = [column for column in sort_columns if column in df.columns]

    if existing_sort_columns:
        df = df.sort_values(existing_sort_columns).copy()

    df["orden_preliminar_cluster"] = (
        df
        .groupby(cluster_column)
        .cumcount()
        .add(1)
    )

    return df.sort_index()


def build_cluster_summary(
    pedidos_df: pd.DataFrame,
    cluster_column: str = "cluster",
) -> pd.DataFrame:
    '''
    Genera una tabla resumen por cluster.

    Esta salida sirve para validar si los grupos formados son razonables antes
    de pasar al ruteo.
    '''

    if pedidos_df.empty or cluster_column not in pedidos_df.columns:
        return pd.DataFrame()

    df = pedidos_df.copy()
    df["_volumen_calc"] = get_numeric_column_or_zero(df, "volumen_m3")

    aggregation: dict[str, tuple[str, str]] = {
        "zona": ("zona", "first"),
        "n_pedidos": ("pedido_id", "count"),
        "volumen_total_m3": ("_volumen_calc", "sum"),
        "latitud_centroide": ("latitud", "mean"),
        "longitud_centroide": ("longitud", "mean"),
        "cluster_method": ("cluster_method", "first"),
    }

    if "ventana_inicio_min" in df.columns:
        aggregation["ventana_inicio_min"] = ("ventana_inicio_min", "min")

    if "ventana_fin_min" in df.columns:
        aggregation["ventana_fin_min"] = ("ventana_fin_min", "max")

    summary = (
        df
        .groupby(cluster_column, as_index=False)
        .agg(**aggregation)
        .sort_values(["zona", cluster_column])
        .reset_index(drop=True)
    )

    if "ventana_inicio_min" in summary.columns:
        summary["ventana_inicio"] = summary["ventana_inicio_min"].apply(
            lambda value: minutes_to_hhmm(value) if pd.notna(value) else ""
        )

    if "ventana_fin_min" in summary.columns:
        summary["ventana_fin"] = summary["ventana_fin_min"].apply(
            lambda value: minutes_to_hhmm(value) if pd.notna(value) else ""
        )

    summary["volumen_total_m3"] = summary["volumen_total_m3"].round(3)
    summary["latitud_centroide"] = summary["latitud_centroide"].round(6)
    summary["longitud_centroide"] = summary["longitud_centroide"].round(6)

    return summary


def build_cluster_centroids(
    pedidos_df: pd.DataFrame,
    cluster_column: str = "cluster",
) -> pd.DataFrame:
    '''
    Genera una tabla con centroides de cada cluster.

    Estos centroides pueden usarse más adelante para visualizaciones en mapa.
    '''

    if pedidos_df.empty or cluster_column not in pedidos_df.columns:
        return pd.DataFrame()

    centroids = (
        pedidos_df
        .groupby(cluster_column, as_index=False)
        .agg(
            zona=("zona", "first"),
            latitud_centroide=("latitud", "mean"),
            longitud_centroide=("longitud", "mean"),
            n_pedidos=("pedido_id", "count"),
        )
        .sort_values(["zona", cluster_column])
        .reset_index(drop=True)
    )

    centroids["latitud_centroide"] = centroids["latitud_centroide"].round(6)
    centroids["longitud_centroide"] = centroids["longitud_centroide"].round(6)

    return centroids


# ============================================================
# 7. EXPORTACIÓN DE RESULTADOS
# ============================================================

def save_clustering_outputs(
    result: ClusteringResult,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    '''
    Guarda los resultados de clustering en archivos CSV.

    Por defecto, los guarda dentro de outputs/routes/.
    '''

    ensure_project_directories()

    if output_dir is None:
        output_dir = OUTPUT_SUBDIRS["routes"]

    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: dict[str, Path] = {}

    pedidos_path = output_dir / "pedidos_clusterizados.csv"
    resumen_path = output_dir / "resumen_clusters.csv"
    centroides_path = output_dir / "centroides_clusters.csv"

    if not result.pedidos_clusterizados.empty:
        result.pedidos_clusterizados.to_csv(pedidos_path, index=False, encoding="utf-8-sig")
        saved_paths["pedidos_clusterizados"] = pedidos_path

    if not result.resumen_clusters.empty:
        result.resumen_clusters.to_csv(resumen_path, index=False, encoding="utf-8-sig")
        saved_paths["resumen_clusters"] = resumen_path

    if not result.centroides_clusters.empty:
        result.centroides_clusters.to_csv(centroides_path, index=False, encoding="utf-8-sig")
        saved_paths["centroides_clusters"] = centroides_path

    return saved_paths


# ============================================================
# 8. REPORTES EN CONSOLA
# ============================================================

def format_clustering_report(result: ClusteringResult) -> str:
    '''
    Genera un reporte textual del resultado de clustering.

    Este reporte se puede mostrar en consola o en Streamlit.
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

    if not result.resumen_clusters.empty:
        lines.append("")
        lines.append("Resumen de clusters:")
        lines.append(result.resumen_clusters.to_string(index=False))

    return "\n".join(lines)


def print_clustering_report(result: ClusteringResult) -> None:
    '''Imprime el reporte de clustering en consola.'''

    print(format_clustering_report(result))


# ============================================================
# 9. PRUEBA DIRECTA DEL MÓDULO
# ============================================================

if __name__ == "__main__":
    '''
    Permite probar este archivo ejecutando:
        python clustering.py

    Esta prueba:
    1. Verifica que existan las plantillas de ejemplo.
    2. Carga los datos con data.py.
    3. Ejecuta clustering sobre pedidos_operativos.
    4. Guarda salidas en outputs/routes/.
    '''

    from data import create_example_templates, load_dss_data

    ensure_project_directories()
    create_example_templates(overwrite=False)

    dss_data = load_dss_data(raise_on_errors=False)

    clustering_result = run_clustering(dss_data)

    print_clustering_report(clustering_result)

    if clustering_result.is_valid:
        saved = save_clustering_outputs(clustering_result)

        print("\nArchivos generados:")
        for name, path in saved.items():
            print(f"  - {name}: {path}")

        print("\nResultado: clustering.py funciona correctamente y los pedidos están agrupados.")
    else:
        print("\nResultado: clustering.py encontró errores. Revisa el reporte anterior.")
