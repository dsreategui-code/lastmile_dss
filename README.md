# Last Mile DSS

Sistema de Soporte a las Decisiones (DSS) para optimización de rutas de última milla en Lima Metropolitana.

Artefacto desarrollado como parte de tesis de investigación sobre logística de última milla, clustering geográfico y ruteo con restricciones (CVRP/VRPTW).

---

## Requisitos

- **Python 3.10 o superior** (recomendado 3.11)
- pip
- ~500 MB de espacio en disco para dependencias

---

## Instalación local (paso a paso)

### 1. Descomprime el proyecto

Descomprime `lastmile_dss.zip` en la carpeta que prefieras. Por ejemplo:

```
C:\Users\Rocio\Documents\lastmile_dss\
```

### 2. Abre una terminal en la carpeta del proyecto

**Windows**: clic derecho dentro de la carpeta → "Abrir en Terminal" (o abre PowerShell y `cd` a la carpeta).

**Mac/Linux**: abre Terminal y `cd` a la carpeta.

### 3. (Recomendado) Crea un entorno virtual

```bash
python -m venv venv
```

Actívalo:

- **Windows**: `venv\Scripts\activate`
- **Mac/Linux**: `source venv/bin/activate`

### 4. Instala las dependencias

```bash
pip install -r requirements.txt
```

Esto puede tardar 3–5 minutos la primera vez.

### 5. Ejecuta la aplicación

```bash
streamlit run app.py
```

Streamlit abrirá automáticamente tu navegador en `http://localhost:8501`.

---

## Cómo usar la app

La app tiene dos modos de uso:

### Modo Demostración
1. En la pantalla de inicio, elige **"Demostración"**.
2. La app carga datos sintéticos de Lima (depósito en Callao + 28 pedidos en distritos como San Isidro, Miraflores, Surco, etc.).
3. Sigue el stepper: Datos → Clustering → Ruteo → Simulación → Métricas → Visualización.
4. El mapa Folium muestra las rutas optimizadas con marcadores numerados por vehículo.

### Modo Validación
1. Elige **"Validación"** en el inicio.
2. Configura el número de iteraciones (default 30) y los escenarios a comparar.
3. Ejecuta para obtener comparativas estadísticas entre escenarios `base`, `dss_planificacion` y `dss_completo`.

### Tus propios datos
Puedes reemplazar los archivos en `data/` con tus datos reales manteniendo el mismo formato:
- `pedidos.xlsx` — pedidos a entregar
- `vehiculos.xlsx` — flota disponible
- `zonas.xlsx` — distritos / zonas
- `matriz_tiempos.xlsx` — tiempos entre nodos
- `factores_trafico.xlsx` — factor por hora del día
- `matriz_seguridad.xlsx` — índice de seguridad por zona
- `tiempos_servicio.xlsx` — tiempo de servicio por tipo
- `parametros.xlsx` — parámetros globales

---

## Estructura del proyecto

```
lastmile_dss/
├── app.py              # Interfaz Streamlit (UI principal)
├── config.py           # Configuración global y constantes
├── data.py             # Carga, validación y generación de datos
├── clustering.py       # Agrupamiento geográfico de pedidos
├── routing.py          # Optimización de rutas (OR-Tools)
├── simulation.py       # Simulación de ejecución (SimPy)
├── metrics.py          # Cálculo de KPIs y comparativas
├── visualization.py    # Mapas Folium y gráficos Plotly
├── data/               # Plantillas Excel de entrada
├── outputs/            # Resultados generados
├── exports/            # Exportaciones (CSV/Excel)
├── assets/             # Recursos visuales
├── requirements.txt    # Dependencias Python
└── README.md           # Este archivo
```

---

## Solución de problemas

**"streamlit: command not found"**
→ Activa el entorno virtual primero (paso 3).

**"ModuleNotFoundError: ortools"**
→ Vuelve a correr `pip install -r requirements.txt` con el venv activado.

**El mapa no carga**
→ Verifica conexión a internet (Folium descarga los tiles de CartoDB).

**Puerto 8501 en uso**
→ `streamlit run app.py --server.port 8502`

---

## Contacto

Rocío Lima — Tesis sobre DSS para logística de última milla.
