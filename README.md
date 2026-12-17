# SpringPlot

Página web para ajustar modelos viscoelásticos (fraccionarios y clásicos) a datos de creep, relajación, SAOS y flujo, y para analizar ensayos de tensión según ASTM D638-14.

En línea: https://springplot.up.railway.app

## Pestañas

- **Ajuste de datos**: ajusta modelos de pyRheo a creep, relajación, SAOS o flujo estacionario. Muestra parámetros, intervalos de confianza, R², residuos y el modelo recomendado. Los parámetros se dan también en notación E, τ, α (springpot, FMM, KVF, ZFM).
- **Tensión**: análisis ASTM D638-14 (módulo, cero corregido, resistencia, cedencia y ruptura) y ajuste Neo-Hookeano y Mooney-Rivlin. El ajuste hiperelástico no está normado por ASTM.
- **Graficar datos**: curvas de cada probeta de un archivo FIME (M1, M2, …) sin ajustar modelos: E(t), D(t), tensión, deformación o fuerza contra el tiempo, con o sin corrección de rampa. Con dos o más probetas puede mostrar su media y ± una desviación estándar muestral (n − 1, como en ASTM E2586); las probetas desmarcadas no entran en la media. Promediar curvas por intervalos logarítmicos de tiempo no está normado por ASTM.
- **Dieléctrico** (oculta por ahora: el endpoint y el código siguen en el repositorio): ajuste de Debye, Cole-Cole, Cole-Davidson, Havriliak-Negami, el fraccionario de dos elementos (2CR) y dos relajaciones (HN + HN), con término de conducción opcional, a ε′ y ε″ (o M′ y M″) en función de la frecuencia, en todo el rango o en uno elegido. La parte real y la imaginaria se ajustan juntas, con el residuo de cada una dividido entre |ε*| medido (relativo en la magnitud y absoluto en tan δ). Los modelos se basan en pyDielectriX; la medición la cubre ASTM D150 y el ajuste no está normado.
- **Predicción**: evalúa un modelo ajustado en otra respuesta (creep, relajación o SAOS).
- **Interconversión**: ajusta springpot, Maxwell clásico, FMM, KVF, ZFM o una serie de Prony a un ensayo de relajación y predice el creep con D̂(s) = 1/[s² Ê(s)]: fórmula analítica en el springpot y método de Talbot fijo (Abate y Valkó, 2004) en los demás, comprobado contra la forma cerrada de cada modelo. Con el creep medido reporta el error RMS y el sesgo de la predicción. Supone material lineal e invariante en el tiempo; no está normado por ASTM.
- **Orden fraccionario**: curva de springpot, FMM, KVF o ZFM (relajación, creep u oscilación) con E y τ fijos y α de 0 a 1 en un deslizador o escrito (lo que quede fuera se ajusta a 0 o a 1). Con α = 1 y α = 0 se usan las formas clásicas exactas (amortiguador y resorte). Se pueden fijar curvas para compararlas y cargar los parámetros del último ajuste; si el ajuste no es de un archivo FIME, los valores quedan en las unidades del archivo y así se indica.
- **Gráficas 3D**: superficies de E′, E″ y tan δ del springpot, FMM, KVF o ZFM en función de ω y de α.
- **Conformable (experimental)**: ajusta springpot, C-Maxwell, C-Kelvin-Voigt (solo creep) y C-Zener a un ensayo de relajación y a uno de creep, con SciPy y aparte de pyRheo. Las formas salen de resolver el modelo clásico en el tiempo reparametrizado u = t^α/α con x = (t/τ)^α, así que E(t) y D(t) usan los mismos parámetros; la D(t) del Maxwell difiere de la de Kachhia y Gosai (2023, doi:10.1007/s11043-023-09642-8) en el factor Γ(1+1/α). Reporta RMSE relativo, R², AICc, BIC e IC 95 % = ±1.96 EE, y marca cada parámetro en cota o no determinado. Muestra el error contra α, el producto E(t)·D(t), la predicción del creep con los parámetros de relajación (error RMS y sesgo) y descarga un CSV para Origin. No está normado por ASTM.
- **Teoría**: viscoelasticidad lineal, springpot y función de Mittag-Leffler, cada modelo, cada ensayo, relajación dieléctrica, cómo se ajustan y recomiendan los modelos, cómo funciona la predicción y referencias. El contenido está en `frontend/teoria.html`, en español y en inglés.

El botón ES/EN de arriba a la derecha cambia la página a inglés y se recuerda en el navegador. Las descargas (CSV, JSON, Python) quedan en español.

«Reportar un error» (en el encabezado y en el pie de página) abre un formulario de Google en el idioma de la página, con la pestaña y el contexto del último ajuste ya llenados. Las respuestas de los formularios en español e inglés llegan a la misma hoja de cálculo.

## Archivos de entrada

`.xlsx`, `.xls` o `.csv`.

- **Formato FIME**:
  - Fila 1: muestras (M1, M2, …); fila 2: nombres de columna; fila 3: unidades; desde la fila 4: datos.
  - Se detecta el tipo de ensayo y, en creep y relajación, se corrige la rampa de carga.
- **Encabezados con la probeta**: columnas como `Tiempo_M1`, `Tension_M1`, `Deformacion_M1` (también `M1 Tiempo` o `Tension (M1)`, en español o inglés), con las unidades en la segunda fila o entre corchetes; se convierten kPa, Pa, mm/mm, min y similares. Se leen como el formato FIME. En «Graficar datos», una tabla con tiempo, tensión y deformación sin probeta se toma como M1.
- **Otros formatos (conversión automática)**: al subir un archivo, la página lo convierte al formato FIME sin elegir columnas. Salta los metadatos antes de los datos (por ejemplo, los de MTS), reconoce las columnas por su nombre en español o inglés (tiempo, fuerza, desplazamiento o deflectómetro, tensión, deformación), pasa las unidades a s, N, mm, MPa y %, separa las probetas que vengan en bloques y, en un xlsx, usa la primera hoja con datos de ensayo. Si el archivo solo trae fuerza y desplazamiento, pide el área de la sección y la longitud inicial. En compresión toma el valor absoluto. La página muestra qué columna usó para cada variable y permite descargar el archivo convertido. Una tabla que ya viene como D(t) o E(t) contra el tiempo no se convierte.
- **Otro formato**: una fila de encabezados y luego los datos; las columnas se eligen en la página.
- **Dieléctrico**: `.csv`, `.txt` o `.prn` (separados por comas o tabuladores) o Excel, con columnas de frecuencia (Hz o rad/s), parte real y parte imaginaria; el formato de pyDielectriX (`frequency`, `real`, `imag`) se reconoce solo.

## Correr en local

En Windows, con Python 3.12: doble clic en `correr_local.bat`. Crea el entorno `.venv`, instala las dependencias y abre http://127.0.0.1:8000.

A mano:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r backend/requirements.txt
    cd backend
    uvicorn main:app --reload

Si pyRheo no se puede importar, la página usa un respaldo con SciPy (Maxwell y SpringPot; PowerLaw y Cross en flujo) y lo indica en pantalla.

## Pruebas

    cd backend
    python -m pytest tests

## Estructura

- `backend/main.py`: lectura de archivos, detección del formato FIME, corrección de rampa, recomendación de modelo y endpoints.
- `backend/engine.py`: ajuste con pyRheo o con el respaldo de SciPy; métricas e intervalos de confianza.
- `backend/varpro.py`: ajuste por proyección de variables (NNLS para los coeficientes, Nelder-Mead para α y τ).
- `backend/modelos_doctor.py`: conversión de los parámetros de pyRheo a la notación E, τ, α.
- `backend/tensile.py`: análisis ASTM D638-14.
- `backend/graficar.py`: curvas por probeta y su media para «Graficar datos».
- `backend/normalizar.py`: conversión de archivos de otros equipos al formato FIME.
- `backend/interconversion.py`: método de Talbot y ajuste a la relajación para «Interconversión».
- `backend/dielectrico.py`: modelos de relajación dieléctrica y su ajuste.
- `backend/fraccionario.py`: curvas de springpot, FMM, KVF y ZFM para «Orden fraccionario» (Mittag-Leffler con serie, Garrappa y serie asintótica).
- `backend/hiperelastico.py`: ajuste Neo-Hookeano y Mooney-Rivlin.
- `backend/tests/`: pruebas con pytest.
- `frontend/index.html`: interfaz (Plotly y KaTeX).
- `frontend/teoria.html`: contenido de la pestaña «Teoría» (español e inglés).
- `frontend/i18n.js` y `frontend/i18n_en.js`: traducción al inglés de la página, de los mensajes del servidor y de las gráficas.

## Endpoints

| Método | Ruta | Uso |
|---|---|---|
| GET | `/api/status` | Si pyRheo está disponible y los modelos de cada ensayo |
| POST | `/api/preview` | Columnas, primeras filas, hojas y muestras del archivo |
| POST | `/api/fit` | Ajuste de creep, relajación, SAOS o flujo |
| POST | `/api/tensile` | Análisis de tensión D638 y ajuste hiperelástico |
| POST | `/api/predict` | Evaluación de un modelo ajustado en otra respuesta |
| POST | `/api/alpha` | Curva de un modelo ajustado con otro α |
| POST | `/api/fraccionario` | Curva de springpot, FMM, KVF o ZFM con E, τ y α dados |
| POST | `/api/normalizar` | Convierte un archivo de otro equipo o formato al formato FIME |
| POST | `/api/graficar` | Curvas de cada probeta de un archivo FIME y su media |
| POST | `/api/conformable` | Springpot y modelos conformables (C-Maxwell, C-Kelvin-Voigt, C-Zener) en relajación y creep, predicción cruzada y producto E·D |
| POST | `/api/interconversion` | Ajuste a E(t) y D(t) predicha por Talbot; error contra el creep medido |
| POST | `/api/dielectrico` | Ajuste de modelos dieléctricos a ε′ y ε″ (o M′ y M″) |

## Despliegue

Railway construye la imagen con `Dockerfile` (configurado en `railway.json`) y despliega cada push a `main`. La revisión de salud usa `/api/status`.
