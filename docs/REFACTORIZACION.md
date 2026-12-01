# Refactorización arquitectónica — registro de trabajo

Rama: `refactor/arquitectura` · Punto de restauración: etiqueta `pre-refactor` (commit `ada1f04` en `main` tras la reescritura del historial; incluye los cambios locales que había sin confirmar).
Regla de avance: cada bloque se implementa, se prueba y se documenta antes de empezar el siguiente.

## Estado por bloque

| Bloque | Estado | Evidencia |
|---|---|---|
| 0. Respaldo y diagnóstico | ✅ Hecho | Rama, etiqueta, auditoría verificada contra el código (ver abajo) |
| 1. Arquitectura y núcleo compartido | ✅ Hecho | `AI/src/senas/{config,domain,ml/datasets,ml/migration,infrastructure/vision}`, 28 pruebas |
| 2. Red neuronal manual | ✅ Hecho | `AI/src/senas/ml/{nn,models,registry,evaluation}`, 20 pruebas, LOUO medido |
| 3. Captura y procesamiento | 🟡 Implementado, falta probar con cámara | `application/realtime.py`, `interfaces/cli/{recolectar,predecir}.py`, cámara/Firebase/voz en `infrastructure/`, 16 pruebas. **Falta la validación manual con cámara** |
| 4. API, Firebase, ESP32, frontend | ⏳ Pendiente | |
| 5. Limpieza | ⏳ Pendiente | **No se ha eliminado ningún script antiguo**: el nuevo pipeline todavía no los sustituye en tiempo real |
| 6. Validación y README | ⏳ Parcial | Este documento; el README se reescribe al final |

## Verificación de la auditoría (Bloque 0)

| Hallazgo | ¿Sigue vigente? | Comprobación |
|---|---|---|
| A1 Rutas recolector ≠ entrenador | Sí | `recolectar_estatico.py` → `data/numeros`; `entrenar_estatico.py` → `data/estaticos` |
| A2/A3 Tres formatos CSV; `KarlaBueso/` legado | Sí | Confirmado. Además hay 4 CSV con solo la cabecera (JorgeCasa T e Y, LuisAguilar X, MariCasa V) |
| A4 `hand_to_vec` duplicado | Sí | En 6 archivos |
| A7 `entrenar_esp32.py` inexistente | Sí | `prediccion_esp32.py` lo menciona y el archivo no existe |
| A10 requirements incompleto | Sí | Faltan flask, flask-cors, pyserial, colorama, imbalanced-learn, pytest |
| M1/M2 Escalador y SMOTE antes del split | Sí | En los 4 entrenadores |
| M5 La API no espeja | Sí | `api/app.py` no hace `flip` |
| S1/S2/S3 debug, pickle de ruta del cliente, CORS duplicado | Sí | `api/app.py` |
| F1/F2 Endpoints rotos | Sí | `entrenamiento_total.py` no existe; `/usar_modelo` no está definido |
| P0-4 Claves en el historial | **No** | `git log --all -S private_key` no devuelve ningún commit |
| Nuevo | — | `platformio.ini` tenía `cd A` pegado en `lib_deps` (rompía la compilación). Corregido |

## Arquitectura implementada (Bloques 1 y 2)

```
AI/
├── pyproject.toml              paquete `senas` (layout src/), configuración de pytest
├── src/senas/
│   ├── config.py               rutas absolutas + variables de entorno SENAS_*
│   ├── domain/                 núcleo sin dependencias de MediaPipe, OpenCV, Flask ni Firebase
│   │   ├── errors.py           FeatureError, DatasetError, ModelCompatibilityError
│   │   ├── landmarks.py        constantes + entidad HandObservation
│   │   └── features.py         ÚNICA extracción y normalización (hand-raw-v1, hand-norm-v1, seq-raw-v1)
│   ├── ml/
│   │   ├── datasets.py         esquema único, carga estricta, huella SHA-256, duplicados
│   │   ├── migration.py        lectores de los formatos heredados (solo los usa la migración)
│   │   ├── nn/functional.py    He, ReLU, softmax/log-softmax estables, entropía cruzada + gradiente
│   │   ├── nn/network.py       MLP: forward, backprop, dropout invertido, L2
│   │   ├── nn/optimizers.py    Adam, SGD con momentum
│   │   ├── nn/training.py      mini-batches, validación, parada temprana con restauración
│   │   ├── models.py           MLPClassifier (estandarizador ajustado solo con train) + RandomForestBaseline
│   │   ├── registry.py         weights.npz + meta.json, carga validada sin pickle
│   │   └── evaluation.py       métricas y leave-one-user-out
│   ├── infrastructure/vision/mediapipe_adapter.py   el único módulo que conoce MediaPipe
│   └── interfaces/cli/entrenar.py                   `evaluar` y `entrenar`
├── scripts/migrar_datasets.py  formatos heredados → data/static/ (no toca los originales)
└── tests/                      pytest
```

Las dependencias van siempre hacia dentro: `interfaces → ml → domain` e `infrastructure → domain`. `domain` solo importa NumPy.

### Decisiones

- **Se guardan los landmarks crudos y la normalización la fija la versión de features.** Así el mismo CSV sirve para cualquier versión y un cambio de normalización no obliga a recapturar datos. La versión de features se guarda en `meta.json` y la carga falla si no coincide.
- **Normalización `hand-norm-v1`**: se resta la muñeca y se divide por ‖p9 − p0‖ en el plano x,y, igual que en el experimento de la auditoría. **No** se canoniza la mano izquierda: los datos históricos no registran la lateralidad, así que no se puede aplicar sobre ellos sin inventarla.
- **La validación de la parada temprana retiene un usuario completo**, no un 10 % aleatorio, para no repetir la fuga M3 dentro del entrenamiento.
- **Random Forest se usa solo en `evaluar`** como línea base y no se persiste. Así ningún código nuevo usa pickle.
- **Estructura proporcional**: no se crearon `application/use_cases`, `dto` ni `contracts` vacíos. Se añadirán cuando una segunda interfaz (API o escritorio) consuma el mismo servicio, en el Bloque 3 o 4.

### Esquema de datos estático

`label,user_id,session_id,timestamp_ms,lm0_x,lm0_y,lm0_z,…,lm20_z`: un CSV por sesión en `AI/data/static/`. El cargador rechaza cualquier cabecera distinta, cualquier valor no finito y cualquier fila sin usuario o sesión.
En los datos migrados, `timestamp_ms` es el **inicio de la sesión** (los formatos heredados no tienen marca temporal por fila) o la fecha de modificación del archivo cuando la carpeta no tenía fecha.

### Migración ejecutada

`python AI/scripts/migrar_datasets.py`: 15 sesiones con usuario y **97 100 filas, 0 rechazadas** (coincide con la auditoría), más `numeros` (10 684 filas, usuario desconocido). `KarlaBueso/` queda en cuarentena (`data/static/_cuarentena/KarlaBueso.txt`). `data/estaticos` (620 MB, sin usuario) solo se migra con `--incluir-estaticos`. Informe: `AI/data/static/migracion.json`.

## Resultados (mismo protocolo: leave-one-user-out, 15 usuarios, 24 letras)

| Modelo | Features | Media | Peor usuario | Mejor usuario | Macro-F1 | Referencia auditoría |
|---|---|---|---|---|---|---|
| RF 150 árboles | crudo | 0,712 | 0,429 | 0,912 | 0,704 | 0,710 |
| RF 150 árboles | normalizado | 0,827 | 0,521 | 0,957 | 0,820 | 0,826 |
| MLP 63→128→64→24 | crudo | 0,830 | 0,490 | 0,967 | 0,827 | — |
| **MLP 63→128→64→24** | **normalizado** | **0,844** | 0,500 | **0,976** | **0,837** | — |

Informes: `AI/reports/evaluacion_20261201_004258.json` (RF) y `evaluacion_20261201_011910.json` (MLP). Una sola semilla (42).
Lectura: el nuevo pipeline reproduce la línea base de la auditoría (±0,003). La red manual normalizada supera a RF en media, macro-F1 y mejor usuario. En el peor usuario (0,500) queda ligeramente por debajo de RF (0,521), así que la generalización a usuarios atípicos sigue siendo el principal límite. Falta repetir con 3 semillas (§8.3 de la auditoría) antes de afirmar diferencias menores de unos 2 puntos.

## Pruebas

`cd AI && python -m pytest`: 48 pruebas. Cubren la extracción y normalización (invariancias, regresión contra el código heredado y contra `docs/baseline.py`), el esquema y la migración, el adaptador de MediaPipe con dobles de prueba, el gradient check con y sin L2, la estabilidad numérica, la pérdida inicial ≈ ln K, el sobreajuste de un lote pequeño, el determinismo, la parada temprana, la persistencia y la compatibilidad, y que LOUO no filtre grupos.

## Registro de archivos

| Archivo | Acción | Motivo |
|---|---|---|
| `AI/src/senas/**`, `AI/tests/**`, `AI/scripts/migrar_datasets.py`, `AI/pyproject.toml` | Creado | Núcleo nuevo |
| `platformio.ini` | Modificado | Se quitó `cd A` de `lib_deps` |
| `docs/AUDITORIA_TECNICA.md`, `docs/baseline.py` | Conservado | Referencia |
| Todos los `AI/*.py` antiguos, `AI/api/app.py`, `AI/modelos*`, `AI/data/*` heredados | **Conservado sin cambios** | Siguen siendo los puntos de entrada en tiempo real hasta el Bloque 3 |

## Bloque 3: captura e inferencia en tiempo real

### Componentes

| Responsabilidad | Módulo | Sustituye a |
|---|---|---|
| Cámara (apertura, lectura sin bucle activo) | `infrastructure/vision/camera.py` | 7 inicializaciones copiadas; F8 |
| Landmarks MediaPipe + espejo unificado | `infrastructure/vision/mediapipe_adapter.py` (`HandTracker`) | `hands.process` en cada script |
| Clasificación de una o varias manos | `application/realtime.py` → `StaticRecognizer` | `predict_best_for_detected_hands` (3 ramas de relleno) |
| Confirmación de letras por consenso | `LetterConfirmer` | lógica de una sola predicción (F7) |
| Construcción de frases | `Phrase` | `do_space / do_backspace / do_enter` |
| Botones virtuales por permanencia | `DwellButtons` (misma geometría y tiempos) | `get_virtual_buttons / process_virtual_buttons` |
| Ventana de secuencias (captura **y** predicción) | `SequenceBuffer` | dos implementaciones distintas |
| Firebase | `infrastructure/firebase/publisher.py` | `FirebaseWorker`, `init_firebase`, `load_firebase_config` |
| Voz | `infrastructure/speech.py` | `tts_worker` |
| Interfaz de escritorio | `interfaces/cli/recolectar.py`, `predecir.py`, `overlay.py` | 3 recolectores + 3 predictores |

### Cambios de comportamiento (documentados y probados)

| Cambio | Motivo | Cómo volver al comportamiento anterior |
|---|---|---|
| Una letra se confirma con 4 de las 6 últimas predicciones ≥ umbral (antes bastaba 1) | F7: letras espurias | `--ventana 1 --votos 1` |
| Umbral por defecto 0,5 (antes 0,30) | La confianza es un softmax, no un `predict_proba` de RF | `--umbral 0.3` |
| `--repetir S` permite escribir letras dobles manteniendo la seña | F7: "LL" era imposible | Sin la opción, igual que antes: hay que retirar la mano |
| La mano que señala un botón no se clasifica como letra; `--botones dos-manos` | F6 | `--botones cualquier-mano` (por defecto) |
| Un frame inválido vacía el buffer de secuencias | M8: secuencias no contiguas | No hay. Afecta igual a la captura y a la predicción |
| `--no-requiere-pose`, `--no-reiniciar-buffer` funcionan | F5 | — |
| Captura: espera ESPACIO por clase, descarta 1 s, máximo 10 muestras/s, 1 mano, una escritura por clase, timestamp real | D1, D3, D4, D5 | `--descartar 0 --hz 30` |
| Rutas de Firebase leídas de `secrets/firebase_config.json` | **Error nuevo**: el archivo usa `oracionActual/ultimaEnviada/historial` y el script antiguo buscaba `live/last/history`, así que siempre usaba las rutas de reserva del código | Ahora se aceptan ambos nombres; una clave desconocida es un error |
| Al salir se vacía la cola de Firebase antes de cerrar | F9 | — |

### Modelos entrenados con el pipeline nuevo (`AI/models/`)

| Modelo | Datos | Validación | Resultado |
|---|---|---|---|
| `letras_mlp_v1` (63→128→64→24, `hand-norm-v1`) | 97 100 muestras, 15 usuarios | LOUO (Bloque 2) | 0,844 de media; parada temprana en la época 3 con un usuario retenido (val 0,930) |
| `gestos_mlp_v1` (6480→128→64→18, `seq-raw-v1`) | 238 secuencias, **1 usuario sin identificar** | k-fold estratificado ×5 (**optimista**) | MLP 0,895 frente a RF (500 árboles) 0,933 |

En secuencias **RF supera a la red**. Con 238 muestras para 6 480 dimensiones, el MLP sobre el vector plano no es la mejor opción. Lo indicado (auditoría §3.3) es remuestrear y añadir velocidades antes de cambiar el modelo, y sobre todo capturar más secuencias de más usuarios.

### Medidas sin cámara

- Pipeline completo (carga → features → red → predicción) sobre 300 muestras de un usuario visto en el entrenamiento: 292/300.
- Latencia del clasificador estático: p50 = 0,049 ms, p95 = 0,073 ms (1 000 llamadas). No medí la latencia del RF antiguo en las mismas condiciones.
- Tamaño en disco: 145 KB (`letras_mlp_v1`), frente a 28–785 MB de los `.pkl` RF.
- `HandTracker` con MediaPipe 0.10.9 real sobre una imagen vacía: sin manos y sin pose, sin errores.

### Validación manual pendiente (necesita cámara)

1. `python -m senas.interfaces.cli.predecir estatico --modelo letras_mlp_v1`: escribir una frase, usar los tres botones y las teclas ESPACIO, BACKSPACE, ENTER y Q.
2. Lo mismo con `--firebase`: comprobar las 3 rutas en la consola de Firebase y que la última frase llegue al salir.
3. `python -m senas.interfaces.cli.predecir dinamico --modelo gestos_mlp_v1 --voz`
4. `python -m senas.interfaces.cli.recolectar estatico --usuario Prueba --clases A B --muestras 50`, y después `entrenar evaluar` debe leer ese archivo sin moverlo.
5. Ajustar `--umbral`, `--votos` y `--repetir` según cómo se sienta la escritura.

## Pendiente y riesgos

- Bloque 3: validación manual con cámara (lista de arriba). Los scripts antiguos siguen en su sitio hasta que esa validación salga bien.
- **Sin clase de rechazo, la red da confianzas muy altas a manos que no son ninguna letra** (en una prueba, una mano aleatoria salió como "B" con 99,99 %). El consenso temporal lo mitiga, pero no lo resuelve: hacen falta capturas de "nada / transición".
- Bloque 4: API (S1–S3, F1–F4, M5), Firebase (F9), ESP32 (A7: no existen datos del guante en el repositorio, así que no se puede entrenar su modelo) y frontend (F2, F12).
- Los modelos `.pkl` históricos usan `hand-raw-v1` + pickle. Se conservan como referencia, pero el código nuevo no los carga.
- La clase de rechazo ("nada / transición") necesita datos que hoy no existen.
