# Auditoría técnica — bio-prototype (traductor de lengua de señas)

Fecha: 2026-11-30 · Rama `main` (commit 6fd104e + cambios sin commitear en `AI/predecir_en_tiempo_real.py` y `platformio.ini`)
Alcance: `AI/` (Python), `AI/api/app.py` (Flask), `src/main.cpp` (ESP32), `client/` (React, solo puntos de integración).
Fase: solo análisis. No se modificó ningún archivo del repositorio.

Leyenda: **[ERROR]** = defecto comprobado en el código o con un experimento · **[MEJORA]** = oportunidad justificada · **[OPCIONAL]** = refinamiento.

---

## 1. Diagnóstico ejecutivo

**Constatación principal: el proyecto no contiene ninguna red neuronal, ni manual ni de biblioteca.** Todos los modelos son `RandomForestClassifier` de scikit-learn:

| Script | Modelo |
|---|---|
| `AI/entrenar_estatico.py:164` | RandomForest (warm_start, 25→400 árboles) |
| `AI/entrenar_dinamico.py:124` | RandomForest (500 árboles) |
| `AI/entrenar_secuencias.py:108` | RandomForest (500 árboles) |
| `AI/recolectar_entrenar_automatico.py:175` | RandomForest (250 árboles) + SMOTE |

Una búsqueda en todo el código de `MLP|neural|sigmoid|relu|softmax|backprop|torch|keras|tensorflow` no devuelve nada fuera de esos imports de RandomForest. El README también lo dice: "Ambos usan RandomForestClassifier".

Por eso la sección 2 de esta auditoría no puede evaluar una implementación que no existe. En su lugar, (a) evalúa el modelo actual y (b) especifica cómo debería ser la red neuronal manual, con su matemática, para que se construya sobre una base correcta.

**Nivel de madurez: prototipo funcional (demo), sin la validez experimental necesaria para hacer afirmaciones de precisión.**
- La extracción de características con MediaPipe funciona, y también la interacción en tiempo real (buffer de frase, botones virtuales, envío a Firebase en un hilo aparte).
- Las métricas que se reportan hoy están infladas (ver §3 y el experimento de §8.1): el **98,5 % de "accuracy"** baja a **71,0 %** cuando se evalúa con una persona que el modelo no ha visto.
- Hay pipelines rotos o desconectados: carpetas que no coinciden, un endpoint que llama a un script inexistente y un endpoint del frontend que la API no tiene.
- La API presenta riesgos de seguridad serios (§5).
- No hay pruebas automatizadas, ni módulo compartido, ni configuración centralizada.

---

## 2. Auditoría de arquitectura y estructura

### 2.1 Estructura real

```
AI/
  recolectar_estatico.py        captura 1 mano → data/numeros/<L>.csv (63 feats, sin cabecera, etiqueta al final)
  recolectar_dinamico.py        captura secuencias manos+pose → data/dias/<G>.csv (45×144 = 6480 feats)
  recolectar_entrenar_automatico.py  captura 24 letras × 300 + entrena → data/entrenamiento_personalizado/<user>_<ts>/ (cabecera, etiqueta al inicio)
  recolectar_esp32.py           serial → data/esp32/ (ruta relativa al CWD)
  entrenar_estatico.py          lee data/estaticos/
  entrenar_dinamico.py          lee data/dinamicos/ (exige 6480 feats)
  entrenar_secuencias.py        lee data/dias/ (sin validar dimensión)
  predecir_en_tiempo_real.py    estático 1-2 manos + botones virtuales + Firebase
  predecir_secuencias.py        secuencias + TTS
  predecir_personalizado.py     estático 1 mano, modelos personalizados
  prediccion_esp32.py           guante → Firebase (busca modelos_guante/, que no existe)
  api/app.py                    Flask para el frontend
src/main.cpp                    firmware del guante (5 sensores flex)
client/                         React/Vite
```

### 2.2 Problemas estructurales

| # | Tipo | Hallazgo | Evidencia |
|---|---|---|---|
| A1 | [ERROR] | **Las rutas de datos no coinciden entre el recolector y el entrenador.** Lo que se captura no llega al entrenamiento sin moverlo a mano. | `recolectar_estatico.py:10` → `data/numeros`; `entrenar_estatico.py:32` → `data/estaticos`. `recolectar_dinamico.py:13` → `data/dias`; `entrenar_dinamico.py:39` → `data/dinamicos` |
| A2 | [ERROR] | Hay **tres formatos de CSV incompatibles**: sin cabecera con la etiqueta al final (estático y dinámico); con cabecera y la etiqueta al inicio (personalizado); y con la cabecera `x0..x20,y0..,z0..` cuando los datos están intercalados `x,y,z` por punto (la cabecera no describe los datos). | `recolectar_entrenar_automatico.py:63-68` frente a `:45` |
| A3 | [ERROR] | La sesión `KarlaBueso/` usa otra cabecera (`label,0..62`) y solo tiene 5 letras y 56 filas por letra. Es un formato legado mezclado con los datos válidos. | `AI/data/entrenamiento_personalizado/KarlaBueso/A.csv` |
| A4 | [MEJORA] | **Código duplicado.** La extracción de manos, torso y contexto está copiada en `recolectar_dinamico.py:67-149` y `predecir_secuencias.py:93-208`; `hand_to_vec` aparece en 6 archivos; `fit_to_expected` y `resolve_path` en 2; el bloque de gráficas y métricas está casi idéntico en 3 entrenadores. Basta con que una copia cambie para que el entrenamiento y la inferencia se desincronicen sin aviso. | — |
| A5 | [MEJORA] | `entrenar_dinamico.py` y `entrenar_secuencias.py` hacen lo mismo (RF sobre 6480 feats); la segunda no valida la dimensión. | — |
| A6 | [MEJORA] | Todos los scripts ejecutan su lógica a nivel de módulo (sin `main()`, salvo excepciones), así que no se pueden importar ni probar. | `entrenar_*.py` |
| A7 | [ERROR] | `prediccion_esp32.py` busca `modelos_guante/modelo_guante_*.pkl` generados por `entrenar_esp32.py`, **que no existe**. El pipeline del guante no puede entrenarse. | `prediccion_esp32.py:48-56` |
| A8 | [MEJORA] | Se mezclan español e inglés en nombres y mensajes (`CARPETA_DATOS` / `DATA_FOLDER`, `modelo` / `model`) y los artefactos siguen convenciones distintas (`model_ejemplo_*`, `dynamic_gestos_model_*`, `modelo_secuencias_*`). | — |
| A9 | [MEJORA] | Los modelos se guardan sin metadatos (versión de características, clases, normalización, versión de sklearn). Solo `entrenar_secuencias.py:149-159` guarda un JSON. Por eso la inferencia tiene que *adivinar* el formato (`predict_best_for_detected_hands`, con 3 ramas de compatibilidad). | `predecir_en_tiempo_real.py:224-313` |
| A10 | [ERROR] | `requirements.txt` está incompleto: faltan `imbalanced-learn` (importado en `recolectar_entrenar_automatico.py:15`), `flask`, `flask-cors`, `pyserial` y `colorama`. El README lista otras versiones (mediapipe 0.10.14 frente a 0.10.9). El README está en **UTF-16**: se ve roto en GitHub y en las herramientas. | — |
| A11 | [OPCIONAL] | `.gitignore` excluye `AI/data/**/*.csv` y `AI/modelos_personalizados`, pero esos archivos *sí* están versionados (se añadieron antes de la regla). El repositorio arrastra unos 100 k filas de CSV y `.pkl` de modelos (los pickles son binarios no auditables). Además hay un `AI/modelos.rar` sin seguimiento. | `git ls-files` |

**Veredicto de arquitectura:** para crecer necesita una reorganización *moderada*, no una reescritura. Basta un paquete con 4 módulos compartidos (características, datos, modelo y evaluación) y que los scripts actuales queden como entradas finas por línea de comandos. No se justifican capas ni patrones adicionales.

---

## 3. Auditoría del modelo actual y especificación de la red neuronal manual

### 3.1 Modelo actual (RandomForest): qué está bien y qué no

| Aspecto | Estado |
|---|---|
| Elección de RF como línea base | Correcta para tabular / 63 feats: es robusto y no necesita ajuste fino. **Conviene conservarlo como línea base** de comparación. |
| `stratify=y` en el split | Correcto. |
| Curvas en `entrenar_estatico.py` | Las "curvas de pérdida" frente a número de árboles **no son épocas**. Con `warm_start` se reentrenan los árboles nuevos, y la log-loss de entrenamiento de un RF profundo tiende a 0 por construcción (memoriza). Sirven como diagnóstico, no como curva de aprendizaje. |
| `log_loss` de entrenamiento | Engañosa por lo anterior. |
| Profundidad ilimitada + `min_samples_leaf=1` | Hace que el modelo memorice fotogramas casi idénticos. |
| `entrenar_estatico.py` hace 2 validaciones cruzadas completas adicionales (`cross_val_score` y `cross_val_predict`) | 10 entrenamientos extra de 400 árboles: es costoso y no aporta nada nuevo sobre la misma fuga de datos. |

### 3.2 Defectos de preprocesamiento (aplican a cualquier modelo, también a la futura red)

| # | Tipo | Hallazgo | Evidencia |
|---|---|---|---|
| M1 | [ERROR] | **Fuga de datos: el escalador se ajusta con TODO el dataset antes del split.** | `entrenar_estatico.py:142` → `:148`; `entrenar_dinamico.py:107`; `entrenar_secuencias.py:80`; `recolectar_entrenar_automatico.py:165` |
| M2 | [ERROR] | **SMOTE antes del split.** Las muestras sintéticas del conjunto de prueba se interpolan con muestras del de entrenamiento. Es una fuga directa. Además, las clases ya están balanceadas por diseño (300 por letra), así que SMOTE no aporta nada. | `recolectar_entrenar_automatico.py:169-172` → `:184` |
| M3 | [ERROR] | **La validación no es independiente.** Se capturan 300 fotogramas consecutivos por letra en unos 10 s, y el split aleatorio pone en entrenamiento y en prueba fotogramas casi idénticos. La métrica mide memorización, no generalización. Comprobado: 98,5 % con split aleatorio frente a 71,0 % con un usuario no visto (§8.1). | experimento |
| M4 | [ERROR] | **Coordenadas en crudo, sin normalización geométrica.** Los `x,y` están en fracción de imagen y `z` es relativa. El modelo aprende *dónde* está la mano en el encuadre y a qué distancia de la cámara. Al normalizar (restar la muñeca y dividir por la distancia muñeca→MCP medio), la validación leave-one-user-out pasa de 0,710 a **0,826**, y el peor usuario de 0,407 a 0,518 (§8.1). | `hand_to_vec` en todos los archivos |
| M5 | [ERROR] | **La API web predice con la imagen en espejo respecto al entrenamiento.** Los recolectores de escritorio aplican `cv2.flip(frame,1)`; `api/app.py` y `RealTime.tsx:49` no lo hacen. Con la misma partición de prueba, espejar las coordenadas baja la accuracy de 0,985 a **0,884** (§8.1); y MediaPipe además invierte la lateralidad `Left`/`Right`. | `recolectar_entrenar_automatico.py:82`; `api/app.py:191-193` |
| M6 | [MEJORA] | Padding de 63 → 126 con ceros (`entrenar_estatico.py:86-110`): el bloque de la mano derecha es constante en entrenamiento, así que RF no lo usa nunca y la combinación "dos manos" de la inferencia equivale a usar solo la izquierda. Funciona, pero cuesta el doble de memoria y genera confusión. Lo documenta el docstring de `predecir_en_tiempo_real.py:226-240`. | — |
| M7 | [ERROR] | `fit_to_expected` rellena o trunca en silencio cuando la dimensión no coincide (`predecir_secuencias.py:202-208`). Si se carga un modelo de otra versión, se predice basura sin dar error. En `predecir_en_tiempo_real.py` al menos avisa una vez. | — |
| M8 | [MEJORA] | Secuencias: un vector plano de 6480 features con RF tira a la basura la estructura temporal. Además, los frames sin mano o sin pose **no se añaden al buffer** (`recolectar_dinamico.py:213`), así que una "secuencia de 45" puede abarcar un tiempo real variable y no contiguo. | — |
| M9 | [MEJORA] | La confianza es `max(predict_proba)` de un RF, que no está calibrada. Un umbral de 0,30 con 24 clases es muy permisivo (`predecir_en_tiempo_real.py:46`). No existe una clase de rechazo ("sin seña" / transición). | — |

### 3.3 Especificación de la red neuronal manual (estado objetivo)

Se propone implementarla con **NumPy puro** (sin dependencias nuevas: NumPy ya está). Con NumPy, forward y backward son vectorizados y del orden de 10⁵ muestras × ~30 k parámetros, es decir, segundos por época en CPU. No hace falta PyTorch para este tamaño. Solo se justificaría para el modelo temporal (secuencias) si se adopta una recurrente o una convolución temporal, e incluso eso puede hacerse a mano con un MLP sobre ventanas (ver más abajo).

**Entrada (estático):** 63 features normalizados: restar la muñeca, dividir por ‖p9 − p0‖ y espejar a mano canónica si es izquierda. Opcionalmente se añaden ángulos entre falanges (15) y distancias entre puntas de dedos (10), que son invariantes a la rotación.

**Topología inicial:** `63 → 128 → 64 → K` (K = 24 letras + 1 clase "nada/transición").

| Componente | Especificación | Justificación |
|---|---|---|
| Activación oculta | ReLU (o LeakyReLU con α=0,01) | Gradiente estable y barato. |
| Inicialización | He: `W ~ N(0, 2/fan_in)`, `b = 0` | Mantiene la varianza de las activaciones con ReLU. |
| Salida | Softmax estable: `z − max(z)` antes de `exp` | Evita el overflow. |
| Pérdida | Entropía cruzada calculada con log-sum-exp; gradiente combinado softmax+CE: `∂L/∂z = (p − y_onehot)/B` | Es la forma numéricamente estable y la más barata. |
| Backprop | `dW = Aᵀ·dZ`, `db = Σ dZ`, `dA_prev = dZ·Wᵀ`, `dZ = dA ⊙ 1[Z>0]` | Estándar; **hay que verificarlo con gradient checking** (diferencias finitas, error relativo < 1e-6 en float64). |
| Optimizador | Adam (β1=0,9, β2=0,999, ε=1e-8) con lr 1e-3; SGD+momentum como alternativa | Adam converge sin ajuste fino. |
| Regularización | L2 (weight decay 1e-4) + dropout 0,2 en entrenamiento (escalado inverso) + parada temprana por pérdida de validación | Previene la memorización de fotogramas casi duplicados. |
| Lotes / épocas | mini-batch 128, barajado por época, máximo 100 épocas con paciencia de 10 | — |
| Normalización de entrada | Estandarización (media y desviación) **ajustada solo con train** y guardada junto a los pesos | Corrige M1. |
| Aumento de datos | Rotación en el plano ±15°, escala ±10 %, jitter gaussiano σ=0,01 y espejado izq./der. | Generalización entre usuarios. |
| Persistencia | `np.savez` con W, b, media, desviación, clases, versión de características y semilla. **Sin pickle.** | Seguro, portable y auditable. |
| Reproducibilidad | `np.random.default_rng(seed)` inyectado en la inicialización, el barajado y el dropout | — |
| Confianza | Softmax + calibración por temperatura en validación; umbral elegido sobre la curva de precisión frente a cobertura | Corrige M9. |

**Dinámico:** el primer paso es el mismo MLP sobre una ventana remuestreada a longitud fija (por ejemplo 16 frames, interpolando) con features normalizados y velocidades (Δ entre frames). Así se preserva el enfoque manual sin introducir recurrencia. Una RNN o GRU manual (BPTT) solo vale la pena si el MLP por ventana se queda corto según las métricas.

---

## 4. Auditoría de captura y entrenamiento

| # | Tipo | Hallazgo |
|---|---|---|
| D1 | [ERROR] | **Las muestras están fuertemente autocorrelacionadas.** `recolectar_entrenar_automatico.py` captura 300 frames seguidos sin pausa ni variación guiada. El de escritorio estático captura hasta 20 000 por letra con un `sleep` de 20 ms. La cantidad no aporta diversidad. |
| D2 | [ERROR] | **Ninguna separación por sesión ni por usuario**, aunque los datos ya están organizados por carpeta `<usuario>_<fecha>`. Es la estructura ideal para GroupKFold y no se aprovecha. |
| D3 | [MEJORA] | No se registra la etapa de transición: la captura empieza tras 1 s y graba frames mientras la mano se coloca. Tampoco hay clase "nada". |
| D4 | [ERROR] | `recolectar_estatico.py:50-51` crea un DataFrame y hace `to_csv(mode='a')` **por frame**: abre y cierra el archivo unas 30 veces por segundo. Además, si la letra ya existía, añade al final sin control de sesión (mezcla capturas). |
| D5 | [ERROR] | `recolectar_entrenar_automatico.py:104-110` cuenta varias manos como muestras de la misma letra (en la práctica `max_num_hands=1` lo mitiga). `recolectar_estatico.py:43` igual. |
| D6 | [ERROR] | `api/app.py`: `datos_temp` y `modelo_en_entrenamiento` son **globales del proceso**. Dos clientes o pestañas simultáneas mezclan muestras de letras y usuarios. `guardar_letra` sobrescribe el CSV (`to_csv` sin `mode='a'`) y no comprueba que `letra` coincida con la letra con la que se capturó. |
| D7 | [MEJORA] | No se valida la calidad de las muestras: confianza de handedness, puntos fuera de [0,1] o filas idénticas. El experimento no encontró duplicados exactos (0 % al redondear a 1e-3), pero sí alta similitud temporal. |
| D8 | [MEJORA] | La persistencia con `joblib` / pickle depende de la versión exacta de sklearn y ejecuta código arbitrario al cargar (§5). |
| D9 | [MEJORA] | Reproducibilidad: `random_state=42` en RF y split (bien), pero no se registran los datos usados (hash de archivos), ni las versiones, ni los hiperparámetros. |
| D10 | [MEJORA] | El modelo es por usuario (un modelo por sesión). Con 15 usuarios × unos 7 200 frames disponibles, un modelo global con aumento de datos más un ajuste fino por usuario sería más sólido. Es una decisión de producto; queda registrada aquí. |

**Veredicto:** con el mecanismo actual no se puede afirmar que el modelo sea confiable fuera de la persona y la sesión de captura. La cifra honesta disponible es **71 % para un usuario nuevo**, con un peor caso del **41 %**.

---

## 5. Rendimiento, calidad y confiabilidad

### 5.1 Seguridad (API Flask)
| # | Tipo | Hallazgo | Evidencia |
|---|---|---|---|
| S1 | [ERROR] | `app.run(host="0.0.0.0", debug=True)`: el debugger de Werkzeug queda expuesto en la red y permite **ejecutar código remoto** si se accede a la consola. | `api/app.py:252` |
| S2 | [ERROR] | **Path traversal + pickle.** `modelo` viene del cliente, se pasa a `os.path.join(MODELOS_DIR, modelo_nombre)` y luego a `joblib.load`. Cualquier `.pkl` accesible del disco se deserializa, y deserializar un pickle ejecuta código. `nombre_modelo` en `/definir_modelo` también permite crear directorios fuera de `DATA_DIR` (`../`). | `api/app.py:195-211`, `:62-69` |
| S3 | [ERROR] | CORS duplicado y abierto con `*` (el `CORS(app)` más el `after_request` añaden la cabecera dos veces; algunos navegadores rechazan cabeceras duplicadas). | `api/app.py:16-24` |
| S4 | [MEJORA] | Las respuestas de error devuelven `str(e)` al cliente (filtra rutas internas). |
| S5 | [MEJORA] | Credenciales: `AI/serviceAccountKey.json` existe en disco (ignorado por git). `prediccion_esp32.py:35` lo carga con una ruta relativa al CWD. El historial tiene commits titulados "Remove embedded GCP credentials". **No pude verificar el historial de git** (la búsqueda fue denegada en esta sesión): si alguna clave llegó a un commit, hay que **rotarla** aunque ya se haya borrado. |

### 5.2 Errores funcionales
| # | Tipo | Hallazgo | Evidencia |
|---|---|---|---|
| F1 | [ERROR] | `/entrenar_modelo_personalizado` ejecuta `AI/entrenamiento_total.py`, **que no existe**: siempre responde 404. Además, si existiera, no comprueba `returncode` (reportaría éxito ante un fallo) y bloquea el hilo de la petición. | `api/app.py:150-168` |
| F2 | [ERROR] | El frontend llama a `/usar_modelo/<archivo>`, que la API no define. | `client/src/pages/Index.tsx:111` |
| F3 | [ERROR] | `/predict_realtime` hace `joblib.load` del modelo y del escalador **en cada petición** (4 por segundo desde el frontend). Con un RF de 250 árboles, eso cuesta decenas o cientos de ms y mucha E/S por petición. | `api/app.py:211-212` |
| F4 | [ERROR] | Un único `mp.Hands(static_image_mode=False)` compartido entre hilos de Flask: no es thread-safe, y el modo tracking con frames de clientes distintos mezcla el estado de seguimiento. | `api/app.py:39-45` |
| F5 | [ERROR] | `predecir_secuencias.py:40,57,63`: `action="store_true", default=True` hace que `--require-pose`, `--reset-buffer-on-predict` y `--persist-display` **no se puedan desactivar**. | — |
| F6 | [ERROR] | `predecir_en_tiempo_real.py:639-640`: los botones virtuales se controlan con el índice de la **misma mano que hace las señas**. Una letra hecha cerca del borde derecho puede disparar ENVIAR o BACKSPACE (con 0,75 s de permanencia). |
| F7 | [MEJORA] | Confirmación de letra (`:678-687`): se acepta con **una sola predicción** ≥ 0,30 tras 1,5 s, sin votación temporal. No se pueden escribir letras dobles ("LL") sin retirar la mano, porque `ultima_letra_confirmada` solo se reinicia si no hay una predicción confiable durante más de 0,3 s. |
| F8 | [MEJORA] | `predecir_secuencias.py:325-327`: `if not ret: continue` sin pausa, que es un bucle activo al 100 % de CPU si se desconecta la cámara. |
| F9 | [MEJORA] | `FirebaseWorker.stop()` no hace `join` ni vacía la cola: la última frase enviada al salir se puede perder (hilo daemon). |
| F10 | [MEJORA] | `prediccion_esp32.py`: la regex `\d+` acepta líneas parciales; el historial se reescribe completo (`set` de 50 elementos) en cada letra; se envía a Firebase hasta 10 veces por segundo, porque el cooldown se combina con `or` cuando la letra cambia. |
| F11 | [MEJORA] | `main.cpp`: cada ciclo bloquea unos 150 ms en `delay(3)×10×5` más `delay(100)`, unos 4 Hz efectivos (el comentario dice "10 lecturas por segundo"). Aceptable, pero el modelo del guante no se puede entrenar (A7). |
| F12 | [MEJORA] | `RealTime.tsx:59`: `setConfianza(... .toFixed(1) as unknown as number)` guarda un string tipado como número. `setInterval(enviarFrame, 250)` no espera a la respuesta anterior, así que las peticiones se acumulan si la API tarda más de 250 ms (y por F3, la API es lenta). |

### 5.3 Rendimiento
- **Inferencia local:** MediaPipe Hands es el coste dominante. Hands + Pose en `predecir_secuencias.py` duplica el coste por frame. Un MLP de unos 17 k parámetros cuesta microsegundos; un RF de 400 árboles cuesta del orden de ms por llamada, y se llama con 1 a 3 candidatos por frame (`predict_best_for_detected_hands`). La red manual reduciría la latencia del clasificador en órdenes de magnitud y el tamaño del modelo de MB a unos 70 KB.
- **Tamaño de los modelos:** los `.pkl` de RF sin límite de profundidad ocupan MB. Los modelos personalizados versionados suman miles de "líneas" binarias.
- **Entrenamiento:** `entrenar_estatico.py` entrena 8 RF de forma incremental más 5 de CV más 5 de OOF. Se puede reducir a un único protocolo de evaluación.
- **E/S de captura:** D4 (una escritura en disco por frame).

### 5.4 Calidad general
- **Pruebas:** no existe ninguna (ni unitarias ni de integración).
- **Logging:** solo `print` con emojis (difícil de filtrar). No hay niveles ni archivo.
- **Excepciones:** amplios `except Exception` que imprimen y continúan (`prediccion_esp32.py:115`, bucles principales). Ocultan fallos repetidos.
- **Validación de entradas:** la API no valida tamaño, formato ni `split(",")[1]` del base64 (da IndexError si llega sin prefijo `data:`).

---

## 6. Matriz de fortalezas y debilidades

| Conservar ✅ | Corregir 🔧 | Reemplazar / eliminar ♻️ |
|---|---|---|
| MediaPipe como extractor (estable y rápido) | Fuga de datos: escalador y SMOTE antes del split (M1, M2) | RF como modelo de producción → MLP manual (RF queda como línea base) |
| Organización de datos por `<usuario>_<fecha>` (permite GroupKFold) | Validación por usuario o sesión (M3, D2) | `entrenar_secuencias.py` (duplica `entrenar_dinamico.py`) |
| Extracción de 2 manos ordenadas por handedness + contexto torso normalizado por ancho de hombros (`recolectar_dinamico.py:143-149`): buen diseño | Normalización geométrica de la mano (M4) | SMOTE (innecesario con clases balanceadas) |
| `FirebaseWorker` y TTS en hilos con cola (no bloquean la UI) | Espejo en la API (M5) | Persistencia con pickle → `.npz` + JSON de metadatos |
| Interacción con botones virtuales por permanencia + cooldown | Rutas recolector→entrenador (A1) | `fit_to_expected` silencioso (M7) → error explícito |
| `predict_proba` en lote sobre candidatos (una sola llamada) | Seguridad de la API (S1–S3) | Padding 63→126 cuando el modelo es de 1 mano (M6) |
| Firebase solo al enviar la frase (no en cada letra) | Endpoints rotos (F1, F2), carga por petición (F3) | — |
| Métricas por clase, matriz normalizada y OOF ya implementadas (reutilizables) | Flags no desactivables (F5), conflicto de botones (F6) | — |
| `stratify`, `random_state` y timestamps en artefactos | `requirements.txt` y README (A10) | — |
| Firmware: solo ADC1 (compatible con Wi-Fi), promediado de 10 lecturas | — | — |

---

## 7. Matriz de problemas y prioridades

Cada tarea incluye: problema · componente · justificación · cambio · beneficio · dependencias · criterio de aceptación.

### P0 — Crítica

| ID | Problema / componente | Justificación | Cambio propuesto | Beneficio | Depende de | Criterio verificable |
|---|---|---|---|---|---|---|
| P0-1 | Métricas inválidas por fuga (M1, M2, M3) · todos los `entrenar_*.py` | Sin una medición válida no se puede decidir nada más | Módulo `evaluacion.py`: split **por usuario** (GroupKFold / leave-one-user-out); escalador dentro de un `Pipeline` ajustado solo con train; eliminar SMOTE | Línea base honesta | — | Un script reproduce 0,710 ± tol. de LOUO con RF crudo y lo guarda en JSON |
| P0-2 | Espejo en la API (M5) · `api/app.py`, `RealTime.tsx` | −10 pts de accuracy medidos | Un único `extraer_features(frame, mirrored=…)` compartido; la API aplica el mismo `flip` que la captura (o el cliente envía un flag) | Paridad entre entrenamiento e inferencia | P1-1 recomendable | Test: el mismo frame da el mismo vector en escritorio y en la API |
| P0-3 | Debug y RCE en la API (S1, S2) · `api/app.py` | Ejecución remota de código | `debug=False`, `host=127.0.0.1` por defecto; nombres de modelo validados con lista blanca (`os.listdir`) y `basename`; regex `^[\w-]+$` para `nombre_modelo` | Cierra la ejecución remota | — | Un test con `../` devuelve 400; `debug` desactivado |
| P0-4 | Rotación de credenciales (S5) | Posible fuga histórica | Revisar el historial (`git log -S private_key`) y, si hay coincidencias, rotar la clave en GCP | — | — | La clave antigua aparece revocada en la consola de GCP |
| P0-5 | Pipelines desconectados (A1, A7, F1, F2) | El flujo documentado no funciona | Constantes de rutas en `config.py`; implementar o eliminar `entrenamiento_total.py`, `/usar_modelo` y `entrenar_esp32.py` | Flujo de punta a punta operativo | — | captura → entrenamiento → predicción ejecutado sin mover archivos a mano |

### P1 — Alta

| ID | Problema / componente | Cambio | Depende de | Criterio |
|---|---|---|---|---|
| P1-1 | Duplicación de features (A4) | Paquete `AI/core/features.py` (mano, dos manos, torso, contexto, normalización) importado por recolectores, predictores y API | — | `grep hand_to_vec` = 1 definición; tests unitarios de forma y valores |
| P1-2 | Normalización geométrica (M4) | `normalize_hand()`: restar muñeca, escalar por ‖p9−p0‖, canonizar mano izquierda | P1-1, P0-1 | LOUO normalizado ≥ LOUO crudo en el protocolo de P0-1 (medido hoy: 0,826 frente a 0,710) |
| P1-3 | **Red neuronal manual** (§3.3) · nuevo `AI/core/nn.py` | MLP NumPy: He, ReLU, softmax+CE estable, Adam, L2, dropout, parada temprana, `.npz` | P0-1, P1-2 | Gradient check con error relativo < 1e-6; convergencia en un subconjunto pequeño (overfit de 100 muestras → 100 %); comparación LOUO frente a RF en el mismo protocolo |
| P1-4 | Formato de datos unificado (A2, A3) | Un esquema: cabecera fija, `label` + `session` + `ts` + 63 feats; script de migración de los CSV existentes; poner en cuarentena `KarlaBueso/` | P1-1 | El cargador rechaza filas fuera de esquema con un mensaje claro |
| P1-5 | Artefactos con metadatos (A9, M7, D8) | Guardar `{pesos.npz, meta.json}` (clases, versión de features, normalización, métricas, hash de datos); la inferencia valida y **falla** si no coincide | P1-3 | Cargar un modelo con otra versión de features da un error explícito |
| P1-6 | API: carga por petición e hilos (F3, F4, D6) | Caché de modelos en memoria (dict + lock); `static_image_mode=True` o un `Hands` por petición; estado de sesión por id de cliente | P0-3 | p95 de `/predict_realtime` medido antes y después |
| P1-7 | Estabilidad temporal en tiempo real (F7, M9) | Votación por mayoría en una ventana de N frames + umbral calibrado + clase "nada" | P1-3 | Letras espurias por minuto (métrica de §8) reducidas respecto a la línea base |

### P2 — Media
| ID | Cambio | Criterio |
|---|---|---|
| P2-1 | Flags `BooleanOptionalAction` en `predecir_secuencias.py` (F5) | `--no-require-pose` funciona |
| P2-2 | Botones virtuales: exigir 2 manos o un gesto dedicado, o una zona fuera del área de señas (F6) | 0 disparos accidentales en un guion de prueba de 5 min |
| P2-3 | Captura: escritura bufferizada (D4), pausas y variación guiada (rotación o distancia) y descarte del primer segundo (D1, D3) | ≤ 1 escritura por segundo; la sesión registra metadatos |
| P2-4 | `requirements.txt` completo y fijado; README en UTF-8 y actualizado (A10) | `pip install -r` en un venv limpio ejecuta todos los scripts |
| P2-5 | Logging con `logging` (niveles y archivo); quitar `except Exception` mudos | Los errores repetidos quedan registrados con traza |
| P2-6 | Tests pytest: features, normalización, gradient check, forward/backward, cargador de datos, API (cliente Flask de prueba) | CI local `pytest` en verde |
| P2-7 | Unificar entrenadores estático, dinámico y secuencias en un `entrenar.py --tipo` y eliminar `entrenar_secuencias.py` (A5) | Un solo punto de entrada |
| P2-8 | Bucle de cámara sin busy-loop (F8); `FirebaseWorker.stop()` con `join` y vaciado de cola (F9) | Al cerrar se envía la última frase |

### P3 — Baja
- Modelo dinámico con el MLP por ventana remuestreada y Δ (M8); RNN manual solo si las métricas lo justifican.
- Calibración por temperatura y curva de precisión frente a cobertura.
- Firmware: lecturas sin `delay` bloqueante (`millis`) y calibración min/max por usuario; normalizar las lecturas del guante.
- Sacar los datos y modelos del repositorio (Git LFS o almacenamiento externo) y respetar el `.gitignore` (A11).
- Unificar el idioma de los identificadores.
- Frontend: `AbortController` o esperar la respuesta antes del siguiente frame (F12); tipar `confianza` como número.

---

## 8. Estrategia de validación y métricas

### 8.1 Línea base medida (no estimada)

Experimento de solo lectura (`baseline.py`, en el scratchpad de la sesión) sobre `AI/data/entrenamiento_personalizado/*_2025*`: **97 100 muestras, 15 usuarios, 24 clases, 63 features**. Modelo RF (250 árboles con split aleatorio; 150 en LOUO), `random_state=42`.

| Protocolo | Features crudos | Normalizados (muñeca + escala) |
|---|---|---|
| Split aleatorio 80/20 (el que usa el código hoy) | **0,985** | 0,987 |
| Leave-one-user-out, media | **0,710** | **0,826** |
| LOUO, peor usuario | 0,407 | 0,518 |
| LOUO, mejor usuario | 0,914 | 0,959 |
| Mismo test con la imagen espejada (lo que recibe la API web) | 0,884 | — |

Conclusiones: (1) el split aleatorio sobreestima en unos 27 puntos; (2) la normalización geométrica aporta unos 12 puntos en generalización sin cambiar de modelo; (3) la diferencia de espejo cuesta unos 10 puntos incluso dentro de la distribución.

### 8.2 Métricas por registrar en cada versión
- **Clasificación (protocolo LOUO, siempre el mismo):** accuracy, macro-F1, precisión, recall y F1 por clase, matriz de confusión normalizada y peor usuario.
- **Entrenamiento de la red:** pérdida y accuracy de entrenamiento y validación por época (aquí sí son curvas de aprendizaje reales), época de parada y tiempo total.
- **Inferencia:** latencia del clasificador (p50 / p95 sobre 1 000 llamadas), latencia de punta a punta por frame (captura → MediaPipe → predicción), FPS sostenido y RSS de memoria del proceso.
- **Tamaño del modelo** en disco.
- **Tiempo real:** letras espurias por minuto con la mano en reposo o en transición; latencia de confirmación (segundos desde que se forma la seña hasta que se confirma); tasa de error de caracteres (CER) sobre frases guion grabadas.
- **Calibración:** ECE (error de calibración esperado) y curva de precisión frente a cobertura según el umbral.

### 8.3 Metodología de comparación
1. Congelar el dataset: lista de archivos + hash SHA-256 en `meta.json`.
2. Mismo protocolo LOUO y mismas semillas (fijar 3 semillas y reportar media ± desviación).
3. Cambiar **una sola variable por experimento**: features → normalización → modelo → aumento de datos → umbral.
4. Para tiempo real: grabar 3–5 videos guion (también de usuarios no vistos) y reproducirlos desde archivo en lugar de la cámara, para que las comparaciones sean deterministas.
5. No fijar objetivos numéricos hasta tener la línea base del punto 1 con el protocolo definitivo. Los valores de §8.1 son la referencia inicial.

### 8.4 Plan de pruebas por modificación
| Cambio | Prueba |
|---|---|
| features / normalización | unitarias: forma (63,), invariancia a la traslación y la escala (resultado igual ± 1e-6), espejo izquierda→derecha |
| red manual | gradient check; pérdida inicial ≈ ln K; overfit de un mini-lote; determinismo con semilla; guardar → cargar → mismas salidas |
| cargador de datos | rechaza un esquema erróneo; no mezcla usuarios entre folds |
| API | rechaza el path traversal; 400 si falta la imagen; la caché carga el modelo 1 sola vez |
| tiempo real | reproducción de video guion → CER y letras espurias por minuto frente a la línea base |

---

## 9. Hoja de ruta (bloques por dependencia)

```
Bloque 0  Seguridad y medición        P0-3, P0-4, P0-1
             │  (no tocar modelos hasta tener una métrica válida)
Bloque 1  Base compartida             P1-1 (features), P1-4 (formato), P0-5 (rutas/endpoints), P2-4 (deps)
             │
Bloque 2  Paridad entrenamiento/inferencia  P0-2 (espejo), P1-2 (normalización)  → re-medir con el protocolo del Bloque 0
             │
Bloque 3  Red neuronal manual          P1-3, P1-5 (artefactos .npz + meta) + tests P2-6 de la red
             │  comparar MLP frente a RF en LOUO; RF se conserva como línea base
Bloque 4  Tiempo real                  P1-6 (API), P1-7 (votación/umbral), P2-1, P2-2, P2-8
             │
Bloque 5  Calidad y extras             P2-3, P2-5, P2-7, P3-*
```

Regla: cada bloque termina con la re-ejecución de la suite de métricas de §8 y no empieza el siguiente si alguna métrica empeora respecto al bloque anterior.

---

## 10. Estado objetivo

```
AI/
  core/
    config.py        rutas, constantes, versión de features
    features.py      extracción + normalización (única fuente de verdad)
    datos.py         esquema CSV, cargador, validación, grupos por usuario
    nn.py            MLP NumPy: capas, activaciones, pérdida, Adam, regularización, save/load .npz
    evaluacion.py    LOUO, métricas, matrices, informes JSON + PNG
  recolectar.py      --tipo estatico|dinamico (usa core.features)
  entrenar.py        --tipo ... --modelo mlp|rf  → modelos/<nombre>/{pesos.npz, meta.json, metricas.json}
  predecir.py        --tipo ... (votación temporal, umbral calibrado, Firebase/TTS opcionales)
  api/app.py         usa core.*, caché de modelos, sin debug, entradas validadas
tests/               pytest: features, nn (gradient check), datos, api
```

- Un único extractor y normalizador compartido por captura, entrenamiento, escritorio y API, lo que elimina por construcción las desincronizaciones (M5, M7).
- Red neuronal **manual** en NumPy, verificada matemáticamente (gradient check) y evaluada contra RF con un protocolo por usuario.
- Modelos sin pickle, autodescriptivos y versionados con las métricas con que se validaron.
- La API es segura en local y no recarga modelos por petición.
- La UI en tiempo real confirma letras por consenso temporal, con un umbral calibrado y una clase de rechazo.
- Todas las afirmaciones de precisión se respaldan con un informe reproducible.
