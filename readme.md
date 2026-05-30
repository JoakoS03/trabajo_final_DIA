# 🏗️ Detección y Conteo de Pallets de Cemento con Faster R-CNN

Este proyecto implementa un sistema avanzado de visión artificial basado en **Deep Learning** para automatizar el proceso de localización, delimitación y conteo de **pallets de cemento** en depósitos industriales. Se basa en una arquitectura de detección de objetos adaptada mediante Transfer Learning, con controles exhaustivos de validación de datos.

El flujo de trabajo principal está codificado en el notebook [Copia_de_Trabajo_DIA_v4.ipynb](file:///C:/Users/joaqu/OneDrive/Documentos/repos-para-readme/trabajo_final_DIA/Copia_de_Trabajo_DIA_v4.ipynb).

---

## 🚀 Tecnologías y Frameworks
El sistema está construido sobre las siguientes tecnologías líderes en Inteligencia Artificial y Procesamiento de Imágenes:

*   **Lenguaje de Programación:** Python (v3)
*   **Framework Core de Deep Learning:** PyTorch & Torchvision
*   **Manipulación de Imágenes:** PIL (Pillow) y OpenCV
*   **Análisis Numérico:** NumPy & Matplotlib (para métricas e histogramas)
*   **Seguimiento:** TQDM (barras de progreso interactivas)
*   **Hardware Acelerador:** Google Colab / GPU local (arquitectura CUDA)

---

## 📈 Arquitectura del Pipeline y Flujo de Datos

El siguiente diagrama detalla cómo fluyen los datos desde la ingesta del dataset en formato YOLO hasta la inferencia final y el conteo de pallets en el depósito:

```mermaid
flowchart TD
    A[Dataset en formato YOLO] -->|Imágenes + Labels txt| B[YOLODataset Class]
    B -->|Desnormalización de Bounding Boxes| C[Verificación de Consistencia]
    C -->|Clamping de límites & Corrección| D[DataLoaders Train & Valid]
    D -->|Lotes Collate-Filtered| E[Faster R-CNN ResNet-50 FPN]
    E -->|Fine-Tuning con SGD Optimizer| F[Guardado de Modelo]
    E -->|Inferencia / Evaluación| G[Cálculo de Métricas IoU >= 0.5]
    G -->|Resultados| H[Precisión, Recall, F1-Score]
    E -->|Prueba Visual| I[Visualizador de Conteo de Pallets]
```

---

## 📂 Estructura de Datos (Dataset YOLO)

El modelo requiere una estructura típica de YOLOv5/v8 para los conjuntos de entrenamiento y validación:

```
dataset/
├── train/
│   ├── images/
│   │   ├── IMG-20251028-WA0021.jpg
│   │   └── ...
│   └── labels/
│       ├── IMG-20251028-WA0021.txt
│       └── ...
└── valid/
    ├── images/
    │   └── ...
    └── labels/
        └── ...
```

Cada archivo `.txt` de etiquetas contiene registros en formato normalizado:
`<class_id> <x_centro> <y_centro> <ancho> <alto>`

---

## 🛠️ Aspectos Clave de la Implementación

### 1. Clase Custom para Dataset: [YOLODataset](file:///C:/Users/joaqu/OneDrive/Documentos/repos-para-readme/trabajo_final_DIA/Copia_de_Trabajo_DIA_v4.ipynb)
Faster R-CNN requiere coordenadas absolutas de píxeles en formato `[xmin, ymin, xmax, ymax]`, mientras que YOLO proporciona coordenadas normalizadas `[x_center, y_center, width, height]` (de 0 a 1). La clase [YOLODataset](file:///C:/Users/joaqu/OneDrive/Documentos/repos-para-readme/trabajo_final_DIA/Copia_de_Trabajo_DIA_v4.ipynb) realiza de forma transparente:
*   La búsqueda flexible de anotaciones ignorando mayúsculas/minúsculas.
*   La conversión matemática a formato absolute-pixel.
*   El escalado proporcional de las cajas delimitadoras ante redimensionamiento de imágenes.

### 2. Control de Calidad de Datos: [verificar_dataset](file:///C:/Users/joaqu/OneDrive/Documentos/repos-para-readme/trabajo_final_DIA/Copia_de_Trabajo_DIA_v4.ipynb)
Antes de entrenar, la función de utilidad [verificar_dataset](file:///C:/Users/joaqu/OneDrive/Documentos/repos-para-readme/trabajo_final_DIA/Copia_de_Trabajo_DIA_v4.ipynb) recorre las muestras buscando y reparando las siguientes anomalías:
*   **Coordenadas Fuera de Rango:** Ajusta automáticamente los límites aplicando un clamp:
    ```python
    boxes[:, 0::2].clamp_(0, w) # Clamping de X
    boxes[:, 1::2].clamp_(0, h) # Clamping de Y
    ```
*   **Cajas Invertidas o Vacías:** Detecta si `xmax <= xmin` o `ymax <= ymin`.
*   **Imágenes sin Etiquetas:** Filtra automáticamente imágenes corruptas o sin bounding boxes válidos mediante una función `collate_fn` personalizada en el cargador de datos.

### 3. Configuración del Modelo
*   **Backbone:** ResNet-50 pre-entrenado combinado con FPN (Feature Pyramid Network).
*   **Head de Clasificación:** Modificado dinámicamente mediante `FastRCNNPredictor` para adaptarlo a $2$ clases (Fondo + Pallet de Cemento).
*   **Hiperparámetros de Entrenamiento:**
    *   **Optimizador:** SGD (Stochastic Gradient Descent) con un `learning rate (lr)` de `0.001`, `momentum = 0.9` y un `weight_decay = 0.0005`.
    *   **Control de Gradientes:** Se utiliza `torch.nn.utils.clip_grad_norm_` con un límite (`max_norm`) de `5.0` para estabilizar el entrenamiento y prevenir la explosión de gradientes.
    *   **Filtrado de Anomalías:** Omisión dinámica de batches que generen pérdidas nulas o `NaN`.

### 4. Evaluación de Rendimiento: [box_iou](file:///C:/Users/joaqu/OneDrive/Documentos/repos-para-readme/trabajo_final_DIA/Copia_de_Trabajo_DIA_v4.ipynb)
Para la evaluación de aciertos se calcula matricialmente la **Intersección sobre Unión (IoU)** de cada predicción contra los ground truths de la imagen.
*   **Umbral IoU:** `0.5`
*   **Métricas Evaluadas:**
    *   **Precisión (Precision):** Proporción de pallets correctamente identificados sobre el total de detecciones.
    *   **Exhaustividad (Recall):** Proporción de pallets reales detectados por el modelo.
    *   **F1-Score:** Media armónica que equilibra la precisión y la exhaustividad del clasificador.

---

## 🏃 Entrenando e Infiriendo con el Modelo

### Paso 1: Configurar el Dataset
Asegúrate de montar el volumen del dataset de Google Drive o ubicar la ruta de forma local en el script.

### Paso 2: Entrenar el Modelo
Ejecuta las celdas del bloque de entrenamiento en [Copia_de_Trabajo_DIA_v4.ipynb](file:///C:/Users/joaqu/OneDrive/Documentos/repos-para-readme/trabajo_final_DIA/Copia_de_Trabajo_DIA_v4.ipynb). Al finalizar las 10 épocas, el archivo de pesos finales se guardará automáticamente como `fasterrcnn_model-07-11.pth`.

### Paso 3: Evaluar las Métricas de Rendimiento
La celda de validación calculará la matriz IoU e imprimirá un gráfico de barras interactivo con los valores promedio de Precisión, Recall y F1-Score.

### Paso 4: Ejecutar Inferencia de Prueba y Conteo
Para contar pallets en una imagen externa, ejecuta el fragmento de inferencia especificando la ruta y el umbral de confianza (`CONF_THRESHOLD = 0.8` recomendado):

```python
# Carga de la imagen y forward pass
img = Image.open(IMAGE_PATH).convert("RGB")
img_tensor = transform(img).to(device)

with torch.no_grad():
    prediction = model([img_tensor])

# Conteo y delimitación
cant_pallets = sum(1 for score in prediction[0]['scores'] if score > CONF_THRESHOLD)
print("Cantidad de pallets detectados:", cant_pallets)
```

Las predicciones que superen el umbral se graficarán delineadas con un cuadro verde brillante (`lime`) junto con su score de confianza correspondiente.

---

*Nota: Para más detalles técnicos o modificaciones del código, por favor abre y consulta el notebook principal [Copia_de_Trabajo_DIA_v4.ipynb](file:///C:/Users/joaqu/OneDrive/Documentos/repos-para-readme/trabajo_final_DIA/Copia_de_Trabajo_DIA_v4.ipynb).*
