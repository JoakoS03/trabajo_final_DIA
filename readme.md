# Documentación del Proyecto: Detección de Pallets de Cemento

Este documento detalla el desarrollo y funcionamiento del sistema de visión artificial basado en Deep Learning para la identificación y conteo de pallets de cemento en imágenes.

## 1. Descripción General
El proyecto utiliza una arquitectura de red neuronal convolucional **Faster R-CNN** con un backbone **ResNet-50** y **FPN** (Feature Pyramid Network) para realizar tareas de detección de objetos. El objetivo principal es localizar pallets en un entorno de depósito y automatizar su conteo.

## 2. Tecnologías Utilizadas
- **Lenguaje:** Python
- **Framework de Deep Learning:** PyTorch & Torchvision
- **Procesamiento de Imágenes:** PIL (Pillow), OpenCV
- **Análisis de Datos:** Numpy, Matplotlib
- **Entorno:** Jupyter Notebook / Google Colab (Uso de GPU T4)

## 3. Estructura del Dataset
El modelo procesa imágenes y etiquetas en formato **YOLO** (.txt). La clase `YOLODataset` se encarga de:
- Leer las coordenadas normalizadas `[class, x_center, y_center, width, height]`.
- Convertirlas al formato `[xmin, ymin, xmax, ymax]` requerido por PyTorch.
- Reescalar las cajas delimitadoras según el tamaño de entrada de la imagen (640x640 px).

## 4. Configuración del Modelo
Se aplicó **Transfer Learning** partiendo de un modelo pre-entrenado en el dataset COCO.
- **Clases:** 2 (Fondo + Pallet).
- **Optimizador:** SGD (Stochastic Gradient Descent) con momentum 0.9.
- **Scheduler:** Reducción de la tasa de aprendizaje cada 3 épocas para mejorar la convergencia.

## 5. Entrenamiento y Resultados
El entrenamiento se realizó durante 10 épocas.
- **Pérdida Inicial:** ~22.20
- **Pérdida Final:** ~3.22
- **Métricas de Evaluación:** Se calculó la precisión, el recall y el F1-Score basándose en un IoU (Intersection over Union) de 0.5.

## 6. Instrucciones de Inferencia
Para utilizar el modelo entrenado:
1. Cargar el estado del modelo (`model.load_state_dict`).
2. Pasar la imagen por las transformaciones de `ToTensor`.
3. Ejecutar `model.eval()` y realizar el forward pass.
4. Filtrar los resultados por un **Score Threshold** (recomendado > 0.8) para evitar falsos positivos.

---
**Nota:** El código fuente completo se encuentra en el archivo `Copia_de_Trabajo_DIA_v4.ipynb`.
