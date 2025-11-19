# 👁️🔍 Age Prediction from Facial Images — Computer Vision Model (Sprint 17)
<p align="center"> <img src="https://img.shields.io/badge/Status-Completed-brightgreen" /> <img src="https://img.shields.io/badge/DeepLearning-CNN-blue" /> <img src="https://img.shields.io/badge/Transfer%20Learning-ResNet50-purple" /> <img src="https://img.shields.io/badge/TensorFlow-Keras-orange" /> <img src="https://img.shields.io/badge/GPU-Accelerated-teal" /> </p>

## 📌 Descripción del Proyecto

La cadena de supermercados Good Seed desea implementar un sistema automatizado para verificar la edad de clientes que intentan comprar alcohol, cumpliendo así con las regulaciones legales.

Dado que las tiendas cuentan con cámaras en el área de cajas, se plantea utilizar visión artificial para estimar la edad de una persona a partir de su rostro.

El objetivo del proyecto es:

✔️ Entrenar un modelo profundo capaz de predecir la edad real de una persona usando una fotografía.

✔️ Evaluar su desempeño utilizando una plataforma con aceleración GPU.

✔️ Integrar todo el análisis, entrenamiento y conclusiones dentro de un Jupyter Notebook final.

📄 El dataset incluye:

- 7,591 fotografías de rostros (distintos ángulos, iluminación, calidad).
- Archivo labels.csv con columnas:
  - file_name
  - real_age

Este proyecto simula un caso real de <p><b> MLOps + Computer Vision </b></p> aplicado al retail.

## 🎯 Objetivo del Modelo

Desarrollar una red neuronal convolucional basada en transfer learning para predecir la edad de una persona, minimizando el error MAE (Mean Absolute Error) y logrando un rendimiento útil en producción.

## 📂 Datos

El dataset se compone de:

- /datasets/faces/final_files/ → 7,600 imágenes de rostros
- /datasets/faces/labels.csv → archivo con edades reales

Características identificadas en el EDA:

- Edades entre 1 y 100 años
- Distribución sesgada hacia adultos jóvenes (entre 20 y 40 años)
- Imágenes con:
  - distancias al rostro variables
  - calidad heterogénea
  - diferencias de iluminación
  - rotaciones
  - imágenes en B/W
  - fondos diferentes

Esto representa un dataset del mundo real, ideal para probar la robustez del modelo.

## 🧠 Enfoque de la Solución
### 1️⃣ Carga y Preprocesamiento

Para manejar las 7,591 imágenes eficientemente se utilizó:

```
ImageDataGenerator(rescale=1./255)
```

Con un flujo de datos desde disco:

- train_gen_flow
- test_gen_flow

Dimensiones de entrada: 224 × 224 × 3

### 2️⃣ Análisis Exploratorio (EDA)

Se revisaron:

- Distribución de edades
- Estadísticas descriptivas
- Ejemplos visuales de imágenes
- Variabilidad en iluminación, tamaño de rostro y calidad

Conclusiones del EDA:

- El dataset es altamente heterogéneo, lo cual aumenta la complejidad del modelo.
- Muchas imágenes muestran rostros pequeños o con ángulos complicados.
- La mayoría de las edades se concentran entre 20 y 40.

### 3️⃣ Modelado (Transfer Learning con ResNet50)

Modelo utilizado:

```
backbone = ResNet50(
    input_shape=input_shape,
    weights='imagenet',
    include_top=False
)
```

Capas añadidas:

- GlobalAveragePooling2D()
- Dense(1, activation='relu')

Función de pérdida:

```
loss='mse'
```

Optimizador probado:

- Adam con learning rates: 0.01, 0.001, 0.0001

Dataset dividido con validation_split = 0.25.

### 4️⃣ Entrenamiento en Plataforma GPU

Se generó un script run_model_on_gpu.py que incluye:

- Inicialización
- Generadores de datos
- Creación del modelo
- Entrenamiento vía `model.fit()`

Esto permitió comparar el rendimiento real del modelo bajo distintos parámetros.

📊 Resultados del Modelo

Se entrenaron tres versiones del modelo variando el learning rate:

| Learning Rate | Mejor MAE en validación         |
| ------------- | ------------------------------- |
| **0.01**      | ~12–21 años (inestable)         |
| **0.001**     | ~8.27–13.75 años                |
| **0.0001**    | **5.86 años (mejor resultado)** |


➡️ Los modelos con LR alto fueron muy inestables.

➡️ El modelo final mejora drásticamente la precisión.

<p><b> ⭐ Mejor resultado obtenido </b></p>

```
learning_rate = 0.0001
epochs = 13
Validación MAE ≈ 5.86 años
```

Este rendimiento es consistente y adecuado para un primer sistema de verificación de edad automatizado.

🧾 Conclusiones

- El modelo basado en ResNet50 + Fine Tuning sencillo logra predecir la edad con MAE ≈ 5.8 años.
- Esto es suficientemente bueno para el objetivo del negocio:
    ✔️ distinguir menores de adultos
    ✔️ apoyar sistemas automáticos en puntos de venta
- Los mejores resultados se obtuvieron usando una tasa de aprendizaje baja (0.0001).
- El EDA mostró que el dataset es complejo y altamente variable, lo cual refuerza la necesidad de usar transfer learning.
- El pipeline final puede integrarse en una aplicación real con relativa facilidad.

Este proyecto demuestra habilidades en:

- Visión artificial
- Manejo de grandes volúmenes de imágenes
- Entrenamiento en GPU
- Deep learning con ResNet
- Uso de generadores de datos
- Análisis visual y estadístico















