# Caja autónoma de supermercado con YOLO

Trabajo práctico 4 de **Tecnología Digital VI: Inteligencia Artificial** (Universidad Torcuato Di Tella, 2do semestre 2026).

Una cámara cenital mira la cinta de una caja autónoma y tiene que reconocer qué productos pasan para cobrarlos sola. Partimos de un YOLO11s preentrenado en COCO, que no conoce ninguno de nuestros productos, y lo adaptamos con transfer learning usando un dataset propio.

<p align="center"><img src="docs/img/tracking.gif" width="260" alt="Tracking de productos con ByteTrack"></p>

## Resultados en una línea

En test (escenas que el modelo nunca vio), el modelo final llega a **mAP@0.5 = 0.963** y **mAP@0.5:0.95 = 0.652**. Cobra bien **36 de 38 productos**, y 6 de cada 10 tickets salen exactos. El YOLO de COCO sin entrenar encontraba el 34% de los productos y no reconocía la marca de ninguno.

## Dataset

- **63 imágenes, 187 bounding boxes y 7 clases:** Yerba, Axe, Colgate, Maní, Botella, Cartas y Barrita.
- 48 fotos cenitales tomadas con el celular sobre una mesa, y 15 frames sacados de dos videos con los productos en movimiento.
- Incluye productos rotados, paquetes arrugados, productos cortados por el borde y oclusiones parciales.
- Anotado en Ultralytics Platform: [tp4 super (copia)](https://platform.ultralytics.com/ian-van-leeuwen/datasets/tp4-supercopia).
- El split final, en formato YOLO, está en [`dataset/yolo`](dataset/yolo): 37 imágenes de train, 10 de val y 10 de test.

### Split sin data leakage

Todas las fotos se sacaron en menos de un minuto, sobre la misma mesa, y muchas son ráfagas casi idénticas. Con un primer split por segundo de captura, cada imagen de test tenía una "gemela" en train (similitud coseno entre 0.96 y 0.99), y el test daba resultados inflados: mAP@0.5:0.95 = 0.785 y 100% de tickets exactos.

Por eso agrupamos las imágenes por **escena visual**: las imágenes con similitud ≥ 0.97, o de la misma captura o video, van siempre juntas al mismo split. Además dejamos un video entero afuera del dataset para evaluar el tracking.

<p align="center"><img src="docs/img/leakage.jpg" width="640" alt="Imágenes de test junto a su vecina más parecida en train"></p>

## Qué hicimos

1. **Línea de base (zero-shot).** YOLO11s de COCO sin entrenar. Solo la botella tiene equivalente en COCO ("bottle"). Al resto le asigna clases genéricas o absurdas: los paquetes como "book", la barrita como "kite". Las cartas y la pasta dental ni las detecta.
2. **Feature Extraction.** Congelamos el backbone (capas 0 a 10, `freeze=11`) y entrenamos solo el neck y la cabeza: el 42% de los parámetros, con learning rate 1e-3.
3. **Full Fine-Tuning.** Entrenamos la red completa con un learning rate 10 veces menor (1e-4), para adaptar los filtros a los logos sin borrar lo aprendido en COCO.
4. **Evaluación en test.** Métricas espaciales (precision, recall, mAP) y métricas de negocio: tickets exactos, productos cobrados de más y productos sin cobrar. El umbral de confianza (0.45) se eligió en validación.
5. **Tracking en video.** Usamos ByteTrack y BoT-SORT. Cada producto se cobra una sola vez, cuando su centro cruza una línea virtual.

Los dos entrenamientos compartieron 100 épocas, imágenes de 640 px, batch 16, AdamW con learning rate coseno, la misma augmentation y la misma semilla.

## Resultados

| | Feature Extraction | Full Fine-Tuning |
| --- | --- | --- |
| Parámetros entrenables | 3,99 M (42%) | 9,43 M (100%) |
| Tiempo de entrenamiento (CPU) | 17 min | 25 min |
| Val mAP@0.5 / mAP@0.5:0.95 | **0.971 / 0.699** | 0.905 / 0.661 |
| Test precision / recall | 0.957 / 0.909 | 0.944 / 0.838 |
| Test mAP@0.5 / mAP@0.5:0.95 | 0.963 / 0.652 | 0.960 / 0.690 |

Elegimos **Feature Extraction** porque fue mejor en validación. En test el orden se invierte en mAP@0.5:0.95. Con 10 imágenes de val y 10 de test, esas diferencias están dentro del ruido.

<p align="center"><img src="docs/img/curvas.png" width="720" alt="Curvas de entrenamiento"></p>

**Métricas de negocio (test, umbral 0.45)**

- 6 de 10 tickets exactos.
- 36 de 38 productos cobrados bien. Precisión por unidad 0.90, recall por unidad 0.95.
- 4 productos cobrados de más (2 Axe y 2 Cartas) y 2 sin cobrar (un Axe y una Colgate).

La distancia entre el mAP@0.5 (0.96) y los tickets exactos (60%) muestra por qué hace falta una métrica de negocio: un solo producto de más o de menos invalida todo el ticket.

**Fallos.** Casi no hay confusión entre marcas. La mayoría de los errores son productos cortados por el borde en los frames de video, que además tienen menos resolución y desenfoque por movimiento.

<p align="center"><img src="docs/img/fallos.png" width="720" alt="Fallos en test"></p>

**Tracking.** Cobrar por ID no es seguro: en los dos videos hubo más IDs que productos, por tracks fantasma y por productos que se pierden al entrar o salir del cuadro. El cruce de línea evitó los cobros dobles en todos los casos. ByteTrack y BoT-SORT rindieron parecido.

El análisis completo, con las limitaciones y las mejoras propuestas, está en el [informe](Informe_TP4.pdf).

## Estructura

```
├── Informe_TP4.pdf
├── codigo/
│   ├── TP4_caja_autonoma.ipynb   notebook completo, ejecutado y con las salidas
│   └── tracking_videos.py        tracking por línea de comandos
├── dataset/yolo/                 split final (train / val / test) y data.yaml
├── videos/                       videos originales (11.05.26 es el de holdout)
├── resultados/                   modelo final (best.pt), matrices de confusión, curvas
├── runs/                         corridas de Feature Extraction, Full Fine-Tuning y test
└── docs/img/                     imágenes de este README
```

## Cómo correrlo

```bash
pip install -r requirements.txt
```

**Tracking con el modelo ya entrenado:**

```bash
cd codigo
python tracking_videos.py ../resultados/modelo_final_best.pt ../videos/video_11.05.26.mp4 --conf 0.45
```

Genera un video con el tracking para ByteTrack y otro para BoT-SORT, e imprime los IDs por clase y el ticket por cruce de línea.

**Entrenamiento:** el notebook descarga las imágenes desde el export NDJSON de Ultralytics Platform, pero esas URLs firmadas ya vencieron. Para reentrenar, usar el split que está en `dataset/yolo`: definir `DATA_YAML` apuntando a ese `data.yaml` (agregándole `path:` con la ruta absoluta a `dataset/yolo`) y correr desde la sección 2. En CPU cada entrenamiento tarda entre 17 y 25 minutos; con GPU, bastante menos.

## Integrantes

- Luciano Jacofsky
- Ian Van Leeuwen
- Facundo Guledjian
