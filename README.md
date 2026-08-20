# Household Waste Image Classifier

Sorting recyclables at home is harder than it sounds. Glass bottles end up with plastic, wet cardboard gets tossed with general waste, and so on. I built this project to see whether a small CNN can look at a photo of household trash and suggest which recycling bin it belongs in.

The model predicts six classes aligned with common Indonesian sorting bins:

| Label | Meaning |
|-------|---------|
| **kaca** | glass (green, brown, and clear) |
| **kertas** | paper and cardboard |
| **logam** | metal and batteries |
| **organik** | organic / food waste |
| **plastik** | plastic |
| **residu** | residual waste (clothes, shoes, and other non-recyclables) |

**Muhammad**, software engineer.

## Dataset

Images come from [Garbage Classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) on Kaggle (Mostafa Bla). The original release has 12 source folders; I remapped them into the six bins above because that grouping matches how people actually sort waste day to day.

After remapping: **15,515** images at mixed native resolutions (892 distinct sizes). Resizing to 224×224 happens inside the training pipeline only; nothing on disk is rewritten.

Split: stratified 70% train / 15% validation / 15% test. Augmentation (flip, rotation, zoom, contrast) applies to the training set only.

The dataset is too large to ship with the repo. `dataset_prep.py` downloads it via the Kaggle API, remaps 12→6 classes, audits resolutions, and writes the split.

## Project layout

```
klasifikasi-sampah/          # waste classification (Indonesian)
├── notebook.ipynb           # full workflow + training outputs
├── notebook.py              # script version of the notebook
├── dataset_prep.py          # download, remap, split
├── requirements.txt
├── saved_model/             # TensorFlow SavedModel (server reload)
├── tflite/                  # model.tflite + label.txt (mobile / edge)
└── tfjs_model/              # model.json + weight shards (browser)
```

Three export formats so the same weights can run on a server, a phone, or in a browser.

## Getting started

Python 3.10+ and a GPU make training much more practical. On Windows, TensorFlow often runs CPU-only; I trained on a **Google Colab T4**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place your Kaggle API token at `%USERPROFILE%\.kaggle\kaggle.json`, then:

```powershell
python dataset_prep.py
jupyter notebook notebook.ipynb
```

On Colab: switch the runtime to GPU (T4), upload `notebook.ipynb`, `dataset_prep.py`, and `requirements.txt`, and run all cells top to bottom.

Equivalent script run:

```powershell
python notebook.py
```

## Model

Two architectures, both `tf.keras.Sequential` with Conv2D and MaxPooling2D:

1. **CNN from scratch**: several conv + pooling blocks, dropout, 6-class softmax head.
2. **MobileNetV2**: ImageNet backbone frozen first, then fine-tuned if the scratch CNN falls short. Still wrapped in Sequential with Conv2D/pooling in the classification head.

Training setup: 224×224 input, batch size 32, Adam, categorical cross-entropy, class weights (the **residu** class is heavily over-represented). Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, plus an early exit once train and validation accuracy both reach ≥ 95%.

Colab T4 run: MobileNetV2 was selected. Train accuracy **99.44%**, test accuracy **94.38%**. **plastik** (plastic) is the weakest class and gets confused with other categories most often.

## TFLite inference

Label order must match `tflite/label.txt`:

```python
import numpy as np
from PIL import Image
import tensorflow as tf

LABELS = ["kaca", "kertas", "logam", "organik", "plastik", "residu"]
IMG_SIZE = (224, 224)

interpreter = tf.lite.Interpreter(model_path="tflite/model.tflite")
interpreter.allocate_tensors()
inp = interpreter.get_input_details()
out = interpreter.get_output_details()

def predict(image_path: str) -> tuple[str, float]:
    img = Image.open(image_path).convert("RGB").resize(IMG_SIZE)
    batch = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
    interpreter.set_tensor(inp[0]["index"], batch)
    interpreter.invoke()
    probs = interpreter.get_tensor(out[0]["index"])[0]
    idx = int(np.argmax(probs))
    return LABELS[idx], float(probs[idx])

label, confidence = predict("example.jpg")
print(f"{label} ({confidence:.2%})")
```

Sample predictions on held-out test images are in the last notebook cell.

## Data license

Images belong to the Kaggle dataset linked above. Check that page before any commercial use.
