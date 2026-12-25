# FarmGuard AI — Model Evaluation Report (`MODEL_EVALUATION.md`)

## 1. Pretrained PlantVillage MobileNetV2 Integration

- **Model Source:** `rarfileexe/Plant-Disease-Detector` (`model_4_mobilenet_finetuned.keras`) on Hugging Face Hub
- **License:** MIT License (`license:mit`)
- **Dataset:** PlantVillage (38-class plant disease dataset)
- **Local Weights Path:** `models/weights/plantvillage_mobilenetv2.keras` (~25.1 MB, excluded from Git via `.gitignore`)
- **Input Specification:** RGB `224 x 224 x 3` (`float32`, `[0, 255]` range — MobileNetV2 preprocessing layer is embedded inside the saved Keras graph)
- **Supported Crops (38-Class Subset):** Apple, Blueberry, Cherry, Corn (Maize), Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato. Crops outside this list (e.g., Wheat, Rice/Paddy) trigger an explicit unsupported-crop notice.

## 2. Independent PlantVillage Benchmark (40 Real Images, 8 Classes)

Evaluated on 40 real PlantVillage images (5 spread-out samples per class) from `spMohanty/PlantVillage-Dataset` (CC0 Public Domain) across Tomato, Potato, and Bell Pepper:

- **Overall Accuracy:** **97.50%** (`39 / 40`)
- **Weighted Precision:** **1.0000**
- **Weighted Recall:** **0.9750**
- **Weighted F1-Score:** **0.9861**

### Per-Class Performance
| Class | Correct / Total | Accuracy |
| :--- | :---: | :---: |
| `Pepper,_bell___Bacterial_spot` | 5 / 5 | 100.0% |
| `Pepper,_bell___Healthy` | 5 / 5 | 100.0% |
| `Potato___Early_blight` | 5 / 5 | 100.0% |
| `Potato___Late_blight` | 5 / 5 | 100.0% |
| `Potato___Healthy` | 4 / 5 | 80.0% *(1 predicted as `Apple___Healthy`)* |
| `Tomato___Early_blight` | 5 / 5 | 100.0% |
| `Tomato___Late_blight` | 5 / 5 | 100.0% |
| `Tomato___Healthy` | 5 / 5 | 100.0% |

*Disclosure: While these 40 images were sampled independently from `spMohanty/PlantVillage-Dataset`, a full-scale held-out split across all 38 classes (54,305 images) was not downloaded locally.*

## 3. Edge-Case & Quality-Gate Evaluation (`datasets/eval_samples/`)

| Sample Image | Crop Context | Model Status | Predicted Output | Confidence | Quality Flags |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `04_dark_leaf.png` | Tomato | `quality_gated` | Inconclusive (Quality Gate) | `None` | Blurry, Too dark, Low foliage |
| `05_non_leaf.png` | Tomato | `quality_gated` | Inconclusive (Quality Gate) | `None` | Blurry, Low foliage |
| `06_unsupported_wheat.png` | Wheat | `tensorflow_pretrained` | Unsupported-crop notice appended | 40.87% | Blurry + unsupported crop |
