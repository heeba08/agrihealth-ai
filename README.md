# AgrIHEALTH AI – Crop Disease Detection

AgrIHEALTH AI is a student project prototype that uses deep learning to classify crop leaf images into disease categories. It uses transfer learning with MobileNetV2 and a Streamlit interface.

## Current scope
- Upload a leaf image.
- Classify it using a trained image-classification model.
- Display the predicted class, confidence score, and top three predictions.
- Train the model locally using a PlantVillage-style folder dataset.

**Important:** This is an educational screening prototype. It does not provide guaranteed diagnoses or pesticide prescriptions. Confirm results with an agricultural expert.

## Technology stack
- Python
- TensorFlow / Keras
- MobileNetV2 (transfer learning)
- Streamlit
- NumPy and Pillow

## 1. Setup

```bash
git clone https://github.com/YOUR-USERNAME/agrihealth-ai.git
cd agrihealth-ai
python -m venv .venv
```

Activate the environment:

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install packages:
```bash
pip install -r requirements.txt
```

## 2. Add the dataset

Download the PlantVillage dataset from a legitimate dataset source and extract it so each class has its own folder:

```text
dataset/
└── PlantVillage/
    ├── Tomato___Early_blight/
    ├── Tomato___Late_blight/
    ├── Tomato___healthy/
    └── ...
```

The folder names become the model's class labels. Check the dataset's license and usage terms before redistribution. Do not commit the dataset to GitHub.

## 3. Train the model

```bash
python train.py --data_dir dataset/PlantVillage --epochs 8
```

Training creates:
```text
models/
├── crop_disease_model.keras
└── class_names.json
```

The trained model is intentionally excluded from Git because model files can be large.

## 4. Run the application

```bash
streamlit run app.py
```

Open the local URL shown in the terminal.

## Project structure

```text
AgrIHEALTH-AI/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── dataset/                 # add locally; not committed
└── models/                  # generated after training; not committed
```

## Limitations
- Performance depends on dataset quality, class balance, and training.
- PlantVillage images may differ from real farm conditions.
- The model may misclassify unfamiliar crops, backgrounds, or symptoms.
- Confidence scores are not calibrated probabilities.
- Weather, soil, and market-price analysis are not implemented in this starter version.

## Future enhancements
- Evaluate on independent field images and report precision, recall, F1-score, and confusion matrix.
- Add crop-specific guidance reviewed by agricultural experts.
- Integrate weather and soil data from reliable sources.
- Add market-price information with source and date.
- Support additional crops and regional languages.

## Author
Heeba Ramya R  
Computer Science and Engineering
