# CodeAlpha Emotion Recognition from Speech

**CodeAlpha Machine Learning Internship — Task 2**

Recognize human emotions (`neutral`, `happy`, `sad`, `angry`, `fearful`) from speech audio using **MFCC (Mel-Frequency Cepstral Coefficients)** feature extraction and **1D-CNN** & **Bidirectional LSTM** deep learning models.

## Project Structure

```text
CodeAlpha_EmotionRecognitionFromSpeech/
├── pyproject.toml
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── data_loader.py     # RAVDESS .wav loader & synthetic speech waveform generator
│   ├── features.py        # MFCC feature extraction (librosa with SciPy/NumPy fallback)
│   ├── model.py           # PyTorch EmotionCNN1D & EmotionBiLSTM architectures
│   └── train.py           # Training, evaluation, confusion matrix & training curves
├── notebooks/
│   └── CodeAlpha_EmotionRecognitionFromSpeech_Colab.ipynb
└── tests/
    └── test_pipeline.py   # Unit tests for dataset & MFCC extraction
```

## Setup & Usage

### Option A: Run in Google Colab (Recommended)
Upload `notebooks/CodeAlpha_EmotionRecognitionFromSpeech_Colab.ipynb` to [Google Colab](https://colab.research.google.com/) and click **Runtime → Run all**.

### Option B: Run Locally
```bash
pip install -r requirements.txt
python -m src.train --epochs 20
# Or with a RAVDESS dataset folder:
python -m src.train --data-dir path/to/RAVDESS --epochs 30
pytest -v
```

## Results & Visualizations

| Model | Accuracy | Macro F1-Score |
| --- | ---: | ---: |
| **CNN-1D** *(Best)* | **0.9833** | **0.9833** |
| **BiLSTM** | 0.9583 | 0.9587 |

![Confusion Matrix](reports/figures/confusion_matrix.png)
![Training Curves](reports/figures/training_curves.png)
