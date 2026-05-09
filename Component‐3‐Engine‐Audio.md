# Component 3 — Engine Sound Classification

**Student:** Lokupathirage I.P (IT22294852)  
**Branch:** feature/it22294852-engine-audio-backend  
**API Port:** 5003  
**Status:** Backend complete ✓

---

## What This Component Does

Records engine audio through a smartphone microphone, 
classifies the engine condition into one of six fault 
categories, and returns a Mechanical Health Score (MHS) 
between 0 and 100.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| YAMNet (Google) | Audio feature extraction — 1024-dim embeddings |
| SVM (scikit-learn) | Fault classification |
| Flask | REST API |
| Librosa | Audio processing |
| TensorFlow Hub | YAMNet model loading |

---

## Fault Classes

| Class | Description | Base MHS |
|---|---|---|
| healthy | No fault detected | 100 |
| knocking | Metallic rhythmic knock | 55 |
| misfiring | Irregular combustion dropout | 50 |
| tappet | Rapid light ticking | 65 |
| rotational_imbalance | Rhythmic wobbling hum | 60 |
| battery_fault | Slow struggling crank | 70 |

---

## Model Results

| Method | Val Accuracy | Val F1 |
|---|---|---|
| MFCC + Random Forest | 83% | 0.81 |
| YAMNet + SVM (default) | 90% | 0.87 |
| YAMNet + SVM (optimized) | 92% | 0.90 |

**Selected model:** YAMNet + SVM  
**Optimized parameters:** C=100, gamma=auto, kernel=rbf  
**Inference time:** under 4 seconds

---

## Dataset

| Source | Files | Notes |
|---|---|---|
| Real field visits | 117 | 39 Suzuki Alto vehicles, 3 segments each |
| YouTube downloads | 17 | 9 knocking + 8 battery fault |
| Synthetic generation | 93 | Fault injection on healthy recordings |
| After augmentation | 1,135 | Used for training |
| Test set (held out) | 16 | Real recordings, never augmented |

---

## MHS Formula
Healthy engine:
MHS = confidence × 100
Fault detected:
MHS = BaseScore(fault_class) − (30 × confidence)
Color indicators:
Green  → MHS 80–100
Amber  → MHS 50–79
Red    → MHS 0–49

---

## API Endpoint
POST /api/v1/analyze
Authorization: Bearer [token]
Content-Type: multipart/form-data
Body:
audio_file → .wav file
session_id → string (optional)
Response:
{
"fault_class": "healthy",
"confidence": 0.983,
"mhs_score": 98,
"color_indicator": "green",
"explanation": "The engine sounds healthy."
}

---

## How to Run

```bash
cd component3-engine-audio
venv\Scripts\activate
python api/app.py
```

Server starts at: http://localhost:5003

---

## File Structure
component3-engine-audio/
├── preprocessing/
│   ├── extract_features.py        # MFCC + YAMNet extraction
│   ├── dataset_loader.py          # Builds training embeddings
│   ├── generate_synthetic_faults.py # Fault injection
│   └── augment_battery.py         # Battery class balancing
├── models/
│   ├── train_svm.py               # SVM training
│   ├── train_mfcc_svm.py          # Comparison experiment
│   ├── optimize_model.py          # Grid search optimization
│   └── saved/                     # Trained model files
├── inference/
│   └── predict.py                 # Single file prediction
├── api/
│   └── app.py                     # Flask REST API
└── data/
├── raw/                       # Training audio by class
├── test/                      # Held-out test set
└── processed/                 # YAMNet embeddings