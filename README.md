# DriveSign 🚦
Traffic sign detection and recognition using our own CNNs, built with PyTorch.

## Features
- Detects a sign in a road photo and recognizes its type (43 classes)
- Web app built with Streamlit
- Webcam / video mode with voice alerts (Windows)

## Results
| Model | Metric | Score |
|---|---|---|
| Simple CNN | Test accuracy | 87.28% |
| Improved CNN | Test accuracy | 97.23% |
| Improved CNN | F1-score | 95.77% |
| Detector | IoU (synthetic validation set) | 0.838 |

## Setup (Python 3.13, NVIDIA GPU)
```
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
```

## Run
```
streamlit run gui/app.py
python src/video.py
```
In video mode press `m` to switch mode and `q` to quit.

## Train again (optional)
```
python src/train.py
mkdir data/backgrounds
python src/get_backgrounds.py
python src/train_detector.py
```

## Data
GTSRB (German traffic signs) and Places365 road images.

## Limitations
One sign per image, small or far signs may be missed, and Egyptian signs are not included yet.
