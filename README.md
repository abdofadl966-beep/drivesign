# DriveSign
Traffic sign detection and recognition with our own CNNs (PyTorch).

## Setup
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132

## Run the app
streamlit run gui/app.py

## Train again (optional)
python src\train.py
mkdir data\backgrounds
python src\get_backgrounds.py
python src\train_detector.py

## Evaluate
python src\test.py
python src\evaluate.py

## Video / webcam
python src\video.py      (press m to switch mode, q to quit)
