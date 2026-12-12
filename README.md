# Human Activity Report

Human Activity Report (HAR) is a local webcam-based activity recognition system. It uses MediaPipe Pose to extract 132 pose features, a scikit-learn Random Forest classifier to recognize standing, sitting, and walking, and a React dashboard to control live detection and show results.

## Features

- Collect labeled pose samples from a webcam.
- Train a session-based activity classifier.
- Run real-time desktop prediction.
- Start and stop detection from the FastAPI/React dashboard.
- View dataset statistics, model metrics, live video, confidence, and prediction history.

## Project structure

```text
backend_api/main.py       FastAPI server and webcam stream
frontend/                 React and Vite dashboard
src/collect_data.py       Webcam dataset collection
src/train.py              Random Forest training and evaluation
src/predict.py            Real-time desktop prediction
src/smoothing.py          Temporal prediction smoothing
models/                   Pose landmarker and trained classifier
data/processed/           Training CSV data
reports/metrics.txt       Latest model evaluation
tests/                    Unit tests
```

## Requirements

- Windows 10/11
- Python 3.10 or newer
- Node.js 18 or newer and npm
- A webcam

The models required for the application are included in `models/`:

- `models/pose_landmarker_lite.task`
- `models/activity_classifier.joblib` after training

## Quick start

Open PowerShell in the repository root (`D:\Downloads\HAR`).

### 1. Set up Python and frontend dependencies

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup.ps1
```

Or run the setup steps manually:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend
npm ci
cd ..
```

### 2. Collect data

```powershell
.\run-collect.ps1
```

In the collection window:

- Press `1` for standing.
- Press `2` for sitting.
- Press `3` for walking.
- Press `0` to pause recording.
- Press `Q` to quit.

Samples are appended to `data\processed\pose_dataset.csv`. Record multiple sessions and include enough samples for all three activities.

### 3. Train the model

```powershell
.\run-train.ps1
```

This creates `models\activity_classifier.joblib` and writes evaluation output to `reports\metrics.txt`.

### 4. Start the dashboard

Open two PowerShell terminals in the repository root.

Terminal 1 - start the API:

```powershell
.\run-backend.ps1
```

Terminal 2 - start the React dashboard:

```powershell
.\run-frontend.ps1
```

Open `http://localhost:3000`. The API documentation is available at `http://127.0.0.1:8000/docs`.

## Run commands

| Task | PowerShell script | Manual command |
|---|---|---|
| Set up dependencies | `.\setup.ps1` | See setup section above |
| Collect labeled pose data | `.\run-collect.ps1` | `.\.venv\Scripts\python.exe src\collect_data.py` |
| Train classifier | `.\run-train.ps1` | `.\.venv\Scripts\python.exe src\train.py` |
| Run desktop prediction | `.\run-predict.ps1` | `.\.venv\Scripts\python.exe src\predict.py` |
| Start FastAPI | `.\run-backend.ps1` | `.\.venv\Scripts\python.exe -m uvicorn backend_api.main:app --reload --host 127.0.0.1 --port 8000` |
| Start React dashboard | `.\run-frontend.ps1` | `cd frontend; npm run dev` |

## Manual workflow

Create the virtual environment and install Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install and build the frontend:

```powershell
cd frontend
npm ci
npm run build
```

Run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests
```

Run the API without reload mode:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend_api.main:app --host 127.0.0.1 --port 8000
```

Run the production frontend build preview:

```powershell
cd frontend
npm run build
npm run preview
```

## API endpoints

- `GET /api/health` - backend, model, pose model, and camera status
- `GET /api/stats` - dataset sample and session counts
- `GET /api/metrics` - model evaluation metrics
- `GET /api/prediction` - latest activity prediction
- `GET /api/history` - recent prediction history
- `POST /api/detection/start` - start webcam detection
- `POST /api/detection/stop` - stop webcam detection
- `GET /api/video` - live MJPEG video stream

## Troubleshooting

- **Webcam unavailable:** close applications using the camera and verify Windows camera permissions.
- **Classifier not found:** run `.\run-collect.ps1` and `.\run-train.ps1`.
- **Dataset format error:** make sure `pose_dataset.csv` starts with `session_id,activity,...`. The collector refuses older CSV formats.
- **Frontend cannot connect:** keep FastAPI running on port `8000` and Vite on port `3000`.
- **PowerShell script blocked:** run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then retry.
- **Pose model missing:** restore `models\pose_landmarker_lite.task`; both prediction and the dashboard require it.