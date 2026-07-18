# How to Run — Federated Learning System

## Prerequisites
- Python 3.12+ installed
- Node.js installed
- `master_model.h5` and `training_history.json` already in `2_backend/models/`
  (if not, complete the Google Colab training first — see `1_ml_pipeline/README.md`)

---

## Every time you want to run the project, open 2 terminals in VS Code

### Terminal 1 — Backend
```powershell
cd 2_backend
py -m uvicorn main:app --reload --port 8000
```
✅ Ready when you see: `Uvicorn running on http://127.0.0.1:8000`

### Terminal 2 — Frontend
```powershell
cd 3_frontend
npm start
```
✅ Ready when your browser auto-opens `http://localhost:3000`

---

## Both must be running at the same time.
Keep both terminals open while using the app.

## To stop, press `Ctrl + C` in each terminal.

---

## Quick health check
Visit `http://localhost:8000/health` in your browser.
You should see a JSON response confirming the model is loaded.
If you see an error, the backend isn't running yet.
