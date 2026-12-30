# Loan Approval Prediction – Streamlit + FastAPI

## Project structure

```text
loan_approval_render_app/
├── data/
│   └── loan_approval_dataset.csv
├── models/
│   └── model.joblib
├── train.py
├── main.py
├── streamlit_app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 1. Setup in VS Code (Windows PowerShell)

Open the project folder in VS Code, then run:

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Train the model

```powershell
python train.py
```

This creates `models/model.joblib`.

## 3. Start the FastAPI backend

Open a VS Code terminal:

```powershell
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Check the API at:
- http://127.0.0.1:8000/health
- http://127.0.0.1:8000/docs

Keep this terminal running.

## 4. Start the Streamlit frontend

Open a second VS Code terminal, activate the same virtual environment, and run:

```powershell
.venv\Scripts\activate
streamlit run streamlit_app.py
```

Streamlit normally opens at http://localhost:8501.

The frontend sends predictions to `http://localhost:8000` by default.

## 5. Test the API

Example JSON body for `POST /predict`:

```json
{
  "cibil_score": 700,
  "income_annum": 5000000,
  "loan_amount": 15000000,
  "loan_term": 10,
  "education": "Graduate",
  "self_employed": "No"
}
```

## 6. Deploy on Render

Use two Render Web Services because the API and Streamlit UI are separate processes.

### Backend service
- Root directory: project root
- Build command: `pip install -r requirements.txt && python train.py`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Environment variable:
  - `FRONTEND_ORIGIN=https://YOUR-STREAMLIT-SERVICE.onrender.com`

### Streamlit frontend service
- Root directory: project root
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port $PORT`
- Environment variable:
  - `API_URL=https://YOUR-FASTAPI-SERVICE.onrender.com`

Replace the example URLs with the actual Render service URLs. Deploy the backend first, then set the frontend's `API_URL`. Set the backend's `FRONTEND_ORIGIN` to the Streamlit service URL.

## Prediction inputs
The Streamlit dropdowns use the dataset's original category labels (trimmed before sending to the API):
- Education: Graduate / Not Graduate
- Self Employed: No / Yes

The model uses CIBIL score, annual income, loan amount, loan term, education, and self-employment status.
