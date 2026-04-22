#  Credit Risk Prediction API

A Machine Learning project that predicts whether a loan applicant is **High Risk** or **Low Risk** using a trained LightGBM model.
The model is deployed as a REST API using FastAPI and can be accessed via Swagger UI or a simple web interface.

---

##  Features

*  Binary classification (0 = Low Risk, 1 = High Risk)
*  LightGBM model with hyperparameter tuning
*  Full ML pipeline (preprocessing + model)
*  FastAPI REST API
*  Interactive Swagger UI (`/docs`)
*  HTML form-based UI
*  Docker support for deployment
*  Ready for cloud deployment (Render / Railway)

---

##  Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* LightGBM
* FastAPI
* Uvicorn
* Docker

---

##  Project Structure

```
credit-risk-deployment/
│
├── app.py                  # FastAPI application
├── train_model.py          # Model training script
├── requirements.txt        # Dependencies
├── Dockerfile              # Docker config
├── render.yaml             # Render deployment config
├── credit_risk_dataset.csv # Dataset
│
├── model/
│   ├── credit_risk_model.pkl
│   └── model_columns.pkl
│
└── templates/
    └── index.html          # Web UI
```

---

##  Installation

### 1. Clone the repository

```
git clone <your-repo-link>
cd credit-risk-deployment
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

---

##  Train the Model

Run:

```
python train_model.py
```

This will:

* Train the model
* Save `.pkl` files inside `model/`

---

##  Run the API

```
uvicorn app:app --reload
```

Open:

* API → http://127.0.0.1:8000
* Swagger → http://127.0.0.1:8000/docs

---

##  API Usage

### Endpoint

```
POST /predict
```

### Sample Input

```json
{
  "person_age": 35,
  "person_income": 50000,
  "person_home_ownership": "RENT",
  "person_emp_length": 5,
  "loan_intent": "PERSONAL",
  "loan_grade": "B",
  "loan_amnt": 10000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.2,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 8
}
```

### Sample Output

```json
{
  "prediction": 1,
  "label": "High Risk",
  "probability_of_class_1": 0.82
}
```

---

##  Web Interface

Go to:

```
http://127.0.0.1:8000
```

Fill the form → get prediction instantly.

---

##  Docker Deployment

### Build image

```
docker build -t credit-risk-app .
```

### Run container

```
docker run -p 8000:8000 credit-risk-app
```

Open:

```
http://localhost:8000
```

---

##  Deploy on Render

1. Push code to GitHub
2. Go to Render dashboard
3. Create new Web Service
4. Use:

Build Command:

```
pip install -r requirements.txt
```

Start Command:

```
uvicorn app:app --host 0.0.0.0 --port $PORT
```

---

##  Model Details

* Algorithm: LightGBM Classifier
* Problem Type: Binary Classification
* Target:

  * 0 → Low Risk
  * 1 → High Risk
* Evaluation Metrics:

  * Accuracy
  * Precision
  * Recall
  * F1-score

---

##  Notes

* Make sure `model/` folder contains `.pkl` files before running API
* Use `--reload` only during development (slower startup)
* For production, remove `--reload`

---

## Author

**Harshit Pentyala**

