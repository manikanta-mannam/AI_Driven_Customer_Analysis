# AI-Driven Customer Analysis Platform

An end-to-end analytics platform that helps businesses understand customer behavior, uncover segments, predict purchasing intent, detect churn, run A/B test analysis, and deliver personalized marketing recommendations.

## Problem Statement

Businesses struggle to understand complex customer behavior patterns from vast datasets, leading to suboptimal marketing strategies and poor customer experience. Traditional analytics provide only static reports, lacking dynamic insights and predictive capabilities.

This platform addresses that gap with **statistical analysis**, **machine learning**, and **interactive visualization**.

## Screenshots

### Purchase Likelihood Prediction

Gradient Boosting model metrics and purchase probability distribution by risk tier.

![Purchase Likelihood Prediction dashboard](docs/screenshots/purchase-prediction.png)

## Features

| Module | Capability |
|--------|------------|
| **Data Pipeline** | Synthetic demo data or **Kaggle Online Retail** import |
| **Segmentation** | RFM feature engineering + K-Means clustering |
| **Purchase Prediction** | 30-day purchase likelihood (Gradient Boosting) |
| **Churn Prediction** | 90-day inactivity churn risk scoring |
| **A/B Testing** | Conversion z-tests and revenue t-tests with lift metrics |
| **Personalization** | Segment-specific marketing actions and recommendations |
| **Dashboard** | Streamlit UI with 7 analytical views |
| **API** | FastAPI REST endpoints |
| **Docker** | One-command deployment via Docker Compose |

## Project Structure

```
AI_Driven_customer_Analysis/
├── app/dashboard.py
├── api/main.py
├── src/
│   ├── dataset_loader.py     # Kaggle Online Retail import
│   ├── churn.py              # Churn prediction
│   ├── ab_testing.py         # A/B test statistics
│   ├── segmentation.py
│   ├── prediction.py
│   ├── recommendations.py
│   └── visualization.py
├── data/
├── models/
├── Dockerfile
├── docker-compose.yml
└── run.py
```

## Quick Start

### Local (Python)

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
python run.py generate-data
python run.py generate-ab-test
python run.py dashboard
```

Dashboard: **http://localhost:8501**

### Docker

```bash
docker compose up --build
```

- Dashboard: **http://localhost:8501**
- API: **http://localhost:8000/docs**

### Streamlit Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and deploy.
3. Set main file path to `app/dashboard.py`.
4. Add `data/` with sample CSV or upload Kaggle data via repo.

## Kaggle Online Retail Dataset

1. Download from [Kaggle Online Retail](https://www.kaggle.com/datasets/vijayuv/onlineretail).
2. Save as `data/online_retail_raw.csv`.
3. Import:

```bash
python run.py import-kaggle
```

4. Select **Kaggle Online Retail** in the dashboard sidebar.

## CLI Commands

| Command | Description |
|---------|-------------|
| `python run.py dashboard` | Launch Streamlit UI |
| `python run.py api` | Launch FastAPI server |
| `python run.py generate-data` | Create synthetic transactions |
| `python run.py import-kaggle` | Normalize Kaggle Online Retail CSV |
| `python run.py generate-ab-test` | Create demo A/B test dataset |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/summary` | Business KPI summary |
| GET | `/segments` | Segment aggregates |
| GET | `/predictions` | Purchase predictions |
| GET | `/churn` | Churn predictions |
| GET | `/churn/summary` | Churn risk by segment |
| GET | `/ab-test` | A/B test statistical results |
| GET | `/recommendations` | Marketing recommendations |
| GET | `/customers/{id}/insights` | Full customer profile |
| POST | `/predict` | Score custom features |

## Custom Data

Place a CSV at `data/customer_transactions.csv` with columns:

`customer_id`, `transaction_id`, `transaction_date`, `amount`, `quantity`, `product_category`, `channel`, `signup_date`

Optional: `age`, `gender`, `region`

Clear cached models in `models/` after swapping datasets.

## Tech Stack

Python 3.10+ · pandas · scikit-learn · scipy · Plotly · Streamlit · FastAPI · Docker

## License

MIT
