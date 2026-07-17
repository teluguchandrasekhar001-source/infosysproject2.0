# 🧞 SalesGenieAI — AI-Powered Sales Intelligence Platform

An enterprise-grade AI sales platform that acts as your virtual sales employee: analyzing performance, scoring leads, predicting churn, forecasting revenue, managing customers, and automating personalized communication.

---

## ⚡ Quick Start

### 1. Install Dependencies

```bash
cd SalesGenieAI
pip install -r requirements.txt
```

### 2. Configure Environment

Edit `.env` with your credentials:

```env
GEMINI_API_KEY=your-gemini-api-key
FIREBASE_PROJECT_ID=your-firebase-project-id
FIREBASE_DATABASE_URL=https://your-project.firebaseio.com
GOOGLE_APPLICATION_CREDENTIALS=firebase-service-account.json
SMTP_USER=your-email@gmail.com
SMTP_PASSWORD=your-gmail-app-password
WHATSAPP_PHONE_NUMBER_ID=your-phone-number-id
WHATSAPP_ACCESS_TOKEN=your-access-token
```

### 3. Add Firebase Service Account

Download your Firebase service account JSON from Firebase Console → Project Settings → Service Accounts.  
Save it as `SalesGenieAI/firebase-service-account.json`.

### 4. Run the Server

```bash
cd SalesGenieAI
uvicorn backend.main:app --reload --port 8000
```

### 5. Open the App

- **Landing Page:** `frontend/index.html` (open in browser or serve with a local server)
- **API Docs:** http://localhost:8000/api/docs
- **App:** http://localhost:8000/app/dashboard.html

---

## 🏗 Architecture

```
SalesGenieAI/
├── frontend/                  # HTML5/CSS3/JS UI
│   ├── index.html             # Landing page
│   ├── login.html             # Authentication
│   ├── dashboard.html         # Main KPI dashboard
│   ├── customers.html         # Customer 360 CRM
│   ├── leads.html             # Lead pipeline (table + kanban)
│   ├── analytics.html         # Sales analytics & forecasting
│   ├── communication.html     # Email & WhatsApp AI
│   ├── reports.html           # Report generator & data upload
│   └── chatbot.html           # Gemini AI chat assistant
│
└── backend/                   # Python FastAPI
    ├── main.py                # All API routes
    ├── config.py              # Settings from .env
    ├── firebase_config.py     # Firebase Admin SDK
    ├── auth.py                # JWT + Firebase Auth
    ├── database.py            # Firestore CRUD layer
    ├── ai/
    │   ├── gemini_service.py  # Google Gemini AI integration
    │   ├── sales_agent.py     # AI Sales Analyst
    │   ├── email_agent.py     # Email generation + sending
    │   └── whatsapp_agent.py  # WhatsApp message generation
    ├── ml/
    │   ├── preprocessing.py   # Data cleaning & feature engineering
    │   ├── lead_scoring.py    # XGBoost+LightGBM lead scoring
    │   ├── churn_prediction.py# RF+XGBoost churn detection
    │   ├── sales_forecasting.py# Prophet+ARIMA+XGBoost forecasting
    │   ├── customer_segmentation.py # KMeans RFM segmentation
    │   ├── recommendation.py  # Collaborative + Content-based CF
    │   └── clv_prediction.py  # Customer Lifetime Value
    ├── crm/
    │   ├── customer_management.py
    │   ├── lead_management.py
    │   └── opportunity_management.py
    ├── analytics/
    │   ├── sales_analysis.py
    │   ├── customer_analysis.py
    │   └── reports.py         # PDF/Excel/CSV generation
    └── services/
        ├── email_service.py   # SMTP sending
        ├── whatsapp_service.py# Meta Cloud API
        └── notification_service.py # APScheduler automation
```

---

## 🤖 ML Models

| Model | Algorithms | Output |
|-------|-----------|--------|
| Lead Scoring | LR + RF + XGBoost + LightGBM | Score 0-100, Cold/Warm/Hot/Very Hot |
| Churn Prediction | Random Forest + XGBoost | Probability, Risk Level, Strategy |
| Sales Forecasting | Prophet + ARIMA + XGBoost | 30/90/365-day revenue |
| Customer Segmentation | K-Means + RFM Rules | VIP/Premium/Regular/New/Inactive |
| Recommendations | Collaborative + Content-Based | Similar, Upsell, Cross-sell |
| CLV Prediction | BG/NBD-inspired formula | Historical + Predicted 12m CLV |

---

## 🔑 API Endpoints (Key)

| Endpoint | Description |
|----------|-------------|
| `POST /api/auth/login` | User login → JWT token |
| `GET /api/dashboard` | Full dashboard KPIs |
| `GET /api/customers` | List customers |
| `GET /api/customers/{id}/360` | Customer 360 profile |
| `POST /api/chat` | AI chat (Gemini) |
| `POST /api/email/generate` | Generate + send AI email |
| `POST /api/whatsapp/send` | Send WhatsApp message |
| `POST /api/ml/forecast` | Run sales forecast |
| `POST /api/ml/train/lead-scoring` | Train lead scoring model |
| `POST /api/ml/train/churn` | Train churn model |
| `GET /api/reports/pdf` | Download PDF report |
| `GET /api/reports/excel` | Download Excel workbook |
| `POST /api/upload/sales` | Upload sales CSV |

Full docs: http://localhost:8000/api/docs

---

## 🔐 Roles

| Role | Access |
|------|--------|
| `admin` | Full access |
| `sales_manager` | CRM, ML training, bulk ops |
| `sales_employee` | CRM, chat, communication |
| `marketing_team` | Communication, campaigns |

---

## 📋 CSV Format

**sales_data.csv columns:** `sale_date, amount, customer_id, product_id, status`

**customers_data.csv columns:** `name, email, phone, company, industry, total_orders, total_revenue, last_purchase_date`
