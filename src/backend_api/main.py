from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.backend_api.services.common import PROJECT_ROOT
import os
os.chdir(PROJECT_ROOT)
from src.backend_api.routes import data, models, predictions, training, comparison, tuning, clustering

app = FastAPI(title="ML Project API Page", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(data.router, prefix="/backend_api/data", tags=["Data"])
app.include_router(models.router, prefix="/backend_api/models", tags=["Models"])
app.include_router(predictions.router, prefix="/backend_api/predictions", tags=["Predictions"])
app.include_router(training.router, prefix="/backend_api/training", tags=["Training"])
app.include_router(comparison.router, prefix="/backend_api/comparison", tags=["Comparison"])
app.include_router(tuning.router, prefix="/backend_api/tuning", tags=["Tuning"])
app.include_router(clustering.router, prefix="/backend_api/clustering", tags=["Clustering"])


@app.get("/")
def root():
    return {"message": "API is running", "docs": "/docs"}