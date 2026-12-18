from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.backend_api.routes import data, models, predictions

app = FastAPI(title="ML Project Test Page")

# Allow the React development server to communicate with Python.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(data.router, prefix="/backend_api/data", tags=["Data"])
app.include_router(models.router, prefix="/backend_api/models", tags=["Models"])
app.include_router(predictions.router, prefix="/backend_api/predictions", tags=["Predictions"])


@app.get("/")
def root():
    return {"message": "API is running"}