from fastapi import FastAPI

app = FastAPI(
    title="AeroTwin API",
    description="Physics-Informed Neural Network based thermal digital twin.",
    version="0.1.0",
)


@app.get("/")
def root():
    return {
        "project": "AeroTwin",
        "message": "AeroTwin backend is running!",
        "status": "success",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AeroTwin API",
    }
