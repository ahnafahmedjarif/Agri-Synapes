import os
import sys
import uuid
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
import uvicorn


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
if PARENT_DIR not in sys.path:
    sys.path.append(PARENT_DIR)

from ml.predict import predict_disease
from disease_data import disease_data


UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "images")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_FILE_SIZE_MB = 10


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading ML model...")
    print("Model ready.")
    yield
    print("Shutting down.")


app = FastAPI(
    title="Agri-Synapses API",
    description="Plant disease detection API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")


@app.get("/")
def serve_frontend():
    index_path = os.path.join(BASE_DIR, "templates", "index.html")
    return FileResponse(index_path)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def schedule_delete(path: str, delay_seconds: int = 300):
    def _delete():
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass
    threading.Timer(delay_seconds, _delete).start()


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    if not image.filename or not allowed_file(image.filename):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    contents = await image.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Max size: {MAX_FILE_SIZE_MB}MB"
        )

    ext = image.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    image_path = os.path.join(UPLOAD_FOLDER, filename)

    with open(image_path, "wb") as f:
        f.write(contents)

    schedule_delete(image_path, delay_seconds=300)

    try:
        prediction = predict_disease(image_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    disease = prediction["disease"]
    confidence = prediction["confidence"]
    info = disease_data.get(disease, {})

    return JSONResponse({
        "plant": prediction["plant"],
        "disease": disease,
        "confidence": confidence,
        "description": info.get("description", "Information not available."),
        "solutions": info.get("solution", ["No specific solution listed."]),
        "image_url": f"/static/images/{filename}",
        "is_healthy": disease.lower() == "healthy",
    })

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)