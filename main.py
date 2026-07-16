from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from ultralytics import YOLO
import shutil
import os
from datetime import datetime

from person_details import PERSON_DETAILS
from database import init_db, save_detection

app = FastAPI()

init_db()

app.mount("/static", StaticFiles(directory="."), name="static")
templates = Jinja2Templates(directory=".")

model = YOLO("face_best.pt")

CAPTURE_DIR = "captures"
if not os.path.exists(CAPTURE_DIR):
    os.makedirs(CAPTURE_DIR)


@app.get("/", response_class=HTMLResponse)
def show_home(request: Request):
    return templates.TemplateResponse(request, "index.html", {})


@app.post("/recognize")
async def recognize_face(file: UploadFile = File(...)):
    try:
        timestamp = datetime.now().strftime("%H%M%S")
        temp_path = os.path.join(CAPTURE_DIR, f"{timestamp}_{file.filename}")

        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        results = model(temp_path)

        if len(results[0].boxes) == 0:
            return {"success": False, "message": "No face detected."}

        boxes = results[0].boxes
        confidences = boxes.conf.tolist()
        class_ids = boxes.cls.tolist()

        best_index = confidences.index(max(confidences))
        best_class_id = int(class_ids[best_index])
        best_confidence = confidences[best_index]

        class_name = model.names[best_class_id]

        if class_name not in PERSON_DETAILS:
            return {"success": False, "message": f"'{class_name}' has no details."}

        person_info = PERSON_DETAILS[class_name]

        save_detection(
            class_name=class_name,
            person_name=person_info["name"],
            confidence=round(best_confidence, 2),
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

        return {
            "success": True,
            "class_name": class_name,
            "confidence": round(best_confidence, 2),
            "details": person_info
        }

    except Exception as e:
        print(f"ERROR: {str(e)}")
        return {"success": False, "message": "Something went wrong."}