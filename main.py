from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import shutil
import os

from graph.pipeline import pipeline

app = FastAPI(title="MedRAG - AI Radiology Report Generator")
templates = Jinja2Templates(directory="templates")

os.makedirs("uploads", exist_ok=True)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/analyze")
async def analyze(query: str = Form(...), image: UploadFile = File(None)):
    try:
        image_path = None
        image_b64 = None

        if image and image.filename:
            os.makedirs("uploads", exist_ok=True)
            image_path = f"uploads/{image.filename}"
            with open(image_path, "wb") as buffer:
                shutil.copyfileobj(image.file, buffer)
            # Also encode as base64 for Claude API
            import base64
            with open(image_path, "rb") as f:
                image_b64 = base64.b64encode(f.read()).decode("utf-8")

        result = pipeline.invoke({
            "image_path": image_path,
            "image_b64": image_b64,
            "query": query,
            "retry_count": 0,
            "retrieved_docs": [],
            "draft_report": "",
            "final_report": "",
            "lay_summary": "",
            "factuality_score": 0.0,
            "validation_passed": False,
        })

        return JSONResponse({
            "success": True,
            "final_report": result.get("final_report", ""),
            "lay_summary": result.get("lay_summary", ""),
            "factuality_score": result.get("factuality_score", 0.8),
            "retrieved_docs": result.get("retrieved_docs", []),
            "validation_issues": result.get("validation_issues", []),
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"success": False, "error": str(e)})


@app.get("/health")
def health():
    return {"status": "ok", "version": "2.0"}