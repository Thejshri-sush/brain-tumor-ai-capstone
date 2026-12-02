from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Brain Tumor AI API",
    description="MRI tumour segmentation, classification and 3D analysis",
    version="1.0.0"
)

app.add_middleware(CORSMiddleware, allow_origins=[chr(42)], allow_credentials=False, allow_methods=[chr(42)], allow_headers=[chr(42)])

@app.get("/")
def home():
    return {"message": "Brain Tumor AI API is running", "status": "success"}

@app.get("/health")
def health():
    return {"status": "healthy", "service": "Brain Tumor AI Backend"}

@app.post("/upload-mri")
async def upload_mri(file: UploadFile = File(...)):
    allowed_extensions = (".nii", ".nii.gz", ".dcm")
    filename = (file.filename or "").lower()

    if not filename.endswith(allowed_extensions):
        raise HTTPException(status_code=400, detail="Upload a NIfTI (.nii, .nii.gz) or DICOM (.dcm) file")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    if len(content) > 100 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 100 MB limit")

    return {
        "message": "MRI file validated successfully",
        "filename": file.filename,
        "size_bytes": len(content),
        "status": "validated"
    }


@app.post("/validate-nifti")
async def validate_nifti(file: UploadFile = File(...)):
    import os
    import tempfile
    import nibabel as nib

    filename = (file.filename or "").lower()
    if not filename.endswith((".nii", ".nii.gz")):
        raise HTTPException(status_code=400, detail="Please upload a NIfTI file")

    content = await file.read(100 * 1024 * 1024 + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > 100 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 100 MB limit")

    suffix = ".nii.gz" if filename.endswith(".nii.gz") else ".nii"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            temp.write(content)
            temp_path = temp.name

        img = nib.load(temp_path)
        return {
            "status": "NIfTI format validated",
            "filename": file.filename,
            "dimensions": list(img.shape),
            "voxel_spacing_mm": [float(x) for x in img.header.get_zooms()],
            "data_type": str(img.get_data_dtype()),
            "affine": img.affine.tolist()
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid NIfTI file: " + str(exc))
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


@app.post("/segment-nifti")
async def segment_nifti(file: UploadFile = File(...)):
    import os
    import shutil
    import tempfile
    from fastapi.responses import FileResponse
    from starlette.background import BackgroundTask
    from src.api.segmentation_service import run_segmentation

    filename = (file.filename or "").lower()
    if not filename.endswith((".nii", ".nii.gz")):
        raise HTTPException(status_code=400, detail="Please upload a NIfTI MRI file")

    content = await file.read(100 * 1024 * 1024 + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > 100 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 100 MB limit")

    temp_dir = tempfile.mkdtemp(prefix="brain_tumor_api_")
    input_path = os.path.join(temp_dir, "uploaded_mri.nii.gz" if filename.endswith(".nii.gz") else "uploaded_mri.nii")
    output_path = os.path.join(temp_dir, "predicted_tumour_segmentation.nii.gz")

    try:
        with open(input_path, "wb") as temp_file:
            temp_file.write(content)

        result = run_segmentation(input_path, output_path)

        return FileResponse(
            output_path,
            media_type="application/gzip",
            filename="predicted_tumour_segmentation.nii.gz",
            background=BackgroundTask(shutil.rmtree, temp_dir, ignore_errors=True)
        )
    except ValueError as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail="Segmentation failed: " + str(exc))

@app.post("/classify-nifti")
async def classify_nifti(file: UploadFile = File(...)):
    import os
    import shutil
    import tempfile
    from src.api.classification_service import run_classification

    filename = (file.filename or "").lower()

    if not filename.endswith((".nii", ".nii.gz")):
        raise HTTPException(status_code=400, detail="Please upload a NIfTI MRI file")

    content = await file.read(100 * 1024 * 1024 + 1)

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    if len(content) > 100 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 100 MB limit")

    temp_dir = tempfile.mkdtemp(prefix="brain_tumor_classification_")
    input_path = os.path.join(
        temp_dir,
        "uploaded_mri.nii.gz" if filename.endswith(".nii.gz") else "uploaded_mri.nii"
    )

    try:
        with open(input_path, "wb") as temp_file:
            temp_file.write(content)

        result = run_classification(input_path)
        return result

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    except Exception as exc:
        raise HTTPException(status_code=500, detail="Classification failed: " + str(exc))

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/analyze-3d")
async def analyze_3d(file: UploadFile = File(...)):
    import os
    import shutil
    import tempfile
    import uuid
    from pathlib import Path
    from src.api.segmentation_service import run_segmentation
    from src.api.three_d_service import analyze_prediction

    filename = (file.filename or "").lower()
    if not filename.endswith((".nii", ".nii.gz")):
        raise HTTPException(status_code=400, detail="Please upload a NIfTI MRI file")

    content = await file.read(100 * 1024 * 1024 + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > 100 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 100 MB limit")

    temp_dir = tempfile.mkdtemp(prefix="brain_tumor_3d_")
    suffix = ".nii.gz" if filename.endswith(".nii.gz") else ".nii"
    input_path = os.path.join(temp_dir, "uploaded_mri" + suffix)
    prediction_path = os.path.join(temp_dir, "prediction.nii.gz")
    model_id = str(uuid.uuid4())
    model_dir = Path("outputs/api_3d_models")
    model_path = model_dir / (model_id + ".glb")

    try:
        with open(input_path, "wb") as f:
            f.write(content)
        run_segmentation(input_path, prediction_path)
        result = analyze_prediction(prediction_path, model_path)
        result.pop("source_prediction", None)
        result.pop("model_file", None)
        result["model_id"] = model_id
        result["model_url"] = "/3d-model/" + model_id
        return result
    except ValueError as exc:
        model_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        model_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="3D analysis failed: " + str(exc))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.get("/3d-model/{model_id}")
def get_3d_model(model_id: str):
    import uuid
    from pathlib import Path
    from fastapi.responses import FileResponse

    try:
        safe_id = str(uuid.UUID(model_id))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid 3D model ID")

    model_path = Path("outputs/api_3d_models") / (safe_id + ".glb")
    if not model_path.is_file():
        raise HTTPException(status_code=404, detail="3D model not found")

    return FileResponse(
        str(model_path),
        media_type="model/gltf-binary",
        filename="tumour_model.glb",
    )
