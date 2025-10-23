from fastapi import FastAPI, UploadFile
from pathlib import Path
import shutil
from src.footfall_processor import process_video

app = FastAPI()


@app.get("/")
def root():
    return {"message": "Footfall Counter API is running! Visit /docs to test."}


@app.post("/count_footfall/")
async def count_footfall(file: UploadFile):
    # Save uploaded file
    temp_dir = Path("temp")
    temp_dir.mkdir(exist_ok=True)
    save_path = temp_dir / file.filename

    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    print(f" File saved: {save_path}")

    # Define output video path
    output_video_path = Path("output") / f"result_{file.filename}"
    output_video_path.parent.mkdir(exist_ok=True)

    # Process video
    counts_in, counts_out = process_video(str(save_path), output_path=str(output_video_path), show=False)

    # Clean up temp file
    save_path.unlink(missing_ok=True)

    return {
        "In": counts_in,
        "Out": counts_out,
        "Output_Video": str(output_video_path)
    }
