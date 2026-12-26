import uuid
import logging
from typing import List, Optional
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel

from app.job_store import get_job, create_job, update_job, get_all_jobs
from app.transcribe import get_jobs_ahead, get_queue_snapshot, is_lock_busy

# 設定日誌
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("whisper-service")

app = FastAPI(title="Whisper Transcription Service", version="1.0.0")

class TranscribeRequest(BaseModel):
    input_folder: str
    output_dir: Optional[str] = None
    model_size: Optional[str] = "large-v3"
    job_id: Optional[str] = None
    include_basenames: Optional[List[str]] = None
    user_split: Optional[bool] = False

class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    position: int
    current_file: Optional[str] = None
    progress: str
    message: str
    result_files: List[str]
    error: Optional[str] = None
    details: Optional[dict] = None

def make_callback(job_id: str):
    def callback(status_dict: dict):
        logger.info(f"Job {job_id} callback update: {status_dict}")
        update_job(job_id, {
            "status": status_dict.get("state", "queued"),
            "message": status_dict.get("message", ""),
            "current_file": status_dict.get("file"),
            "progress": status_dict.get("progress", "0/1"),
            "details": status_dict
        })
    return callback

def run_transcription_task(
    job_id: str,
    input_folder: str,
    output_dir: Optional[str],
    model_size: str,
    include_basenames: Optional[List[str]],
    user_split: bool
):
    try:
        from app.transcribe import transcribe_folder_fifo
        
        logger.info(f"Starting background transcription task for job: {job_id}")
        cb = make_callback(job_id)
        
        basenames_set = set(include_basenames) if include_basenames else None
        
        result_files = transcribe_folder_fifo(
            input_folder=input_folder,
            output_dir=output_dir,
            model_size=model_size,
            job_id=job_id,
            include_basenames=basenames_set,
            status_callback=cb,
            user_split=user_split
        )
        
        update_job(job_id, {
            "status": "done",
            "message": "轉錄完成！",
            "result_files": result_files,
            "current_file": None
        })
        logger.info(f"Job {job_id} completed successfully. Result files: {result_files}")
        
    except Exception as e:
        import traceback
        err_stack = traceback.format_exc()
        logger.error(f"Error executing job {job_id}: {e}\n{err_stack}")
        update_job(job_id, {
            "status": "error",
            "message": f"發生錯誤: {str(e)}",
            "error": err_stack,
            "current_file": None
        })

@app.post("/transcribe/job")
def submit_job(req: TranscribeRequest, background_tasks: BackgroundTasks):
    job_id = req.job_id or str(uuid.uuid4())
    
    # 掃描檔案清單以初始化 job
    from app.utils.gcs import list_paths, USE_GCS
    include_exts = (".mp3", ".wav", ".mp4", ".m4a")
    
    targets = []
    if USE_GCS:
        all_paths = list_paths(req.input_folder)
        targets = sorted([p for p in all_paths if any(p.lower().endswith(ext) for ext in include_exts)])
    else:
        import os
        for root, _, files in os.walk(req.input_folder):
            for f in files:
                if any(f.lower().endswith(ext) for ext in include_exts):
                    targets.append(os.path.join(root, f))
        targets = sorted(targets)
        
    if req.include_basenames:
        basenames_set = set(req.include_basenames)
        targets = [
            p for p in targets
            if os.path.splitext(os.path.basename(p))[0] in basenames_set
        ]
        
    files_list = [{"name": os.path.basename(p)} for p in targets]
    
    create_job(job_id, files_list)
    logger.info(f"Submitted transcription job {job_id} with {len(files_list)} files.")
    
    background_tasks.add_task(
        run_transcription_task,
        job_id=job_id,
        input_folder=req.input_folder,
        output_dir=req.output_dir,
        model_size=req.model_size or "large-v3",
        include_basenames=req.include_basenames,
        user_split=req.user_split or False
    )
    
    ahead = get_jobs_ahead(job_id)
    return {
        "job_id": job_id,
        "status": "queued",
        "position": len(ahead),
        "files_count": len(files_list)
    }

@app.get("/jobs/{job_id}/status", response_model=JobStatusResponse)
def get_job_status(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
        
    # 計算佇列位置
    position = 0
    if job["status"] in ("queued", "waiting", "waiting_vram"):
        ahead = get_jobs_ahead(job_id)
        position = len(ahead)
        
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "position": position,
        "current_file": job["current_file"],
        "progress": job["progress"],
        "message": job["message"],
        "result_files": job["result_files"],
        "error": job["error"],
        "details": job.get("details")
    }

@app.get("/queue")
def get_queue():
    return {
        "is_gpu_busy": is_lock_busy(),
        "queue": get_queue_snapshot(),
        "all_jobs": get_all_jobs()
    }
