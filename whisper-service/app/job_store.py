import threading
from typing import Dict, Any, Optional

_jobs_lock = threading.Lock()
_jobs_store: Dict[str, Dict[str, Any]] = {}

def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _jobs_lock:
        return _jobs_store.get(job_id)

def create_job(job_id: str, files: list) -> Dict[str, Any]:
    with _jobs_lock:
        job = {
            "job_id": job_id,
            "status": "queued",
            "files": files,
            "current_file": None,
            "progress": f"0/{len(files)}",
            "message": "已排入佇列，等待處理...",
            "result_files": [],
            "error": None,
            "details": None
        }
        _jobs_store[job_id] = job
        return job

def update_job(job_id: str, updates: Dict[str, Any]):
    with _jobs_lock:
        if job_id in _jobs_store:
            _jobs_store[job_id].update(updates)

def get_all_jobs() -> Dict[str, Dict[str, Any]]:
    with _jobs_lock:
        # Return a copy
        return {k: dict(v) for k, v in _jobs_store.items()}
