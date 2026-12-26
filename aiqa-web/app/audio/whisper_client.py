import os
import requests
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger("whisper-client")
WHISPER_SERVICE_URL = os.getenv("WHISPER_SERVICE_URL", "http://whisper-service:9001").rstrip("/")

class WhisperClient:
    @staticmethod
    def submit_job(
        input_folder: str,
        output_dir: Optional[str] = None,
        model_size: str = "large-v3",
        job_id: Optional[str] = None,
        include_basenames: Optional[List[str]] = None,
        user_split: bool = False
    ) -> Dict[str, Any]:
        url = f"{WHISPER_SERVICE_URL}/transcribe/job"
        payload = {
            "input_folder": input_folder,
            "output_dir": output_dir,
            "model_size": model_size,
            "job_id": job_id,
            "include_basenames": include_basenames,
            "user_split": user_split
        }
        try:
            response = requests.post(url, json=payload, timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Failed to submit whisper job: {e}")
            raise RuntimeError(f"無法提交 Whisper 轉錄任務，請檢查 whisper-service 服務。錯誤: {e}")

    @staticmethod
    def get_job_status(job_id: str) -> Dict[str, Any]:
        url = f"{WHISPER_SERVICE_URL}/jobs/{job_id}/status"
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Failed to fetch whisper job status: {e}")
            raise RuntimeError(f"無法取得 Whisper 任務狀態。錯誤: {e}")
