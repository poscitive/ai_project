import cv2
import threading
import os
from dotenv import load_dotenv

load_dotenv(override=True)


class CameraStream:
    """
    test_cam2.py의 VideoStream과 같은 원리.
    별도 스레드가 카메라 프레임을 계속 갱신하고,
    FastAPI 엔드포인트는 최신 프레임만 가져간다.
    """

    def __init__(self, rtsp_url: str):
        self.rtsp_url = rtsp_url
        self.frame = None
        self.ret = False
        self.stopped = False
        self.lock = threading.Lock()
        self._cap = None

    def start(self):
        self._cap = cv2.VideoCapture(self.rtsp_url)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self._cap.isOpened():
            print(f"❌ 카메라 연결 실패: {self.rtsp_url}")
            return self

        print(f"✅ 카메라 연결 성공: {self.rtsp_url}")
        threading.Thread(target=self._update, daemon=True).start()
        return self

    def _update(self):
        """프레임을 계속 갱신하는 전담 스레드"""
        while not self.stopped:
            ret, frame = self._cap.read()
            with self.lock:
                self.ret = ret
                self.frame = frame

    def read(self):
        with self.lock:
            return self.ret, self.frame

    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def stop(self):
        self.stopped = True
        if self._cap:
            self._cap.release()


# 서버 전체에서 공유하는 카메라 인스턴스 (싱글턴)
camera_stream = CameraStream(
    rtsp_url=os.getenv("CAMERA_RTSP_URL", ""),
)
