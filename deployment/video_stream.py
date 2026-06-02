"""
Video Stream Capture — decodes H.264 feed from VTX/VRX via FFmpeg.
Provides a thread-safe frame queue for real-time inference.
"""

import queue
import subprocess
import threading
import time

import cv2
import numpy as np


class VideoStreamCapture:
    """
    Captures frames from VTX/VRX digital RF link via FFmpeg or OpenCV.
    Thread-safe: reading thread fills queue, inference thread consumes.
    """

    def __init__(
        self,
        source: str = "/dev/video0",
        width: int = 640,
        height: int = 480,
        ffmpeg_format: str = "v4l2",
        maxsize: int = 2,
    ):
        """
        Args:
            source:        device path ("/dev/video0") or integer (0)
            width/height:  expected frame resolution
            ffmpeg_format: "v4l2" (Linux) or "dshow" (Windows)
            maxsize:       max frames in queue (keep small for low latency)
        """
        self.source = source
        self.width = width
        self.height = height
        self.fmt = ffmpeg_format
        self.q = queue.Queue(maxsize=maxsize)
        self._running = False
        self._thread = None
        self._use_cv2 = False

    def start(self):
        """Start background capture thread."""
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        # Wait for first frame
        timeout = 5.0
        t0 = time.time()
        while self.q.empty() and time.time() - t0 < timeout:
            time.sleep(0.05)
        if self.q.empty():
            print("[VideoStream] WARNING: no frame received within timeout.")
        else:
            print(f"[VideoStream] Stream started ({self.width}x{self.height})")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def read(self, timeout: float = 0.1) -> np.ndarray:
        """
        Get latest frame. Returns None if queue is empty.
        """
        try:
            frame = self.q.get(timeout=timeout)
            # Drain stale frames — keep only latest
            while not self.q.empty():
                frame = self.q.get_nowait()
            return frame
        except queue.Empty:
            return None

    def _capture_loop(self):
        cap = cv2.VideoCapture(
            int(self.source) if str(self.source).isdigit() else self.source
        )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            print(f"[VideoStream] cv2 failed — trying FFmpeg subprocess...")
            self._ffmpeg_loop()
            return

        print("[VideoStream] Using OpenCV VideoCapture")
        while self._running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_resized = cv2.resize(frame_rgb, (self.width, self.height))
            if self.q.full():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame_resized)

        cap.release()

    def _ffmpeg_loop(self):
        """Fallback: pipe raw frames from FFmpeg."""
        cmd = [
            "ffmpeg",
            "-f",
            self.fmt,
            "-i",
            str(self.source),
            "-vf",
            f"scale={self.width}:{self.height}",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-an",
            "-sn",
            "-",
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=self.width * self.height * 3,
            )
        except FileNotFoundError:
            print("[VideoStream] FFmpeg not found. Generating dummy frames.")
            self._dummy_loop()
            return

        frame_size = self.width * self.height * 3
        while self._running:
            raw = proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                (self.height, self.width, 3)
            )
            if self.q.full():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame)
        proc.terminate()

    def _dummy_loop(self):
        """Generate random frames for testing without hardware."""
        while self._running:
            frame = np.random.randint(
                0, 255, (self.height, self.width, 3), dtype=np.uint8
            )
            if self.q.full():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame)
            time.sleep(1.0 / 30)
