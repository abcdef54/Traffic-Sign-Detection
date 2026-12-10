import os
import threading
import queue
import cv2

class ThreadedVideoWriter:
    def __init__(self, path, fourcc, fps, frame_size, queue_size=30):
        if not fps or fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        if frame_size[0] <= 0 or frame_size[1] <= 0:
            raise ValueError(f"frame_size must be positive, got {frame_size}")
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        self.path = path
        self.writer = cv2.VideoWriter(path, fourcc, fps, frame_size)
        if not self.writer.isOpened():
            self.writer.release()
            raise RuntimeError(f"Could not open video writer for: {path}")
        self.queue = queue.Queue(maxsize=queue_size)
        self.stopped = False
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def write(self, frame):
        if self.stopped: return
        
        # If queue is full, we drop the frame (or you could block: .put(frame, block=True))
        # Dropping is better for real-time to prevent lag buildup
        if not self.queue.full():
            self.queue.put(frame.copy()) 

    def _worker(self):
        while not self.stopped or not self.queue.empty():
            try:
                # Wait for a frame, but keep checking 'stopped' periodically
                frame = self.queue.get(timeout=1)
                self.writer.write(frame)
                self.queue.task_done()
            except queue.Empty:
                continue

    def release(self):
        if self.stopped:
            return
        self.stopped = True
        self.thread.join() # Wait for queue to empty
        self.writer.release()
        print("[INFO] Video Writer Released.")