import threading
import cv2
import queue

class MultithreadVideoCapture:
    def __init__(self, source, queue_size=1, drop_old_frames=True) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be a positive integer")
        self.stream = cv2.VideoCapture(source)
        if not self.stream.isOpened():
            self.stream.release()
            raise Exception(f"Could not open video source: {source}")
        self.width = int(self.stream.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.stream.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.stream.get(cv2.CAP_PROP_FPS)
        
        self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.stopped = False
        self.drop_old_frames = drop_old_frames
        self.q = queue.Queue(maxsize=queue_size)
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True # Thread dies when main program dies
        self.thread.start()
    
    def update(self):
        while not self.stopped:
            ret, frame = self.stream.read()
            
            if not ret:
                self.stopped = True
                break
            
            # If full, remove old to make room for new (Low Latency)
            if self.drop_old_frames:
                if self.q.full():
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        pass
                self.q.put(frame)
            else:
                # If full, BLOCK until space is available (No Skipping),
                # but wake up periodically so release() cannot deadlock
                # this thread on a full queue nobody is draining.
                while not self.stopped:
                    try:
                        self.q.put(frame, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        
        self.stream.release()
    
    def read(self):
        """Return the next frame, or None only once the stream is over.

        A slow source (webcam/network) may take longer than any fixed
        timeout to deliver a frame; returning None then would make the
        caller treat it as end-of-stream and exit early.
        """
        while True:
            try:
                return self.q.get(timeout=0.5)
            except queue.Empty:
                if self.stopped and self.q.empty():
                    return None
    
    def more(self):
        return self.q.qsize() > 0
    
    def release(self):
        self.stopped = True
        self.stream.release()
        if self.thread is not threading.current_thread():
            self.thread.join(timeout=2.0)
    
    def print_config(self) -> None:
        print(f"Camera Config: Resolution {self.height}x{self.width} - FPS {self.fps} - Queue size: {self.q.maxsize}")