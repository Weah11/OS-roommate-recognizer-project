import queue

class QueueBuffer:
    def __init__(self, frames):
        self.frames = frames

    def put_or_drop(self, item):
        try:
            self.frames.put_nowait(item)
            return True
        except queue.Full:
            return False

    def get(self, timeout=1):
        try:
            return self.frames.get(timeout=timeout)
        except queue.Empty:
            return None
    def put_latest(self, item):
        replaced = False
        while True:
            try:
                self.frames.put_nowait(item)
                return not replaced
            except queue.Full:
                try:
                    self.frames.get_nowait()
                    replaced = True
                except queue.Empty:
                    pass