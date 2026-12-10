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

    def put_block(self, item, stop):
        # Times out every second so it can still see stop
        while not stop.is_set():
            try:
                self.frames.put(item, timeout=1)
                return
            except queue.Full:
                pass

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