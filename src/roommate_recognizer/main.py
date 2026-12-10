import argparse
import csv
import multiprocessing as mp
import os
import time
from pathlib import Path
import psutil
from dotenv import load_dotenv
from roommate_recognizer.ipc.queue_buffer import QueueBuffer
from roommate_recognizer.processes.camera import run_camera
from roommate_recognizer.processes.recognition import run_recognition

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--buffer-size", type=int, default=5)
    parser.add_argument("--delay-ms", type=int, default=0)
    parser.add_argument("--duration", type=int, default=120)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--policy", choices=["block", "drop", "latest"], default="latest")
    args = parser.parse_args()

    load_dotenv()
    run_dir = Path("data/runs") / f"{int(time.time())}_buffer{args.buffer_size}_delay{args.delay_ms}_workers{args.workers}_{args.policy}"
    run_dir.mkdir(parents=True)

    buffer = QueueBuffer(mp.Queue(maxsize=args.buffer_size))
    stop = mp.Event()
    dropped = mp.Value("Q", 0)

    csv_path = run_dir / "results.csv"
    with open(csv_path, "w", newline="") as file:
        csv.writer(file).writerow(["frame_id", "capture_time", "finish_time", "latency_ms", "result", "dropped_so_far", "worker"])
    # Only one worker writes to the CSV at a time
    csv_lock = mp.Lock()
    # Split the cores between workers
    threads = max(1, os.cpu_count() // args.workers)

    def new_camera():
        return mp.Process(target=run_camera, args=(os.environ["RTSP_URL"], buffer, stop, dropped, args.policy))

    def new_worker(worker_id):
        return mp.Process(target=run_recognition, args=(buffer, stop, dropped, csv_path, args.delay_ms, csv_lock, worker_id, threads))

    camera = new_camera()
    workers = [new_worker(worker_id) for worker_id in range(args.workers)]
    camera.start()
    for worker in workers:
        worker.start()

    stats_file = open(run_dir / "stats.csv", "w", newline="")
    stats = csv.writer(stats_file)
    stats.writerow(["time", "process", "pid", "cpu_percent", "memory_mb", "dropped_so_far"])
    watched = {}
    restarts = 0

    try:
        end = time.time() + args.duration
        while time.time() < end:
            time.sleep(1)

            # Restart any child that crashed
            if not camera.is_alive():
                print(f"Camera died (exit code {camera.exitcode}), restarting it")
                camera = new_camera()
                camera.start()
                restarts += 1
            for worker_id, worker in enumerate(workers):
                if not worker.is_alive():
                    print(f"Worker {worker_id} died (exit code {worker.exitcode}), restarting it")
                    workers[worker_id] = new_worker(worker_id)
                    workers[worker_id].start()
                    restarts += 1

            # Log CPU and memory for each child
            names = {camera.pid: "camera"}
            for worker_id, worker in enumerate(workers):
                names[worker.pid] = f"worker{worker_id}"
            for pid, name in names.items():
                try:
                    if pid not in watched:
                        watched[pid] = psutil.Process(pid)
                    cpu = watched[pid].cpu_percent()
                    memory = watched[pid].memory_info().rss / 1e6
                    stats.writerow([f"{time.time():.1f}", name, pid, cpu, f"{memory:.0f}", dropped.value])
                except psutil.NoSuchProcess:
                    pass
            stats_file.flush()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for process in (camera, *workers):
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
        stats_file.close()
        print(f"Dropped frames: {dropped.value}")
        print(f"Restarts: {restarts}")
        print(f"Results: {run_dir}")

if __name__ == "__main__":
    main()
