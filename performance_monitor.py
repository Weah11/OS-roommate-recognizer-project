
import psutil
import time
import csv

pid = int(input("Enter the recognition program PID: "))
process = psutil.Process(pid)

duration = 60
interval = 1

filename = input("Enter experiment name: ") + ".csv"

process.cpu_percent(interval=None)
psutil.cpu_percent(interval=None)

start_time = time.monotonic()

with open(filename, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Time",
        "System_CPU",
        "Program_CPU",
        "Program_RAM_MB"
    ])

    while time.monotonic() - start_time < duration:
        time.sleep(interval)

        elapsed = round(time.monotonic() - start_time, 2)
        system_cpu = psutil.cpu_percent()
        program_cpu = process.cpu_percent() / psutil.cpu_count()
        ram = process.memory_info().rss / (1024 ** 2)

        writer.writerow([
            elapsed,
            system_cpu,
            program_cpu,
            ram
        ])

        file.flush()

        print(
            f"Time: {elapsed}s | "
            f"System CPU: {system_cpu}% | "
            f"Program CPU: {program_cpu:.2f}% | "
            f"RAM: {ram:.2f} MB"
        )

print("Data collection complete:", filename)
