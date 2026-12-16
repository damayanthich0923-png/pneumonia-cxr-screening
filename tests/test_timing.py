"""CPU time for one prediction, measured after a warm-up run."""
import platform
import statistics
import time

import torch
from PIL import Image

from conftest import PARITY_DIR, save_result

N_RUNS = 20
MAX_SECONDS = 5.0  # generous upper bound so the test fails only if something is badly wrong


def sample_image():
    files = sorted(PARITY_DIR.glob("*")) if PARITY_DIR.exists() else []
    files = [f for f in files if f.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    if files:
        return Image.open(files[0]).convert("RGB")
    return Image.new("RGB", (1024, 1024), color=(128, 128, 128))


def test_single_prediction_time_on_cpu(classifier):
    assert classifier.device.type == "cpu"
    img = sample_image()
    classifier.predict_image(img)  # warm-up, excluded from timing

    times = []
    for _ in range(N_RUNS):
        start = time.perf_counter()
        classifier.predict_image(img)
        times.append((time.perf_counter() - start) * 1000)

    result = {
        "runs": N_RUNS,
        "mean_ms": round(statistics.mean(times), 1),
        "median_ms": round(statistics.median(times), 1),
        "min_ms": round(min(times), 1),
        "max_ms": round(max(times), 1),
        "cpu": platform.processor() or platform.machine(),
        "os": platform.platform(),
        "torch_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
    }
    save_result("timing_results.json", result)
    print(f"\nCPU prediction time over {N_RUNS} runs: mean {result['mean_ms']} ms, "
          f"median {result['median_ms']} ms ({result['cpu']}, {result['torch_threads']} threads)")
    assert result["median_ms"] / 1000 < MAX_SECONDS
