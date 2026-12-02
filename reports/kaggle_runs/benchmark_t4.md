# ohdeer benchmark

Environment: `{"gpu": "Tesla T4", "cpu_cores": 4, "torch": "2.11.0+cu130", "torch_cuda": "13.0", "python": "3.13.16", "onnxruntime": "1.32.0", "ort_providers": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]}`

Clean install from source: ok (23 s). Tests: 27 passed in 20.13s.

| run | device | photos | seconds (incl. start-up) | photos / s |
|---|---|---|---|---|
| raw photos, ensemble | Tesla T4 | 1000 | 71.5 | 13.99 |
| raw photos, --fast | Tesla T4 | 1000 | 47.8 | 20.94 |
| given boxes, ensemble | Tesla T4 | 1000 | 32.2 | 31.05 |
| raw photos, ensemble | CPU (4 cores) | 100 | 118.3 | 0.85 |
| raw photos, --fast | CPU (4 cores) | 100 | 64.2 | 1.56 |