| Model | Hardware | ImgSz | Batch | P50 ms | P99 ms | FPS (mean) | Size MB |
|---|---|---|---|---:|---:|---:|---:|
| pytorch_fp32 | AMD Ryzen 5 5600H with Radeon Graphics | 640 | 1 | 126.57 | 207.94 | 7.52 | 21.46 |
| openvino_fp32 | AMD Ryzen 5 5600H with Radeon Graphics | 640 | 1 | 151.43 | 221.22 | 6.41 | 42.77 |
| openvino_fp16 | AMD Ryzen 5 5600H with Radeon Graphics | 640 | 1 | 139.62 | 208.22 | 6.89 | 21.57 |
| openvino_int8 | AMD Ryzen 5 5600H with Radeon Graphics | 640 | 1 | 71.23 | 102.55 | 13.54 | 11.21 |
