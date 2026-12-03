# ALPR Benchmark Report

- **Vehicle Model:** `yolov8s.pt`
- **Dedicated Plate YOLO Loaded:** `True`
- **Device:** `cpu`
- **Total Ground-Truth Plates:** 9
- **Plate Localization Rate:** 100.0%
- **Exact-Match OCR Accuracy:** 77.78%
- **Compact-Match Accuracy (ignoring spaces/hyphens):** 100.0%
- **Character Error Rate (CER):** 0.0%
- **Average Latency:** 5957.4 ms/image

| Image | Expected | Predicted | Conf | Source | Variant | Province | Exact | Compact | Latency (ms) |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :---: | :---: | ---: |
| car.jpg | `E796 KOY` | `E796 KOY` | 0.994 | yolo_plate | otsu_inv | - | PASS | PASS | 10454.0 |
| car2.jpg | `2 BE` | `2BE` | 1.000 | yolo_plate_crop | otsu_bin | - | FAIL | PASS | 5725.7 |
| car2.jpg | `NOT 2B` | `NOT-2B` | 0.643 | yolo_plate_crop | raw_rgb | - | FAIL | PASS | 5725.7 |
| carr.jpg | `UGH-IDK` | `UGH-IDK` | 0.675 | yolo_plate_crop | clahe_gray | - | PASS | PASS | 5435.4 |
| audi plaka.jpg | `34 EP 0095` | `34 EP 0095` | 0.973 | yolo_plate | otsu_inv | İstanbul | PASS | PASS | 3710.8 |
| ozel-plaka.jpg | `34 BC 6585` | `34 BC 6585` | 1.000 | yolo_plate | otsu_bin | İstanbul | PASS | PASS | 7532.4 |
| siyah-plaka.jpg | `19 TC 001` | `19 TC 001` | 0.996 | yolo_plate_crop | raw_rgb | Çorum | PASS | PASS | 3199.2 |
| togg.jpg | `33 TC 064` | `33 TC 064` | 0.929 | yolo_plate | raw_rgb | Mersin | PASS | PASS | 6021.6 |
| trafikcar.jpg | `34 A 54811` | `34 A 54811` | 0.987 | yolo_plate_crop | raw_rgb | İstanbul | PASS | PASS | 5579.7 |