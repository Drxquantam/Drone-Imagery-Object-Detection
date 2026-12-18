**Ablation study on VisDrone2019-DET val (548 images; AP at IoU 0.5, %). Input 1024×1024, same 5 h training budget per model. OS = rare-class oversampling.**

| Method | P2 | ATEM | OS | AP_50 | AP_t | AP_s | AP_m | AP_l | Params (M) | GFLOPs | Epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLOv8m (baseline) |  |  |  | 51.4 | 24.8 | 50.1 | **66.1** | 68.9 | 25.9 | **202.5** | 34 |
| + P2 head | ✓ |  |  | **51.5** | **26.2** | 49.3 | 65.3 | 68.8 | **25.1** | 252.2 | 23 |
| + ATEM + OS |  | ✓ | ✓ | 50.7 | 24.4 | 49.4 | 64.7 | **72.8** | 25.9 | **202.5** | 26 |
| + P2 + ATEM + OS | ✓ | ✓ | ✓ | **51.5** | 25.9 | **50.2** | 65.2 | 70.2 | **25.1** | 252.2 | 17 |
