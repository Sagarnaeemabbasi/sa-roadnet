weights/ currently holds the 960-px Pakistan fine-tuned system (results/finetune_pk960/out), installed 2026-12-09.
configs/tuned.yaml is its tuned.yaml (detector imgsz 960).
The original RDD2022 system (640 px) is backed up in weights/original_640/ (incl. its tuned.yaml):
to restore, copy those files back into weights/ and tuned.yaml into configs/.

NOTE: kaggle/make_pakistan_kernel.py and kaggle/make_demo_kernel.py copy weights/ as the "original" system.
Restore weights/original_640/ first if those kernels are ever rebuilt.
