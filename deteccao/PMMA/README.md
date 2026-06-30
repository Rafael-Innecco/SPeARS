# PMMA dataset processing and training document

# Data preparation
Extract the dataset to the `dataset/` folder

Expected dataset Layout:
```
dataset
├── annotations
│   ├── test.json
│   ├── train.json
│   └── val.json
└── videos
    ├── video_1.mp4
    ├── video_2_part1.mp4
    ├── video_2_part2.mp4
    ├── video_3_part1.mp4
    └── video_3_part2.mp4
```

To process the dataset, `ffmpeg` must be available on the system PATH.

And run:
```
cd data_processing
python step_0_join_video_3.py
python step_1_video_2_images.py
python step_2_merge_images.py
```
