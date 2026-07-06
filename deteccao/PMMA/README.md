# PMMA dataset

# Data preparation

requirements: `ffmpeg`

First, extract the dataset to the `dataset/` folder.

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

Now, run:
```
python data_processing/extract_frames.py
```
