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

Now, the following, in order:

1. extract image frames from videos
```
python data_processing/extract_frames.py
```

2. remap labels and delete/ignore unwanted classes
```
python data_processing/remap_labels.py
```

3. convert to YOLO
```
python data_processing/convert_to_yolo.py
```

4. build the tiled training set (`yolo_tiled/`)
```
python data_processing/slice_dataset.py
```
