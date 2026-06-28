# PMMA dataset processing and training document

# Data Link:
**PMMA Dataset (via DOI)**: [https://doi.org/10.5683/SP3/XJPQUG](https://doi.org/10.5683/SP3/XJPQUG)
# Data preparation
The processing scripts read the dataset from the repo-root `dataset/` folder
(see "Dataset Layout" below) and write all intermediate artifacts to
`data_processing/tmp/`. All paths are configured in `data_processing/config.py`.

Install dependencies first:
```
pip install -r data_processing/requirements.txt
```
(`ffmpeg` must also be available on the system PATH.)

1) Go to the data path
    ```
    cd data_processing
    ```
2) Join the two parts of video 3 into one clip (written to `data_processing/tmp/`)
    ```
    python step_0_join_video_3.py
    ```
3) Convert videos to images (videos 1 and 3; video 2 frames are shipped pre-extracted)
    ```
    python step_1_video_2_images.py
    ```
4) Merge images into one flat folder (`dataset/images/all/`) for building the sets
    ```
    python step_2_merge_images.py
    ```
5) Convert CVAT annotations to COCO format
    ```
    python step_3_convert_cvat_to_coco_full.py
    ```
6) Split the annotations into training/validation/test sets (writes to `dataset/annotations/`)
    ```
    python step_4_splitting.py
    ```

Note: `dataset/annotations/{train,val,test}.json` ship pre-built and are
identical to the output of steps 5–6, so those two steps are optional if you
only need the images. Steps 0–4 are required to produce the image folder the
annotations reference.

## Training
MMDetection is used to train Faster R-CNN, DINO, CenterNet, YOLOX, DETR, and Deformable DETR. Please refer to the [MMdetection](https://mmdetection.readthedocs.io/en/latest/) documentation for environment setup and installation instructions. 

RT-DETR is used to train RT-DETR. Please refer to the [RT-DETR](https://github.com/lyuwenyu/RT-DETR) documentation for environment setup and installation instructions.

```
cd training
```
**MMdetection:**

Exmaple for training:
1) Go to the MMdetection path
    ```
    cd /path/to/MMdetection
    ```

2) Use Faster R-CNN as an example, train the model: 
    ```
    CUDA_VISIBLE_DEVICES=0,1,2,3 ./mmdetection/tools/dist_train.sh configs_training/configs_faster_rcnn.py 4
    ```
    where 0,1,2,3 are available GPU names, 4 is the number of GPUs


**RT-DETR:**


1) Copy the data yaml and model info to RT-DETR
    ```
    cp configs_training/coco_detection_PMMA.yml /path/to/RT-DETR/redetrv2-pytorch/configs/dataset

    ```
    ```
    cp configs_training/rtdetrv2_r50vd_6x_coco_run.yml /path/to/RT-DETR/redetrv2-pytorch/configs/redetrv2
    ```

2) Go to RT-DETR path:
    ```
    cd /path/to/RT-DETR/redetrv2-pytorch/
    ```

3) Train the model:
    ```
    python tools/train.py -c configs/rtdetrv2/rtdetrv2_r50vd_6x_coco_run.yml
    ```

## Dataset Layout
```
PMMA/
├── raw_annotations/
│   ├── video_1_annotations.xml
│   └── video_2_annotations.xml
│   └── video_3_annotations.xml
│
├── annotations/
│   ├── train.json
│   └── val.json
│   └── val.json
│
├── images/
│   └── video_2/
│         ├── video_2_1.zip
│         ├── video_2_2.zip
│         ├── video_2_3.zip
│         ├── video_2_4.zip
│         ├── video_2_5.zip
│         ├── video_2_6.zip
│
├── videos/
│   ├── video_1.mp4
│   ├── video_3_1.mp4
│   ├── video_3_2.mp4
└── README.md
```

Notes: The original video_2 is not provided as video_1 and video_3, as the video was involved with people who are volunteers. Instead, images are provided.
