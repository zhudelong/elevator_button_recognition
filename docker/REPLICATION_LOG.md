---
venue: ICRA
year: 2021
repo: zhudelong__elevator_button_recognition
url: https://github.com/zhudelong/elevator_button_recognition
commit: 99a7299
paper: A Large-Scale Dataset for Benchmarking Elevator Button Segmentation and Character Recognition
languages: Python 2
ros: ROS 1 Indigo (run on Melodic)
upstream_docker: none
replication_files: Dockerfile, docker/ (Dockerfile.gpu, run_demo.sh, query_service.py, evaluate.py, labels.json, tracker_images.launch)
base_image: ros:melodic-ros-base-bionic
gpu_required: optional
data: bundled (4 images, 1 video); model downloaded from the authors' Google Drive link (206 MB); paper's dataset not used (guest sharing link)
demo: authors' OCR-RCNN ROS service and KCF tracker on the bundled images (and video), scored against 148 hand-labelled buttons and the published pictures
run_command: docker build -t button_recognition:demo . && docker run --rm --init -e NVIDIA_VISIBLE_DEVICES=void button_recognition:demo
result: partial
result_detail: "Earlier OCR-RCNN model of the repo runs: 148/148 buttons detected (2 false boxes, 20 boxes on blank lamps set apart), 113/148 strings right, 93/98 strings equal to the published pictures; the ICRA 2021 benchmark (Tables III and IV) is not evaluated: its networks are not in the repo and the dataset is behind a guest link"
fixes: "ROS Melodic instead of Indigo; model fetched at run time; Xvfb and xdotool for the windows; launch file for image mode with 4 images; optional CUDA 8.0 layer"
image_size: 2.2 GB (GPU variant 3.64 GB)
build_minutes: 3
work_minutes: 31
date: "2026-12-27"
---

## Summary

The paper presents a dataset (3,718 images, 35,100 labels) and a benchmark of segmentation networks plus an attention-RNN OCR.
**None of that code is in this repository.** It holds the group's earlier OCR-RCNN (Faster R-CNN with a character head; IROS 2018 / IEEE TIE 2021)
as a ROS service with a tracker, and a README link to the dataset. We ran that released model with the authors' code. It works and nearly
reproduces the published pictures. This says nothing about the numbers in the ICRA 2021 paper, hence `partial`.

## Repository

- `button_recognition`: service around a frozen TensorFlow 1.4 graph; `button_tracker`: image mode, or video mode with KCF trackers.
- Model: public Google Drive file (sha256 `2499dfc7...c050a7`). The repository is MIT; no licence is stated for the model, so it is not in the image or the fork.
- Dataset: only through a CUHK SharePoint guest link. Not used, and no copies were looked for. This blocks Tables III and IV,
  as does the absence of the networks (FCN, DeepLabV3+, U-Net, PSPNet, OCR-RNN) and their weights.
- The README points to a successor, `zhudelong/ocr-rcnn-v2`: another repository, not replicated here.

## Steps

1. Labelled the four test images by hand and copied the strings of the three published pictures by eye. Wrote the pass criterion before the build and the first inference.
2. Built with the README's TensorFlow 1.4.1 on Python 2.7 / Melodic. `src/CMakeLists.txt` is a symlink to `/opt/ros/indigo`. The first image linked that path to Melodic; this is not needed (see "Test of this branch").
3. A first CPU run was stopped after 3 minutes: about 126 s per image on 2 cores, so its time limit was too short. No result was seen. Rerun with a longer limit.
4. The video needs 76 inferences (hours on this CPU), so a GPU layer was added (CUDA 8.0, cuDNN 6 from the Anaconda archive; first file name was wrong, HTTP 404). About 1.1 s per call on a Quadro P3000.
5. GPU and CPU detections are the same (largest score difference 6e-6).

## Result

Criterion (set beforehand) and outcome, same on CPU and GPU:

| Check | Required | Obtained |
|---|---|---|
| C1 detection recall / precision, 4 images | 95 % / 90 % | 100 % (148/148) / 98.7 % (2 false boxes) |
| C2 strings equal to the published pictures | 90 % | 94.9 % (93/98) |
| C3 strings right, sharp images 0, 2, 3 | 85 % | 86.7 % (91/105) |
| C4 authors' launch files, headless | images shown, whole video | 4/4 windows; 76 service calls, end of video reached |

| Image | Buttons | Detected | Strings right | Right in published picture | Same as published |
|---|---|---|---|---|---|
| image0 | 12 | 12 | 11 | 11 | 11 |
| image1 (blurred) | 43 | 43 | 22 | 20 | 39 |
| image2 | 43 | 43 | 39 | 39 | 43 |
| image3 | 50 | 50 | 41 | - | - |

- All four images: 113/148 strings right (76.4 %). Typical errors: 40 read as 10, 26 as 25, LGA as LG.
- The 20 boxes on blank lamps of image2 are not counted as errors (rule set beforehand; the published picture has such boxes too). Counted as errors, precision would be 87.1 %, below the 90 % limit.
- The two false boxes are the key switches of image3.
- Video, looked at only (no labels): boxes follow the buttons and most digits are right; the yellow alarm button is usually misread as a digit.

```
[demo] C1 detection: recall 100.0 % (148/148), precision 98.7 %
[demo] C2 same strings as published pictures: 94.9 % (93/98)
[demo] C3 string accuracy, sharp images: 86.7 % (91/105); all four: 76.4 % (113/148)
[demo] C4 image mode: 4 service calls, 4/4 windows shown
[demo] C4 video mode: 76 service calls (76 = all 757 frames)
[demo] RESULT: PASS
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/zhudelong__elevator_button_recognition.git
cd zhudelong__elevator_button_recognition
docker build -t button_recognition:demo .
docker run --rm --init -e NVIDIA_VISIBLE_DEVICES=void button_recognition:demo      # CPU, about 17 min on 2 cores
# optional, Pascal-era NVIDIA card, images and video in about 3 min:
docker build -t button_recognition:gpu -f docker/Dockerfile.gpu --build-arg BASE=button_recognition:demo docker
docker run --rm --init --gpus all -e MODE=all button_recognition:gpu
```

The model is downloaded in each run unless `-v <model dir>:/model` is given. Add `-v <out>:/out` (writable for the container user) to keep pictures and logs.
The scored runs used a mounted model; the download inside the container was tested separately (checksum right).

## Limitations / notes

- Tiny sample: 148 buttons in 4 images, perhaps seen in training. Not comparable with the paper's accuracy (at best 64.19 % of all test buttons, other models, 558 images).
- Labels and the reading of the published pictures are ours, by eye. A button counts as detected if its label centre is inside the box; no IoU was measured.
- The five strings that differ from the published pictures are not explained (software versions, or another model or image preparation).
- Upstream bug: at the end of the video `button_tracker.py` resizes the empty frame before checking for the end, so it exits with an OpenCV error after the last frame.
- TensorFlow 1.4.1 for GPU does not support Ampere or newer cards.

## Reviewer note (2026-12-27)

Rescored with separate code from the saved detections: detections, right strings, strings equal to the published pictures, the 20 lamp boxes and the 2 false boxes agree with the log, on CPU and GPU. The strings of image3 were also read again by eye (41 of 50 right), and the published picture of image2 shows similar boxes on blank lamps. The end-of-video bug is confirmed in the source.

## Test of this branch

2026-12-28, on a second computer, CPU only (2 cores; its GPU is too new for TensorFlow 1.4.1), from a fresh clone of the branch (only this section was edited afterwards).

- Changes since the runs above: the `/opt/ros/indigo` link was removed from `Dockerfile`, because `catkin_make` itself replaces a
  `src/CMakeLists.txt` link that points nowhere; the time limit of the video mode was raised from 3000 to 14400 s
  (`VIDEO_TIMEOUT`), because 76 inferences on a CPU take longer.
- Default demo (4 images, about 11 minutes): same numbers in C1, C2, C3 and in the image mode of C4, `RESULT: PASS`, exit code 0.
- The model was downloaded inside the container in this run (checksum right). An earlier run here with a mounted model gave identical detections.
- End of the video: the last 12 frames of `sample-4.MOV` (saved as MJPEG) were given to the authors' launch file. The released
  `button_tracker.py` ends with `cv2.error ... !ssize.empty() in function 'resize'` and exit code 1. With the end check moved before
  the resize, the node "has finished cleanly".
- README, preparation: `catkin_init_workspace` in the root of the repository creates a `CMakeLists.txt` there, and `catkin_make` then stops with
  `The specified base path ... contains a CMakeLists.txt`. Without that step, `catkin_make` works. Tested with Melodic; the
  source of the Indigo version has the same check.
- Not repeated here: the whole video, and the GPU image.

```
[demo] C1 detection: recall 100.0 % (148/148), precision 98.7 %
[demo] C2 same strings as published pictures: 94.9 % (93/98)
[demo] C3 string accuracy, sharp images: 86.7 % (91/105); all four: 76.4 % (113/148)
[demo] C4 image mode: 4 service calls, 4/4 windows shown
[demo] RESULT: PASS
```
