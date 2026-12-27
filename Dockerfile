# OCR-RCNN elevator button recognition (ROS 1 service + KCF tracker), CPU only.
#
#   docker build -t button_recognition:demo .
#   docker run --rm --init -e NVIDIA_VISIBLE_DEVICES=void -v <out>:/out button_recognition:demo
#
# The model (206 MB, authors' public Google Drive link, no licence stated) is
# not in the image: it is downloaded at run time, or taken from a mounted
# folder: -v <dir with frozen_inference_graph.pb>:/model
# Add "-e MODE=video" for the authors' unmodified tracker launch on the bundled
# video (757 frames, 76 inferences: hours on a CPU), or "-e MODE=all" for both.
FROM ros:melodic-ros-base-bionic

# The ROS packages needed are in the base image, so the (end-of-life) ROS apt
# source is not used.
RUN rm -f /etc/apt/sources.list.d/ros* \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl ffmpeg imagemagick libopencv-dev \
      python-matplotlib python-pil python-pip python-setuptools python-six \
      python-tk python-wheel xauth xdotool xvfb \
 && rm -rf /var/lib/apt/lists/*

# TensorFlow of the README; last OpenCV 3.4 contrib wheels for Python 2.7.
RUN pip2 install --no-cache-dir \
      "numpy==1.16.6" "protobuf==3.17.3" "tensorflow==1.4.1" \
      "opencv-contrib-python==3.4.2.17"

RUN useradd -m -u 1000 demo && mkdir -p /ws /out /model \
 && chown demo:demo /ws /out /model
USER demo
WORKDIR /ws
COPY --chown=demo:demo src /ws/src
# src/CMakeLists.txt is the usual catkin symlink, here to /opt/ros/indigo;
# catkin_make replaces it with one to the installed ROS version.
RUN . /opt/ros/melodic/setup.sh && catkin_make -j2 \
 && ln -s /model /ws/src/button_recognition/ocr_rcnn_model
COPY --chown=demo:demo docker /ws/docker
CMD ["bash", "/ws/docker/run_demo.sh"]
