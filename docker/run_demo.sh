#!/usr/bin/env bash
# Headless demo. MODE=images (default) | video | all. Results go to $OUT_DIR.
set -u
MODE="${MODE:-images}"
OUT="${OUT_DIR:-/out}"
MODEL=/model/frozen_inference_graph.pb
SHA=2499dfc77422b37016c6c6219f63eef28e93acbac07ff5adb547cb7ae4c050a7
DRIVE_ID=1SM3p5NW6k2R04Bn72T1veE8hJSNnbvzf
SAMPLES=/ws/src/button_tracker/test_samples
status=0

if [ ! -s "$MODEL" ]; then
  echo "[demo] downloading the authors' model (206 MB)"
  curl -fsSL --retry 3 --max-time 1800 -o "$MODEL" \
    "https://drive.usercontent.google.com/download?id=${DRIVE_ID}&export=download&confirm=t"
fi
echo "$SHA  $MODEL" | sha256sum -c - || { echo "[demo] RESULT: FAIL (model)"; exit 1; }

set +u
source /ws/devel/setup.bash
set -u
export ROS_LOG_DIR="${ROS_LOG_DIR:-$(mktemp -d)}" DISPLAY=:99 QT_X11_NO_MITSHM=1
Xvfb :99 -screen 0 1920x1080x24 >"$OUT/xvfb.log" 2>&1 &
xvfb_pid=$!
# Authors' launch file, unmodified; it also starts the ROS master.
PYTHONUNBUFFERED=1 roslaunch button_recognition button_recognition.launch >"$OUT/service.log" 2>&1 &
service_pid=$!
trap 'kill "$service_pid" "$xvfb_pid" 2>/dev/null; wait 2>/dev/null' EXIT

calls() { grep -c "Recognition finished" "$OUT/service.log"; }

for _ in $(seq 60); do rosservice list 2>/dev/null | grep -q recognition_service && break; sleep 3; done

if [ "$MODE" != video ]; then
  timeout 900 python2 /ws/docker/query_service.py "$SAMPLES" "$OUT/detections.json" || status=1
  python2 /ws/docker/evaluate.py "$OUT/detections.json" /ws/docker/labels.json "$SAMPLES" "$OUT" || status=1

  echo "[demo] authors' tracker node, image mode"
  before=$(calls)
  timeout 900 roslaunch /ws/docker/tracker_images.launch >"$OUT/tracker_images.log" 2>&1 &
  tracker_pid=$!
  for _ in $(seq 280); do
    xdotool search --name '^image_3$' >/dev/null 2>&1 && break
    kill -0 "$tracker_pid" 2>/dev/null || break
    sleep 3
  done
  sleep 3
  shown=0
  for i in 0 1 2 3; do
    win=$(xdotool search --name "^image_$i\$" 2>/dev/null | tail -1)
    [ -n "$win" ] || continue
    xdotool windowraise "$win"; sleep 1
    import -window "$win" "$OUT/tracker_image_$i.jpg" && shown=$((shown + 1))
  done
  # The node waits for a key press in cv2.waitKey(0).
  [ -n "${win:-}" ] && xdotool windowfocus "$win" key --window "$win" space
  for _ in $(seq 10); do kill -0 "$tracker_pid" 2>/dev/null || break; sleep 1; done
  grep -h "Process Finished" "$OUT/tracker_images.log"
  kill "$tracker_pid" 2>/dev/null; wait "$tracker_pid" 2>/dev/null
  echo "[demo] C4 image mode: $(( $(calls) - before )) service calls, $shown/4 windows shown"
  [ "$shown" -eq 4 ] || status=1
fi

if [ "$MODE" != images ]; then
  echo "[demo] authors' button_tracker.launch, video mode (unmodified)"
  before=$(calls)
  ffmpeg -loglevel error -y -f x11grab -framerate 1 -video_size 960x540 -i :99 \
    -c:v libx264 -pix_fmt yuv420p "$OUT/tracker_video.mp4" </dev/null &
  grab_pid=$!
  timeout "${VIDEO_TIMEOUT:-14400}" roslaunch button_tracker button_tracker.launch >"$OUT/tracker_video.log" 2>&1 &
  tracker_pid=$!
  while kill -0 "$tracker_pid" 2>/dev/null; do
    grep -q "process has \(died\|finished\)" "$OUT/tracker_video.log" && break
    sleep 2
  done
  kill -INT "$grab_pid"; wait "$grab_pid" 2>/dev/null
  kill "$tracker_pid" 2>/dev/null; wait "$tracker_pid" 2>/dev/null
  n=$(( $(calls) - before ))
  tail -n 12 "$OUT/tracker_video.log"
  echo "[demo] C4 video mode: $n service calls (76 = all 757 frames)"
  [ "$n" -eq 76 ] || status=1
fi

if [ "$status" -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit "$status"
