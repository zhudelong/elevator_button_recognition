#!/usr/bin/env python2
"""Send the bundled test images to the authors' service; save raw detections."""
import json
import os
import sys

import rospy
from button_recognition.srv import recog_server
from sensor_msgs.msg import CompressedImage

FIELDS = ('x_min', 'y_min', 'x_max', 'y_max', 'score', 'categ',
          'char0', 'char1', 'char2')


def main(image_dir, out_file):
    rospy.init_node('query_service')
    rospy.wait_for_service('recognition_service', timeout=300)
    call = rospy.ServiceProxy('recognition_service', recog_server)
    result = {}
    for idx in range(4):
        name = 'image%d' % idx
        msg = CompressedImage()
        msg.format = 'jpeg'
        with open(os.path.join(image_dir, name + '.jpg'), 'rb') as stream:
            msg.data = stream.read()
        boxes = call(msg).box.data
        result[name] = [dict((f, getattr(b, f)) for f in FIELDS)
                        for b in boxes]
        print('%s: %d boxes' % (name, len(boxes)))
    with open(out_file, 'w') as stream:
        json.dump(result, stream, indent=1, sort_keys=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
