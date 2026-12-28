#!/usr/bin/env python2
"""Score saved detections against the hand labels in labels.json."""
from __future__ import print_function

import json
import os
import sys

import cv2

# Copy of text_coding in button_tracker.py (keys there are index + 1).
CODING = ('1 2 < > 3 ! 4 blur 5 hazy 6 7 8 special 0 alarm 9 G B up down call '
          'L star P - M stop U D R A C S E F O K H N T V I Z J X').split()


def text(det):
    chars = [det['char0'], det['char1'], det['char2']]
    return ''.join(CODING[c] for c in chars if c != len(CODING))


def inside(det, x, y):
    return (det['x_min'] <= x <= det['x_max']
            and det['y_min'] <= y <= det['y_max'])


def match(dets, labels):
    """One-to-one: best score first, nearest free label centre in the box."""
    found, rest = {}, []
    for det in sorted(dets, key=lambda d: -d['score']):
        free = [i for i, lab in enumerate(labels)
                if i not in found and inside(det, lab[1], lab[2])]
        if not free:
            rest.append(det)
            continue
        cx = (det['x_min'] + det['x_max']) / 2.0
        cy = (det['y_min'] + det['y_max']) / 2.0
        found[min(free, key=lambda i: (labels[i][1] - cx) ** 2
                  + (labels[i][2] - cy) ** 2)] = det
    return found, rest


def draw(image_file, dets, out_file):
    img = cv2.imread(image_file)
    for det in dets:
        cv2.rectangle(img, (det['x_min'], det['y_min']),
                      (det['x_max'], det['y_max']), (0, 255, 0), 3)
        cv2.putText(img, text(det), (det['x_min'] + 4, det['y_max'] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imwrite(out_file, img)


def main(det_file, label_file, image_dir, out_dir):
    with open(det_file) as stream:
        dets = json.load(stream)
    with open(label_file) as stream:
        ref = json.load(stream)
    tot = dict(n=0, hit=0, fp=0, ok=0, pub=0, pub_n=0, sharp=0, sharp_n=0)
    for name in sorted(ref['labels']):
        labels = ref['labels'][name]
        found, rest = match(dets[name], labels)
        lamps = ref['neutral'].get(name, [])
        neutral = [d for d in rest if any(inside(d, *p) for p in lamps)]
        n_fp = len(rest) - len(neutral)
        read = [text(found[i]) if i in found else None
                for i in range(len(labels))]
        wrong = [(str(lab[0]), str(r)) for lab, r in zip(labels, read)
                 if r != lab[0]]
        n_ok = len(labels) - len(wrong)
        line = ('%s: labelled %d, detected %d, false pos. %d, neutral %d, '
                'strings right %d' % (name, len(labels), len(found), n_fp,
                                      len(neutral), n_ok))
        pub = ref['published'].get(name)
        if pub:
            differ = [(str(lab[0]), 'published ' + str(p), 'here ' + str(r))
                      for lab, p, r in zip(labels, pub, read) if p != r]
            line += ', published right %d, same as published %d' % (
                sum(p == lab[0] for p, lab in zip(pub, labels)),
                len(pub) - len(differ))
            tot['pub'] += len(pub) - len(differ)
            tot['pub_n'] += len(pub)
        print(line)
        print('   wrong (label, read):', wrong)
        if pub:
            print('   differs from published:', differ)
        for key, val in (('n', len(labels)), ('hit', len(found)),
                         ('fp', n_fp), ('ok', n_ok)):
            tot[key] += val
        if name != 'image1':
            tot['sharp'] += n_ok
            tot['sharp_n'] += len(labels)
        draw(os.path.join(image_dir, name + '.jpg'), dets[name],
             os.path.join(out_dir, name + '_detections.jpg'))
    recall = 100.0 * tot['hit'] / tot['n']
    precision = 100.0 * tot['hit'] / max(1, tot['hit'] + tot['fp'])
    same = 100.0 * tot['pub'] / tot['pub_n']
    sharp = 100.0 * tot['sharp'] / tot['sharp_n']
    print('[demo] C1 detection: recall %.1f %% (%d/%d), precision %.1f %%'
          % (recall, tot['hit'], tot['n'], precision))
    print('[demo] C2 same strings as published pictures: %.1f %% (%d/%d)'
          % (same, tot['pub'], tot['pub_n']))
    print('[demo] C3 string accuracy, sharp images: %.1f %% (%d/%d); '
          'all four: %.1f %% (%d/%d)'
          % (sharp, tot['sharp'], tot['sharp_n'],
             100.0 * tot['ok'] / tot['n'], tot['ok'], tot['n']))
    good = recall >= 95 and precision >= 90 and same >= 90 and sharp >= 85
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:5]))
