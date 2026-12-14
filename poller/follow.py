#!/usr/bin/env python3
"""Keeps a second copy of the site fresh from data that another poller already writes.

The dashboard branch is served beside the main site. Only one poller reads W&B (the one of the main
checkout); this script watches its data folder and rebuilds this checkout when a run changes, and
copies the feed file when only the read time changed. It never talks to W&B and needs no key.

    PWW_DATA=/data/gui/monitor/data python3 poller/follow.py [--every 20]
"""
import argparse
import glob
import os
import shutil
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('PWW_DATA') or os.path.join(ROOT, 'data')


def stamp(paths):
    out = []
    for p in sorted(paths):
        try:
            s = os.stat(p)
            out.append((p, s.st_mtime_ns, s.st_size))
        except OSError:
            pass
    return tuple(out)


def runs():
    return stamp([os.path.join(DATA, 'index.json'), os.path.join(DATA, 'workers.json')] + glob.glob(os.path.join(DATA, 'runs', '*.json')) + glob.glob(os.path.join(DATA, 'power', '*.json')))


def build():
    r = subprocess.run(['node', os.path.join(ROOT, 'build.mjs')], cwd=ROOT, capture_output=True, text=True, timeout=300,
                       env={**os.environ, 'PWW_DATA': DATA})
    print((r.stdout or r.stderr).strip()[-300:], flush=True)
    return r.returncode == 0


def publish_feed():
    src, dst = os.path.join(DATA, 'feed.json'), os.path.join(ROOT, 'dist', 'feed.json')
    if os.path.isfile(src) and os.path.isdir(os.path.dirname(dst)):
        shutil.copyfile(src, dst + '.tmp')
        os.replace(dst + '.tmp', dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--every', type=int, default=20, help='seconds between looks at the data folder')
    a = ap.parse_args()
    seen_runs, seen_feed = None, None
    while True:
        now_runs, now_feed = runs(), stamp([os.path.join(DATA, 'feed.json')])
        try:
            if now_runs != seen_runs or not os.path.isdir(os.path.join(ROOT, 'dist')):
                if build():
                    seen_runs, seen_feed = now_runs, now_feed
            elif now_feed != seen_feed:
                publish_feed()
                seen_feed = now_feed
        except Exception as e:  # a half-written file or a slow build: try again at the next look
            print(f'follow: {e}', flush=True)
        time.sleep(a.every)


if __name__ == '__main__':
    main()
