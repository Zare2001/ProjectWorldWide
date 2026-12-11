"""Minimal W&B GraphQL client (standard library only). The key is read from a file that only the
owner can read; it is never printed, logged or written anywhere else."""
import base64
import json
import os
import urllib.request

ENV = os.path.expanduser('~/.config/pww-monitor/wandb.env')
API = 'https://api.forge.coreweave.com/graphql'


def settings():
    out = {}
    with open(ENV) as f:
        for line in f:
            if '=' in line and not line.lstrip().startswith('#'):
                k, v = line.strip().split('=', 1)
                out[k] = v
    return out


def gql(query, variables=None, timeout=40):
    cfg = settings()
    auth = base64.b64encode(('api:' + cfg['WANDB_API_KEY']).encode()).decode()
    req = urllib.request.Request(API, data=json.dumps({'query': query, 'variables': variables or {}}).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': 'Basic ' + auth,
                                          'User-Agent': 'pww-monitor-poller'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.load(r)
    if body.get('errors'):
        raise RuntimeError('W&B: ' + '; '.join(e.get('message', '?') for e in body['errors'])[:300])
    return body['data']
