#!/usr/bin/env python3
"""parse -Rpass-analysis=kernel-resource-usage remarks -> {kernel: dict}"""
import re, sys, json
def parse(path):
    out, cur = {}, None
    for line in open(path, errors='replace'):
        m = re.search(r':\d+:\d+: (Function Name: .*|\s+[A-Za-z][^:]*: .*)$', line.rstrip())
        if not m: continue
        body = m.group(1).strip()
        if body.startswith('Function Name: '):
            cur = body.split(': ', 1)[1].strip(); out[cur] = {}
        elif cur and ': ' in body:
            k, v = body.split(': ', 1)
            out[cur][k.strip()] = v.strip()
    return out
if __name__ == '__main__':
    json.dump(parse(sys.argv[1]), open(sys.argv[2], 'w'))
