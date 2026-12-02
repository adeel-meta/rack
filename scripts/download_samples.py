#!/usr/bin/env python3
"""Download a small sample of openly-licensed gym images from Wikimedia Commons.

Queries the Commons API for gym/dumbbell/leg-press/smith-machine photos and
downloads 800px thumbnails into data/samples/. Writes data/samples/MANIFEST.json
with the exact source URL, title, author and license of every image.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "data", "samples")
os.makedirs(OUT, exist_ok=True)

QUERIES = [
    ("dumbbell rack", 14),
    ("dumbbells gym", 12),
    ("leg press machine", 12),
    ("smith machine gym", 12),
]
MAX_IMAGES = 50
API = "https://commons.wikimedia.org/w/api.php"


def api(params):
    q = urllib.parse.urlencode(params)
    req = urllib.request.Request(API + "?" + q, headers={"User-Agent": "all-rack-baseline/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def search(query, limit):
    d = api({
        "action": "query", "format": "json",
        "generator": "search", "gsrsearch": query, "gsrnamespace": "6",
        "gsrlimit": str(limit * 2),  # over-fetch; we dedupe
        "prop": "imageinfo",
        "iiprop": "url|extmetadata", "iiurlwidth": "800",
    })
    out = []
    for p in (d.get("query") or {}).get("pages", {}).values():
        ii = (p.get("imageinfo") or [{}])[0]
        if not ii.get("thumburl"):
            continue
        em = ii.get("extmetadata") or {}
        out.append({
            "title": p["title"],
            "url": ii["thumburl"],
            "file_url": ii.get("url", ""),
            "author": (em.get("Artist") or {}).get("value", ""),
            "license": (em.get("LicenseShortName") or {}).get("value", ""),
            "query": query,
        })
    return out


def main():
    seen, manifest, n = set(), [], 0
    for query, want in QUERIES:
        for item in search(query, want):
            if n >= MAX_IMAGES or len([m for m in manifest if m["query"] == query]) >= want:
                break
            if item["file_url"] in seen:
                continue
            seen.add(item["file_url"])
            fname = "sample_%02d.jpg" % (n + 1)
            dest = os.path.join(OUT, fname)
            try:
                req = urllib.request.Request(item["url"], headers={"User-Agent": "all-rack-baseline/1.0"})
                with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                    f.write(r.read())
            except Exception as e:
                print("skip %s: %s" % (item["title"], e), file=sys.stderr)
                continue
            item["local_file"] = fname
            item["bytes"] = os.path.getsize(dest)
            manifest.append(item)
            n += 1
            print("saved", fname, item["title"][:60])
            time.sleep(0.3)
    with open(os.path.join(OUT, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    total = sum(m["bytes"] for m in manifest)
    print("total images: %d, total bytes: %d (%.1f MB)" % (len(manifest), total, total / 1e6))


if __name__ == "__main__":
    main()
