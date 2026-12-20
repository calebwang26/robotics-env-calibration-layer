"""The product pages for Set 4 of the protocol: every page text an earlier
run (B9 part 2, the YCB search evaluation) sent to its extractor for the ten
packaged foods & two cleaners.

Those pages sit in that run's on-disk cache (git-ignored, so pass its
folder). Nothing is fetched here. A page is identified by its URL; the
object it was fetched for comes from the run's trace files.
"""

import glob
import hashlib
import json
import os
import re

# The ten packaged foods & two cleaners of the YCB set, by trace file name.
OBJECTS = ("001_chips_can", "002_master_chef_can", "003_cracker_box", "004_sugar_box",
           "005_tomato_soup_can", "006_mustard_bottle", "007_tuna_fish_can",
           "008_pudding_box", "009_gelatin_box", "010_potted_meat_can",
           "021_bleach_cleanser", "022_windex_bottle")
MIN_CHARS = 500      # shorter "pages" are robot checks & error stubs
N_READ = 20          # how many pages I read myself

_PROMPT = re.compile(r"Page URL: (.*)\nPage title: (.*)\n\nPage text:\n<page>\n(.*)\n</page>",
                     re.S)


def collect(run_dir):
    """[{url, title, text, objects}] sorted by URL: one copy per URL (the
    longest), at least MIN_CHARS long, fetched for one of OBJECTS."""
    pages = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "search_cache", "extract", "*.json"))):
        with open(path, encoding="utf-8") as f:
            prompt = json.load(f)["request"]["messages"][0]["content"]
        m = _PROMPT.search(prompt) if isinstance(prompt, str) else None
        if not m:
            continue
        url, title, text = m.group(1).strip(), m.group(2).strip(), m.group(3)
        if url not in pages or len(text) > len(pages[url][1]):
            pages[url] = (title, text)
    fetched_for = {}
    for folder in ("traces", "traces_8f6897d"):
        for path in glob.glob(os.path.join(run_dir, folder, "*.txt")):
            name = os.path.basename(path)[:-4]
            with open(path, encoding="utf-8") as f:
                for url in re.findall(r"https?://\S+", f.read()):
                    fetched_for.setdefault(url.rstrip(".,)"), set()).add(name)
    out = []
    for url, (title, text) in sorted(pages.items()):
        objects = sorted(o for o in fetched_for.get(url, ()) if o in OBJECTS)
        if objects and len(text) >= MIN_CHARS:
            out.append({"url": url, "title": title, "text": text, "objects": objects})
    return out


def url_hash(url):
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def read_sample(pages, n=N_READ):
    """The n pages with the smallest URL hash: a fixed, arbitrary pick."""
    return sorted(pages, key=lambda p: url_hash(p["url"]))[:n]
