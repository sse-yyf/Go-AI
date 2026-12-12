"""Download the authors' PAGE release from their public OneDrive share.

Run from the project root. The 13 split ZIP volumes store the same ownership
arrays that the authors also provide individually. Keep the volumes together.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


SHARE = "https://1drv.ms/f/c/00e43bb993868a27/IgAnioaTuTvkIIAArw8FAAAAAWNabecQcimCVwuHXxpvoqY?e=TRlXdZ"
PERSONAL = "/personal/00e43bb993868a27"
SITE = "https://onedrive.live.com" + PERSONAL
FOLDER = PERSONAL + "/Documents/PAGE"
DEST = Path("data/raw/go_pro/PAGE")
LOCAL = threading.local()


def session():
    if not hasattr(LOCAL, "session"):
        client = requests.Session()
        client.get(SHARE, timeout=45).raise_for_status()
        LOCAL.session = client
    return LOCAL.session


def file_list():
    files = []
    for subdir in ("", "zip"):
        folder = FOLDER + ("/" + subdir if subdir else "")
        url = SITE + "/_api/web/GetFolderByServerRelativeUrl('" + folder + "')/Files"
        response = session().get(url, params={"$select": "Name,Length"},
                                 headers={"Accept": "application/json;odata=nometadata"}, timeout=45)
        response.raise_for_status()
        for item in response.json()["value"]:
            name = item["Name"]
            if Path(name).name != name or name in (".", ".."):
                raise ValueError("Unexpected filename")
            files.append((Path(subdir) / name, int(item["Length"])))
    return sorted(files, key=lambda x: (len(x[0].parts), x[1], x[0]))


def fetch(item):
    relative, size = item
    target = DEST / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.stat().st_size != size:
            raise ValueError(f"Existing file has unexpected size: {target}")
        return
    partial = target.with_name(target.name + ".part")
    failures = 0
    while True:
        start = partial.stat().st_size if partial.exists() else 0
        if start == size:
            partial.replace(target)
            print(f"Completed {relative}: {size:,} bytes", flush=True)
            return
        if start > size:
            raise ValueError(f"Partial file exceeds source length: {partial}")
        end = min(start + 128 * 1024**2, size) - 1
        try:
            with session().get(SITE + "/_layouts/15/download.aspx",
                               params={"SourceUrl": FOLDER + "/" + relative.as_posix()},
                               headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                               timeout=(30, 90), stream=True) as response:
                response.raise_for_status()
                if (response.status_code != 206 or
                        response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"):
                    raise ValueError(f"Unexpected byte range for {relative}")
                with partial.open("ab") as output:
                    for block in response.iter_content(1024**2):
                        output.write(block)
            if partial.stat().st_size != end + 1:
                raise requests.exceptions.ChunkedEncodingError(f"Incomplete range for {relative}")
            failures = 0
        except requests.RequestException as error:
            failures += 1
            print(f"Retry {relative}: {type(error).__name__}", flush=True)
            if failures >= 6:
                raise
            if hasattr(LOCAL, "session"):
                LOCAL.session.close()
                del LOCAL.session
            time.sleep(min(2**failures, 30))


if __name__ == "__main__":
    files = file_list()
    print(f"{len(files)} files, {sum(size for _, size in files):,} bytes", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, files))
