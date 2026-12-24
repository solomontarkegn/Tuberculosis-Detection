"""Download the TBX11K archive (about 3.3 GB) and extract the labelled part.

Safe to run again: an interrupted download resumes, and finished steps are skipped.
"""
import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://drive.usercontent.google.com/download"
       "?id=1r-oNYTPiPCOUzSjChjCIYTdkjBTugqxR&export=download&confirm=t")
# Unlabelled official test images (imgs/test) and other datasets (imgs/extra) are left out.
KEEP = ("TBX11K/imgs/health/", "TBX11K/imgs/sick/", "TBX11K/imgs/tb/",
        "TBX11K/lists/", "TBX11K/annotations/", "TBX11K/README.md")


def download(zip_path):
    if zip_path.exists():
        print(f"Archive already downloaded: {zip_path}")
        return
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    part = zip_path.with_name(zip_path.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(URL, headers={"Range": f"bytes={done}-"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content_range = response.headers.get("Content-Range")
        if response.status != 206 or not content_range:
            raise RuntimeError("Google Drive did not send the file (download limit reached?). Try again later.")
        total = int(content_range.split("/")[1])
        next_report = done
        with open(part, "ab") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if done >= next_report:
                    print(f"{done / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
                    next_report += 200_000_000
    if done != total:
        raise RuntimeError("Download interrupted. Run again to resume.")
    part.rename(zip_path)


def extract(zip_path, out_dir):
    marker = out_dir / "TBX11K" / ".extracted"
    if marker.exists():
        print(f"Already extracted: {out_dir / 'TBX11K'}")
        return
    with zipfile.ZipFile(zip_path) as archive:
        members = [n for n in archive.namelist() if n.startswith(KEEP)]
        print(f"Extracting {len(members)} entries to {out_dir} ...", flush=True)
        archive.extractall(out_dir, members)
    marker.touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path("data/TBX11K.zip"), help="where to keep the archive")
    parser.add_argument("--out", type=Path, default=Path("data"), help="folder that will contain TBX11K/")
    args = parser.parse_args()

    if not (args.out / "TBX11K" / ".extracted").exists():
        download(args.zip)
        print(f"Free space at destination: {shutil.disk_usage(args.zip.parent).free / 1e9:.0f} GB")
    extract(args.zip, args.out)


if __name__ == "__main__":
    main()
