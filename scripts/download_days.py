"""Download and process the selected adsb.lol days.

Core summer days stay in data/. The two seasonal robustness days are moved to
data/external/ after processing, so config.py does not pick them up as the
test day. Downloads resume, asset sizes are verified against GitHub, and
finished days are skipped on a rerun.
"""

import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
data_directory = project_root / "data"
external_directory = data_directory / "external"

core_days = [
    "2025_07_13", "2025_07_14", "2025_07_15", "2025_07_16", "2025_07_17",
    "2025_07_18", "2025_07_19", "2025_07_20", "2025_07_21", "2025_07_22",
]
external_days = ["2025_01_15", "2025_10_15"]
all_days = core_days + external_days


def release_assets(day):
    dotted = day.replace("_", ".")
    tag = f"v{dotted}-planes-readsb-prod-0"
    url = f"https://api.github.com/repos/adsblol/globe_history_2025/releases/tags/{tag}"
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/vnd.github+json",
                 "User-Agent": "path-prediction-download"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        release = json.load(response)
    return tag, release["html_url"], [
        {"name": asset["name"], "size": asset["size"],
         "url": asset["browser_download_url"]}
        for asset in release["assets"]
    ]


def download_part(asset):
    path = data_directory / asset["name"]
    if path.exists() and path.stat().st_size == asset["size"]:
        print(f"part complete, skipping: {asset['name']}", flush=True)
        return path
    if path.exists() and path.stat().st_size > asset["size"]:
        path.unlink()
    print(f"downloading {asset['name']} ({asset['size'] / 1e9:.2f} GB)", flush=True)
    subprocess.run(
        ["curl", "-L", "--fail", "--retry", "10", "--retry-all-errors",
         "--retry-delay", "5", "--connect-timeout", "30",
         "-C", "-", "-o", str(path), asset["url"]],
        check=True,
    )
    actual = path.stat().st_size
    if actual != asset["size"]:
        raise RuntimeError(f"{asset['name']}: {actual} bytes, expected {asset['size']}")
    print(f"part done: {asset['name']}", flush=True)
    return path


def assemble(day, assets):
    archive = data_directory / f"day_{day}.tar"
    expected = sum(asset["size"] for asset in assets)
    if archive.exists() and archive.stat().st_size == expected:
        print(f"archive complete, skipping assembly: {archive.name}", flush=True)
    else:
        temporary = archive.with_suffix(".tar.partial")
        with open(temporary, "wb") as out:
            for asset in assets:
                with open(data_directory / asset["name"], "rb") as part:
                    shutil.copyfileobj(part, out, length=16 * 1024 * 1024)
        if temporary.stat().st_size != expected:
            raise RuntimeError(f"{archive.name}: assembled size mismatch")
        temporary.replace(archive)
        print(f"archive ready: {archive.name} ({expected / 1e9:.2f} GB)", flush=True)
    for asset in assets:
        (data_directory / asset["name"]).unlink(missing_ok=True)
    return archive


def process(day):
    destination = external_directory if day in external_days else data_directory
    destination.mkdir(parents=True, exist_ok=True)
    tracks = destination / f"tracks_{day}.parquet"
    if tracks.exists():
        print(f"tracks already built, skipping: {day}", flush=True)
        return day

    env = {**os.environ, "PYTHONPATH": str(project_root / "src")}
    if not (data_directory / f"points_{day}.parquet").exists():
        print(f"[{day}] build_day.py", flush=True)
        subprocess.run(
            [sys.executable, "-u", "scripts/build_day.py", day],
            cwd=project_root, env=env, check=True,
        )
    print(f"[{day}] build_tracks.py", flush=True)
    subprocess.run(
        [sys.executable, "-u", "scripts/build_tracks.py", day],
        cwd=project_root, env=env, check=True,
    )

    if day in external_days:
        for name in (f"day_{day}.tar", f"points_{day}.parquet", f"tracks_{day}.parquet"):
            shutil.move(data_directory / name, external_directory / name)
        print(f"[{day}] moved to data/external/", flush=True)
    print(f"[{day}] DONE", flush=True)
    return day


def main():
    data_directory.mkdir(exist_ok=True)
    external_directory.mkdir(exist_ok=True)
    manifest_path = data_directory / "download_manifest.json"
    if manifest_path.exists():
        # Reuse the verified asset list: the unauthenticated GitHub API is
        # rate-limited, and a restart should not need it again.
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assets_by_day = {day: manifest[day]["assets"] for day in all_days}
        print("Reusing", manifest_path, flush=True)
    else:
        manifest = {}
        assets_by_day = {}
        for day in all_days:
            tag, release_url, assets = release_assets(day)
            assets_by_day[day] = assets
            manifest[day] = {
                "kind": "external" if day in external_days else "core",
                "release": tag,
                "release_url": release_url,
                "assets": assets,
                "archive_bytes": sum(asset["size"] for asset in assets),
                "licence": "ODbL 1.0 (adsb.lol contributors)",
            }
            print(day, tag, f"{manifest[day]['archive_bytes'] / 1e9:.2f} GB", flush=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Four part downloads at a time; one day processed at a time, as soon as
    # both of its parts have landed.
    part_owner = {}
    remaining_parts = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as download_pool, \
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as process_pool:
        pending = {}
        for day in all_days:
            destination = external_directory if day in external_days else data_directory
            if (destination / f"tracks_{day}.parquet").exists():
                print(f"already processed, skipping download: {day}", flush=True)
                continue
            archive = destination / f"day_{day}.tar"
            if not archive.exists():
                # An external day whose processing failed last time still has
                # its archive in data/, waiting to be processed and moved.
                archive = data_directory / f"day_{day}.tar"
            expected = manifest[day]["archive_bytes"]
            if archive.exists() and archive.stat().st_size == expected:
                if day in external_days and archive.parent == external_directory:
                    shutil.move(archive, data_directory / archive.name)
                future = process_pool.submit(process, day)
                pending[future] = ("process", day)
                continue
            remaining_parts[day] = len(assets_by_day[day])
            for asset in assets_by_day[day]:
                future = download_pool.submit(download_part, asset)
                pending[future] = ("part", day)
                part_owner[future] = day

        while pending:
            done, _ = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                kind, day = pending.pop(future)
                future.result()  # raise here if a download or process failed
                if kind == "part":
                    remaining_parts[day] -= 1
                    if remaining_parts[day] == 0:
                        assemble(day, assets_by_day[day])
                        process_future = process_pool.submit(process, day)
                        pending[process_future] = ("process", day)

    print("ALL DAYS DONE", flush=True)
    for day in all_days:
        destination = external_directory if day in external_days else data_directory
        for name in (f"day_{day}.tar", f"points_{day}.parquet", f"tracks_{day}.parquet"):
            path = destination / name
            print(day, name, f"{path.stat().st_size / 1e6:.1f} MB" if path.exists() else "MISSING")


if __name__ == "__main__":
    main()
