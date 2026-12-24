#!/usr/bin/env python3
"""Local error-image review. Python 3.10+, standard library only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import mimetypes
import re
import secrets
import sqlite3
import threading
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile, ZIP_STORED

CATEGORIES = {
    "1": "Изображение весов", "2": "Номера нет",
    "3": "Номер есть, но не распознан", "4": "Номер обрезан",
}
FOLDERS = {"1": "1_scales", "2": "2_no_number", "3": "3_not_recognized", "4": "4_cut_number"}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}


def day_for(value, tz):
    if not value:
        return "unknown_date"
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return (dt.replace(tzinfo=tz) if dt.tzinfo is None else dt.astimezone(tz)).date().isoformat()
    except (ValueError, TypeError):
        return "unknown_date"


class Review:
    def __init__(self, source: Path, tz=timezone(timedelta(hours=10))):
        self.source = source.resolve(strict=True)
        if not self.source.is_dir():
            raise ValueError("Source must be a directory")
        self.tz = tz
        self.work = self.source / ".error_review"
        self.work.mkdir(exist_ok=True)
        self.db = self.work / "reviews.sqlite3"
        self.lock = threading.Lock()
        self.job = None
        self.items = []
        self.media = {}
        self.scan_warnings = []
        with self.connect() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS reviews (id TEXT PRIMARY KEY, category TEXT NOT NULL, updated_at TEXT NOT NULL)")
        self.scan()
        self.by_id = {item["id"]: item for item in self.items}

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.db, timeout=30)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def allowed(self, path):
        return path.is_file() and path.resolve().is_relative_to(self.source) and not path.resolve().is_relative_to(self.work)

    def scan(self):
        files = sorted((p for p in self.source.rglob("*") if self.allowed(p)), key=lambda p: p.as_posix())
        images = [p for p in files if p.suffix.lower() in EXTENSIONS]
        claimed = set()

        def append(key, originals, crops, meta, details=None, warning=""):
            paths = originals + crops
            if not paths:
                self.scan_warnings.append(f"Нет изображения: {key}")
                return
            uid = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
            image_urls = []
            for index, path in enumerate(paths):
                media_id = f"{uid}_{index}"
                self.media[media_id] = path
                image_urls.append({"url": f"/media/{media_id}", "name": path.name,
                                   "kind": "original" if path in originals else "crop"})
            self.items.append({"id": uid, "key": key, "day": day_for(meta.get("created_at"), self.tz),
                               "filename": str(meta.get("filename") or paths[0].name),
                               "images": image_urls, "meta": meta, "warning": warning,
                               "paths": paths, "details": details})

        image_dirs = defaultdict(list)
        for path in images:
            image_dirs[path.parent].append(path)
        for details in (p for p in files if p.name == "details.json"):
            try:
                meta = json.loads(details.read_text(encoding="utf-8-sig"))
                if not isinstance(meta, dict):
                    raise ValueError("details.json must contain an object")
                warning = ""
            except (ValueError, OSError) as exc:
                meta, warning = {}, f"Не удалось прочитать details.json: {exc}"
            nearby = image_dirs[details.parent]
            originals = [p for p in nearby if p.stem.lower() != "crop"]
            crops = [p for p in nearby if p.stem.lower() == "crop"]
            claimed.update(nearby)
            append(details.relative_to(self.source).as_posix(), originals, crops, meta, details, warning)
        for path in images:
            if path not in claimed:
                append(path.relative_to(self.source).as_posix(), [path], [], {},
                       warning="Нет details.json: дата неизвестна, дата файла не используется.")
        self.items.sort(key=lambda i: (i["day"], i["key"]))

    def reviews(self):
        with self.connect() as conn:
            return {row[0]: {"category": row[1], "updated_at": row[2]} for row in conn.execute("SELECT id, category, updated_at FROM reviews")}

    def save(self, uid, category):
        if uid not in self.by_id or category not in (*CATEGORIES, ""):
            raise ValueError("Unknown record or category")
        with self.connect() as conn:
            if category:
                conn.execute("INSERT INTO reviews VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE SET category=excluded.category, updated_at=excluded.updated_at",
                             (uid, category, datetime.now(timezone.utc).isoformat()))
            else:
                conn.execute("DELETE FROM reviews WHERE id=?", (uid,))

    def catalog(self):
        reviews = self.reviews()
        return {"items": [{**{k: v for k, v in i.items() if k not in {"paths", "details"}},
                           "category": reviews.get(i["id"], {}).get("category", "")} for i in self.items],
                "categories": CATEGORIES, "timezone": str(self.tz), "warnings": self.scan_warnings}

    def statistics(self, reviews):
        days = defaultdict(Counter)
        for item in self.items:
            category = reviews.get(item["id"], {}).get("category", "")
            days[item["day"]][category or "unreviewed"] += 1
        rows = []
        totals = Counter()
        for day, counts in sorted(days.items()):
            totals.update(counts)
            rows.append(self.stat_row(day, counts))
        return rows + [self.stat_row("TOTAL", totals)]

    @staticmethod
    def stat_row(day, counts):
        total = sum(counts.values())
        reviewed = total - counts["unreviewed"]
        row = {"day": day, "total": total, "reviewed": reviewed, "unreviewed": counts["unreviewed"]}
        for category in CATEGORIES:
            row[f"category_{category}"] = counts[category]
            row[f"category_{category}_percent_of_reviewed"] = round(100 * counts[category] / reviewed, 2) if reviewed else 0
        return row

    def start_export(self, include_unreviewed=False):
        with self.lock:
            if self.job and self.job["status"] == "running":
                raise ValueError("Экспорт уже выполняется")
            snapshot = self.reviews()
            token = secrets.token_hex(8)
            self.job = {"id": token, "status": "running", "done": 0, "total": sum(
                bool(snapshot.get(i["id"])) or include_unreviewed for i in self.items)}
            threading.Thread(target=self.export, args=(token, snapshot, include_unreviewed), daemon=True).start()
            return dict(self.job)

    def export(self, token, snapshot, include_unreviewed):
        exports = self.work / "exports"
        exports.mkdir(exist_ok=True)
        destination = exports / f"errors_{token}.zip"
        partial = destination.with_suffix(".partial")
        try:
            with ZipFile(partial, "w", ZIP_STORED, allowZip64=True) as archive:
                manifest = []
                for item in self.items:
                    review = snapshot.get(item["id"], {})
                    category = review.get("category", "")
                    if not category and not include_unreviewed:
                        continue
                    base = f"{item['day']}/{FOLDERS.get(category, '0_unreviewed')}/{item['id']}"
                    for path in item["paths"]:
                        if not self.allowed(path):
                            raise ValueError(f"Изображение удалено или перемещено: {path.name}")
                        archive.write(path, f"{base}/{path.name}")
                    if item["details"]:
                        if not self.allowed(item["details"]):
                            raise ValueError("Исходный details.json удалён или перемещён")
                        archive.write(item["details"], f"{base}/details.json")
                    else:
                        archive.writestr(f"{base}/details.json", "{}")
                    annotation = {"id": item["id"], "source": item["key"], "filename": item["filename"],
                                  "day": item["day"], "category": category,
                                  "category_name": CATEGORIES.get(category, "Не проверено"),
                                  "updated_at": review.get("updated_at", ""), **review}
                    archive.writestr(f"{base}/review.json", json.dumps(annotation, ensure_ascii=False, indent=2))
                    manifest.append(annotation)
                    with self.lock:
                        self.job["done"] += 1
                stats = self.statistics(snapshot)
                self.write_csv(archive, "statistics.csv", stats)
                self.write_csv(archive, "manifest.csv", manifest)
                archive.writestr("statistics.json", json.dumps({"timezone": str(self.tz), "categories": CATEGORIES,
                    "rows": stats, "include_unreviewed": include_unreviewed,
                    "exported_records": len(manifest), "note": "Статистика по всем записям. Проценты среди проверенных."}, ensure_ascii=False, indent=2))
            partial.replace(destination)
            with self.lock:
                self.job.update(status="complete", url=f"/export/{token}", path=str(destination))
        except Exception as exc:
            partial.unlink(missing_ok=True)
            with self.lock:
                self.job.update(status="error", error=str(exc))

    @staticmethod
    def write_csv(archive, name, rows):
        output = io.StringIO(newline="")
        if rows:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                # Prevent spreadsheet formula evaluation in filenames / source paths.
                writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
                                 for k, v in row.items()})
        archive.writestr(name, output.getvalue().encode("utf-8-sig"))


def make_handler(review):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, value, code=200):
            data = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def file(self, path, attachment=False):
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("X-Content-Type-Options", "nosniff")
            if attachment:
                self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
            self.end_headers()
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    self.wfile.write(block)

        def valid_host(self):
            return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

        def do_GET(self):
            if not self.valid_host():
                return self.reply({"error": "Use localhost or an SSH tunnel"}, 403)
            route = urlsplit(self.path).path
            try:
                if route == "/":
                    return self.file(Path(__file__).with_name("error_review.html"))
                if route == "/api/catalog":
                    return self.reply(review.catalog())
                if route == "/api/export":
                    with review.lock:
                        return self.reply(review.job or {"status": "idle"})
                if route.startswith("/media/"):
                    path = review.media.get(route.removeprefix("/media/"))
                    if path and review.allowed(path):
                        return self.file(path)
                if route.startswith("/export/"):
                    token = route.removeprefix("/export/")
                    if re.fullmatch(r"[a-f0-9]{16}", token):
                        path = review.work / "exports" / f"errors_{token}.zip"
                        if path.is_file():
                            return self.file(path, attachment=True)
                return self.reply({"error": "Not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            origin = self.headers.get("Origin")
            if not self.valid_host() or (origin and origin != f"http://{self.headers.get('Host')}"):
                return self.reply({"error": "Invalid origin"}, 403)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError("Invalid payload size")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected object")
                if self.path == "/api/review":
                    review.save(body.get("id"), body.get("category"))
                    return self.reply({"ok": True})
                if self.path == "/api/export":
                    return self.reply(review.start_export(body.get("include_unreviewed") is True))
                return self.reply({"error": "Not found"}, 404)
            except (ValueError, TypeError) as exc:
                return self.reply({"error": str(exc)}, 400)
            except Exception as exc:
                return self.reply({"error": str(exc)}, 500)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Unpacked recognition_failures export")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--utc-offset", default="+10:00", help="Day boundaries, default Vladivostok +10:00")
    args = parser.parse_args()
    if not re.fullmatch(r"[+-](?:0\d|1\d|2[0-3]):[0-5]\d", args.utc_offset):
        parser.error("--utc-offset must be +HH:MM or -HH:MM")
    hours, minutes = map(int, args.utc_offset[1:].split(":"))
    tz = timezone(timedelta(minutes=(hours * 60 + minutes) * (-1 if args.utc_offset[0] == "-" else 1)))
    review = Review(args.source, tz)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(review))
    print(f"Records: {len(review.items)}; unknown dates: {sum(i['day'] == 'unknown_date' for i in review.items)}", flush=True)
    print(f"Open http://127.0.0.1:{server.server_port} | State: {review.db}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
