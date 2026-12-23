docker compose exec -T admin python - <<'PY'
import json
import mimetypes
from zipfile import ZipFile, ZIP_STORED
from psycopg.rows import dict_row
from app.storage.postgres import db_conn

path = "/app/dashboard_data/recognition_failures.zip"
count = 0

with db_conn(row_factory=dict_row) as conn:
    with ZipFile(path, "w", ZIP_STORED) as archive:
        with conn.cursor(name="export_failures") as cursor:
            cursor.execute("SELECT * FROM recognition_failures ORDER BY id")
            for row in cursor:
                folder = str(row["id"])
                for field, mime_field, name in (
                    ("image_bytes", "image_mime", "original"),
                    ("crop_image_bytes", "crop_image_mime", "crop"),
                ):
                    data = row.pop(field, None)
                    if data:
                        ext = mimetypes.guess_extension(
                            row.get(mime_field) or "application/octet-stream"
                        ) or ".bin"
                        archive.writestr(f"{folder}/{name}{ext}", bytes(data))

                archive.writestr(
                    f"{folder}/details.json",
                    json.dumps(row, ensure_ascii=False, indent=2, default=str)
                )
                count += 1

print(f"Exported: {count} records")
PY
