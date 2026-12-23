docker compose exec -T admin python - <<'PY'
import re
from zipfile import ZipFile, ZIP_STORED
from app.storage.postgres import db_conn

path = "/app/dashboard_data/error_images.zip"
with db_conn() as conn, ZipFile(path, "w", ZIP_STORED) as archive:
    with conn.cursor(name="export_errors") as cursor:
        cursor.execute("""
            SELECT id, kind, filename, image_bytes
            FROM recognition_error_samples ORDER BY id
        """)
        count = 0
        for sample_id, kind, filename, data in cursor:
            folder = re.sub(r"[^a-zA-Z0-9_-]", "_", kind)
            name = (filename or "image.jpg").replace("\\", "/").split("/")[-1]
            name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
            archive.writestr(f"{folder}/{sample_id}_{name}", bytes(data))
            count += 1
print(f"Exported: {count} images")
PY
