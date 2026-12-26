import shutil
import uuid
from pathlib import Path

# Папка, в которой нужно искать фотографии
source_dir = Path(r"D:\Photos")

# Папка, в которую будут выгружаться фотографии
output_dir = Path(r"D:\Collected_Photos")

output_dir.mkdir(parents=True, exist_ok=True)

count = 0

for file in source_dir.rglob("original.jpeg"):
    if not file.is_file():
        continue

    # Генерация уникального имени
    new_name = f"{uuid.uuid4().hex}.jpeg"
    destination = output_dir / new_name

    while destination.exists():
        new_name = f"{uuid.uuid4().hex}.jpeg"
        destination = output_dir / new_name

    shutil.copy2(file, destination)

    count += 1
    print(f"[{count}] {file} -> {new_name}")

print(f"\nГотово! Скопировано фотографий: {count}")
