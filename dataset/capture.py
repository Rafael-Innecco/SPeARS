import time
from datetime import datetime
import os
import sys
import urllib.request
from tqdm import tqdm

BASE_URL = "https://cameras.cetsp.com.br/Cams"
START_TIME = datetime.today().strftime("%Y-%m-%d_%H_%M_%S")
BASE_FOLDER = f"./images/{START_TIME}"
CAPTURE_COUNT = int(sys.argv[1]) if len(sys.argv) > 1 else 50

if not os.path.isdir(BASE_FOLDER):
    os.mkdir(BASE_FOLDER)

cameras = [
    ("consolacao", "180"),
    ("brig_luis_antonio", "210"),
    ("brasil", "195"),
    ("ascendino_reis", "225"),
    ("paulista", "23"),
]

for cam_name, _ in cameras:
    folder = f"{BASE_FOLDER}/{cam_name}"
    if not os.path.isdir(folder):
        os.mkdir(folder)

index = 0
for i in tqdm(range(CAPTURE_COUNT)):
    cam_name, cam_num = cameras[index]
    now = int(time.time())
    file_name = f"{BASE_FOLDER}/{cam_name}/{now}.jpg"
    url = f"{BASE_URL}/{cam_num}/{i % 50 + 1}.jpg"
    try:
        urllib.request.urlretrieve(url, file_name)
    except Exception as err:
        print(f"Unable to capture {url}: {err}")
    time.sleep(5)
    index = (index + 1) % len(cameras)
