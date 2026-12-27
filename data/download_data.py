import os
import requests

URL = "https://zenodo.org/records/11469702/files/tcm5_dataset_1.csv"
DEST = os.path.join(os.path.dirname(__file__), "tcm5_dataset_1.csv")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
}


def main():
    if os.path.exists(DEST):
        print("Данные уже есть:", DEST)
        return
    print("Скачиваю датасет TCM...")
    r = requests.get(URL, headers=HEADERS, stream=True)
    r.raise_for_status()
    with open(DEST, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    print("Готово:", DEST)


if __name__ == "__main__":
    main()
