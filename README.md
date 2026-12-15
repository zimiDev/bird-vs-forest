# ML

Machine Learning loyihalari uchun repo.

## Struktura

```
data/raw/         # xom ma'lumotlar (git'ga kirmaydi)
data/processed/   # tozalangan ma'lumotlar
notebooks/        # Jupyter tajribalar
src/              # asosiy kod
models/           # saqlangan modellar (git'ga kirmaydi)
experiments/      # tajriba natijalari
tests/            # testlar
```

## O'rnatish

```bash
python -m venv .venv
source .venv/bin/activate.fish   # fish uchun; bash: source .venv/bin/activate
pip install -r requirements.txt
```
