# Live Defence Demo Script (2 Minutes) — Topic C1

> Пошаговый сценарий живой демонстрации на защите. Подготовьте открытый терминал и открытый `analysis.ipynb` **до начала** выступления.

---

## Шаг 1. Живой запуск сборщика данных (~15 секунд)

В терминале из корня проекта выполните:

```bash
python collection/collect_rentals.py --demo
```

**Что покажет терминал:**
- Вежливый сбор 1 страницы Алматы с открытых площадок (`nedvizhka.kz`, `etagi.com`, `kn.kz`) с задержкой `1.05s` и академическим `User-Agent`.
- Сохранение выборки в `data/raw/demo_sample.csv` **без перезаписи** основных сырых файлов (`raw_*.csv`).
- *Примечание на случай медленного ответа `etagi.com`:* в `--demo` стоит `timeout=7s`, скрипт не падает и стабильно собирает свежие объявления с остальных площадок.

---

## Шаг 2. Живой запрос в `analysis.ipynb` (~45 секунд)

Переключитесь на предпоследнюю кодовую ячейку `analysis.ipynb` с функцией `recommend_for_student(...)` и запустите 2–3 сценария (в том числе по параметрам, которые назовёт преподаватель):

```python
# Пример 1: 2 студента рядом с KazNU, бюджет 120 000 ₸ с человека, до 5 км
recommend_for_student("KazNU", budget_per_person_kzt=120_000, roommates=2, max_dist_km=5.0)

# Пример 2: 2 студента SDU (Каскелен), бюджет 110 000 ₸ с человека, до 15 км
recommend_for_student("SDU", budget_per_person_kzt=110_000, roommates=2, max_dist_km=15.0)

# Пример 3: 3 студента рядом с KBTU, бюджет 110 000 ₸ с человека, до 4 км
recommend_for_student("KBTU", budget_per_person_kzt=110_000, roommates=3, max_dist_km=4.0)

# Пример 4: 2 студентки QyzPU (стипендия 84 000 ₸ + питание ~75 000 ₸ = ~159 000 ₸), полная зимняя стоимость (АлТС + ONAY!)
recommend_for_student("QyzPU", budget_per_person_kzt=159_000, roommates=2, max_dist_km=5.0, include_winter_total=True)
```

> *Примечание:* `include_winter_total=True` работает только для вузов Алматы (где верифицированы тарифы АлТС и ONAY! `4,200 ₸`); по умолчанию также отфильтрованы очевидные опечатки с `price_per_m2 < 1,500 ₸/м²`.

Доступные коды вузов Алматы (12 кампусов): `SDU`, `KazNU`, `Satbayev`, `KBTU`, `KIMEP`, `Narxoz`, `KazNMU`, `AlmaU`, `IITU`, `KazNPU`, `UIB`, `QyzPU` (а также `NU`, `ENU`, `AITU`, `SKU`, `KarU` и др.).

---

## Шаг 3. Живой веб-дашборд и ML-калькулятор (30 секунд, опционально)

```bash
uvicorn app.main:app --port 8000
```
Откройте `http://127.0.0.1:8000` в браузере:
- Нажмите пресет стипендии **«Бакалавр (52,372 ₸)» + «Соло»** — покажет честное пустое состояние (`0` доступных квартир).
- Нажмите **«QyzPU + питание (~159k ₸)» + «2 соседа»** и включите **«Зимой с АлТС + ONAY!»** — на интерактивной карте Алматы появятся кампус, линия метро (12 станций вкл. Калкаман) и квартиры с цветом относительно **5-fold OOF ML-оценки** (`Выгодно` / `В рынке` / `Выше ML`).
- Переключитесь на вкладку **«2. ML-калькулятор справедливой аренды»** для прогноза новой квартиры с интервалом `[Q25–Q75]`.

---

## Шаг 4. Проверка SQLite, автотестов и чек-листа (по запросу преподавателя, ~20 секунд)

```bash
pytest -v
python collection/run_all.py
```
Или показать готовую БД `data/student_housing.sqlite` (8 таблиц: `raw_listings`, `clean_listings`, `universities`, `almaty_metro`, `student_budgets`, `cleaning_audit`, `data_dictionary`, `listing_snapshots`).

---

## План Б (если в аудитории пропадёт Wi-Fi)
- `analysis.ipynb` работает **на 100% офлайн** (все данные уже в `data/student_housing.sqlite` и `data/clean/listings_clean.csv`).
- `collect_rentals.py --demo` при отсутствии сети не падает, а выводит предупреждение и сохраняет кэшированный `data/raw/demo_sample.csv`.
