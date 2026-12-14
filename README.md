# Loan Default Risk Prediction System

Machine learning web app that estimates the chance a loan applicant will default.

## How to run
Needs Python 3.10 or newer (on Windows, tick "Add Python to PATH" while installing).
Internet is needed the first time to install libraries.

- **Windows:** double-click `run_windows.bat`
- **Linux / Mac:** `sh run_linux_mac.sh`
- **Manual:** `pip install -r requirements.txt` then `python app.py`

Open http://127.0.0.1:5000, click **Create an account**, then log in.

Retrain the model: `python -m ml.train`
Run the tests: `python -m pytest`

## Features
Login and registration, single prediction with reasons, CSV batch scoring,
history with CSV export, dashboard with charts, JSON API (`POST /api/predict`, after login).

## Folders
| Path | Contents |
|---|---|
| `app.py`, `database.py` | Web application and database |
| `ml/` | Training, prediction, settings |
| `data/` | Dataset and sample batch file |
| `models/` | Saved model and metrics |
| `templates/`, `static/` | Pages, style, charts |
| `tests/` | Automated tests |
| `docs/` | Report, presentation, viva guide, diagrams, screenshots |

## Demo values
On the form, try a high-risk case (account balance `... < 100 DM`, duration 48,
amount 9000, age 23, housing rent) and a low-risk one (`no checking account`,
savings `... >= 1000 DM`, duration 12, amount 1500, age 41).

## Before submitting
Fill in every [bracketed] item in the report and slides.

## Data
Statlog (German Credit Data), H. Hofmann, UCI Machine Learning Repository,
https://doi.org/10.24432/C5NC77 (CC BY 4.0).
The CSV here has readable category names. For academic use only.
