# AgentWeather — Lahore 24h Forecast

Forecast AQI, temperature, precipitation, humidity, UV Index, and wind for Lahore over the next 24 hours.

## Phase 0 — Setup (this step)

### What Phase 0 means
- One city only: Lahore (31.5204, 74.3587)
- One folder: `D:\AgentWeather` on your Windows machine
- Python 3.11 or 3.12, uv for venv (same as CodeGuard / MedGuide)
- No model yet. Only: repo + keys + one verified API call.

### Folder structure
```
AgentWeather/
  README.md
  requirements-phase0.txt
  .env.example        -> copy to .env, fill keys, never commit
  .gitignore
  src/
    config.py         -> Lahore + keys
    test_apis.py      -> Phase 0 verification
  data/raw/           -> empty for now, Phase 1 fills it
```

### Keys to get (all free)
1. OpenWeather — https://home.openweathermap.org/users/sign_up then My API keys. Free: 60 calls/min, 1,000,000/month for current weather. Note: a new key can take up to 2 hours to activate.
2. AQICN — https://aqicn.org/data-platform/token/ — free token, endpoint `https://api.waqi.info/feed/lahore/?token=YOUR_TOKEN`
3. Groq — you already have one from CodeGuard, reuse it.
4. Hopsworks — https://www.hopsworks.ai/ — sign up free Serverless, create project `agentweather`, create API key. We only connect it in Phase 2, not now.

### Setup commands (PowerShell, in D:\AgentWeather)
```
uv venv --python 3.12
.venv\Scripts\Activate.ps1
uv pip install -r requirements-phase0.txt
copy .env.example .env
notepad .env
```

Fill `.env` with your 2 keys for now (OpenWeather + AQICN). Leave Hopsworks/Groq as-is if not ready.

### Verify (only command that matters)
```
python src/test_apis.py
```
Success looks like:
```
--- OpenWeather ---
status: 200
Lahore: 20.x C, humidity xx%, wind x.x m/s, weather: ...
--- AQICN ---
status: 200
api status: ok
Lahore: AQI xxx, PM2.5 xx
Result: OpenWeather = PASS | AQICN = PASS
Phase 0 API test PASSED - ready for Phase 1
```

If OpenWeather says 401, the key is not active yet — wait up to 2 hours and retry, do not create a second key.

### Next phase
Phase 1 — Ingestion: fetch both APIs every hour and save one raw record per hour.
