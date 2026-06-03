# Framework — two-stage DRS pipeline

The proposed method: On-the-fly Translation (`translation/`) + LLM-based Response Selection
(`response/`), served via a small FastAPI app (`API.py`). See the repository root `README.md`
for the overall project and licensing.

## Setup

1. Install dependencies: `pip install -r requirements.txt` (installs pyserini, which needs Java —
   the Dockerfile provides it).
2. Provide API keys: copy `.env.example` to `.env` and fill in the keys.
3. Provide the corpora: the klokah dialogue/lexicon data is **not** shipped. Obtain it as described
   in the repo-root `reconstruct/README.md` and place it under `response/data/` and
   `translation/data/` (see the `README.md` in each of those folders).

## Start the service
### Automatic
```shell
$ bash script/start_API.sh
```

### Manual
```shell
$ nohup python -m uvicorn API:app --host '0.0.0.0' --port 11008 --reload &
```

Endpoints: `/indig2ch`, `/ch2indig`, `/indigRindig`.

## Stop the service
### Automatic
```shell
$ bash script/stop_API.sh
```

### Manual
1. Kill the PID that uvicorn is running under
```shell
$ ps aux | grep uvicorn
$ kill -9 {PID}
```
2. Confirm whether the port occupied by the service has been released
```shell
$ netstat -tuln    # Check which ports are currently in use
```
3. If the port has not been released, find out which PID is using that port and kill it
```shell
# requirement: apt install iproute2
$ ss -tulnp | grep 11008
$ kill -9 {PID}
```

## Note
* If KNN raises a version warning, `pip install --upgrade torch transformers huggingface_hub` can
  resolve it (tested with torch==2.5.1, transformers==4.46.3, huggingface-hub==0.26.3).
