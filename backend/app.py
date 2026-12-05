from pathlib import Path
import os
from time import perf_counter
import zipfile
from upload_groups import group_uploads,iter_frames
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge
from data_loader import _summarize, SENSORS
from inference import predict_frames
import pandas as pd
from features_a1 import FIELDS

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
app = Flask(__name__, static_folder=str(FRONTEND), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

@app.get("/")
def index():
    response = send_from_directory(FRONTEND, "index.html", max_age=0)
    response.headers["Cache-Control"] = "no-cache, max-age=0, must-revalidate"
    return response

@app.post("/api/upload")
def upload():
    files = request.files.getlist("file")
    if not files or any(not f.filename for f in files):
        return jsonify(error="請先選擇檔案。"), 400
    try:
        started = perf_counter()
        groups = group_uploads(files)
        app.logger.warning("upload grouping %.3fs", perf_counter()-started)
        results = []
        for name, filename, raw in groups:
            try:
                parse_sec=preview_sec=0.;frames={};datasets={};errors={}
                it=iter_frames(filename,raw)
                while True:
                    t=perf_counter()
                    try:sensor,df=next(it)
                    except StopIteration:break
                    parse_sec+=perf_counter()-t;t=perf_counter()
                    try:datasets[sensor]=_summarize(df,sensor)
                    except (ValueError,KeyError,TypeError,OverflowError) as exc:errors[sensor]=str(exc)
                    if sensor in ('Accelerometer','Gyroscope','Gravity'):
                        frames[sensor]=df[FIELDS].copy() if all(k in df for k in FIELDS) else df
                    del df
                    preview_sec+=perf_counter()-t
                if not datasets:raise ValueError('未找到可用的 Sensor Logger 資料。'+str(errors))
                result=dict(sensors=[k for k in SENSORS if k in datasets],datasets=datasets,skipped=errors,supported=SENSORS)
                app.logger.warning("upload parse=%.3fs preview=%.3fs; starting inference",parse_sec,preview_sec)
                result.update(name=name, phone_position=request.form.get("phone_position", ""))
                try:
                    t = perf_counter()
                    if all(k in frames for k in ("Accelerometer","Gyroscope")):
                        result["inference"] = predict_frames(frames["Accelerometer"][FIELDS],frames["Gyroscope"][FIELDS],frames.get("Gravity"))
                    else:
                        result["inference"] = {"status":"unavailable","message":"辨識需要同一趟 Accelerometer.csv 與 Gyroscope.csv。"}
                    app.logger.warning("upload inference=%.3fs phases=%s",perf_counter()-t,result["inference"].get("timings_seconds"))
                except Exception:
                    app.logger.exception("Inference failed")
                    result["inference"] = {"status":"error", "message":"模型推論失敗，請查看終端機。"}
                results.append(result)
            except (ValueError, UnicodeDecodeError, OSError) as exc:
                results.append({"name":name,"error":str(exc)})
        t = perf_counter()
        response = jsonify(trips=results, **(results[0] if len(results)==1 and "error" not in results[0] else {}))
        app.logger.warning("upload serialization=%.3fs total=%.3fs",perf_counter()-t,perf_counter()-started)
        return response
    except (ValueError, UnicodeDecodeError, OSError, zipfile.BadZipFile) as exc:
        return jsonify(error=str(exc)), 400

@app.post('/api/live/predict')
def live_predict():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict): raise ValueError('需要 JSON 物件')
        mode = data.get('mode', 'live')
        if mode not in ('live', 'trip'): raise ValueError('mode 不正確')
        frames = []
        for key in ('acc','gyro','gravity'):
            rows = data.get(key, [] if key=='gravity' else None)
            if not isinstance(rows,list) or len(rows)>180000: raise ValueError('感測器資料格式或筆數不正確')
            if any(not isinstance(r,list) or len(r)!=4 for r in rows): raise ValueError('每筆需要時間與三軸數值')
            frames.append(pd.DataFrame(rows,columns=FIELDS))
        return jsonify(predict_frames(*frames,mode=mode,session=data.get("session"),model=data.get("model", "all")))
    except (ValueError, TypeError, KeyError) as exc:
        return jsonify(error=str(exc)),400
    except Exception:
        app.logger.exception('Live inference failed')
        return jsonify(error='模型推論失敗，請查看伺服器紀錄'),500

@app.post('/api/live/delta')
def live_delta():
    from live_delta import predict_delta, ResyncRequired
    try:
        data=request.get_json(silent=True)
        if not isinstance(data,dict):raise ValueError('需要 JSON 物件')
        return jsonify(predict_delta(data))
    except ResyncRequired as exc:
        return jsonify(error=str(exc),reset_required=True),409
    except (ValueError,TypeError,KeyError) as exc:
        return jsonify(error=str(exc)),400
    except Exception:
        app.logger.exception('Delta inference failed')
        return jsonify(error='模型推論失敗，請查看伺服器紀錄'),500

@app.get('/api/health')
def health():
    # No eager model load, avoids allocating RF for health probes.
    from inference import MODEL_DIR, MODELS, GRID_POLICY
    import json
    compact=(MODEL_DIR/'RF-H3.compact.npz').is_file()
    try:compact_expected=bool(json.loads((MODEL_DIR/'model_manifest.json').read_text(encoding='utf-8-sig')).get('compact_rf'))
    except (OSError,ValueError):compact_expected=False
    present={k:(MODEL_DIR/(v+'.joblib')).is_file() for k,v in MODELS.items()}
    if compact_expected or os.environ.get('SENSORMOTION_REQUIRE_COMPACT_RF')=='1':present['RF']=compact and compact_expected
    return jsonify(status='ok',version='0.9.1',live_transport='delta-v1',target_sensor_hz=60,schema='SensorMotion-A1-G6-v1',grid_policy=GRID_POLICY,window_sec=2,stride_sec=1,models_present=present,rf_backend='compact' if compact_expected else 'joblib')

@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return jsonify(error="檔案超過 100 MB 限制。"), 413

if __name__ == "__main__":
    app.run(debug=False, host=os.environ.get("SENSORMOTION_HOST", "127.0.0.1"), port=5000)
