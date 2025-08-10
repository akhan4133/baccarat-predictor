from flask import Flask, request, jsonify, send_from_directory, send_file
from training.train import Trainer
from training.dataset import parse_history, make_dataset
import os, json, uuid, traceback
from flask_cors import CORS

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)
trainer = Trainer(model_dir=os.path.join(os.path.dirname(__file__), 'models'))

@app.route('/ping', methods=['GET'])
def ping():
    return jsonify({'status':'ok'})

# Serve PWA index and static files
@app.route('/', methods=['GET'])
def index():
    return send_from_directory(app.static_folder, 'index.html')

# fallback to serve any other static file (manifest, sw.js, css, js)
@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory(app.static_folder, filename)

@app.route('/upload-history', methods=['POST'])
def upload_history():
    # Expect JSON: {"history": ["P","B","P", ... ]} or a CSV file upload
    try:
        if request.is_json:
            payload = request.get_json()
            history = payload.get('history') or payload.get('data') or []
        elif 'file' in request.files:
            f = request.files['file']
            txt = f.read().decode('utf-8')
            history = parse_history(txt)
        else:
            return jsonify({'error':'No JSON or file provided'}), 400
        if not history or len(history) < 5:
            return jsonify({'error':'history too small (min 5)'}), 400
        # Save as a session id
        sid = str(uuid.uuid4())
        p = os.path.join(trainer.model_dir, f'history_{sid}.json')
        with open(p,'w') as fh:
            json.dump(history, fh)
        return jsonify({'session': sid, 'length': len(history)})
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/train', methods=['POST'])
def train():
    # JSON body should include: session or history, plus model config
    try:
        body = request.get_json(force=True)
        history = body.get('history')
        if not history and body.get('session'):
            fp = os.path.join(trainer.model_dir, f'history_{body.get("session")}.json')
            if os.path.exists(fp):
                with open(fp,'r') as fh: history = json.load(fh)
        if not history:
            return jsonify({'error':'No history provided'}), 400
        # config
        config = body.get('config', {})
        # synchronous training (for local dev)
        info = trainer.train_from_history(history, config)
        return jsonify({'status':'trained', 'model_name': info['name'], 'metrics': info['metrics']})
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/predict', methods=['POST'])
def predict():
    try:
        body = request.get_json(force=True)
        history = body.get('history')
        model_name = body.get('model')  # optional: name of model
        seq_len = int(body.get('seq_len', 5))
        if not history or len(history) < seq_len:
            return jsonify({'error':'history too short for seq_len'}), 400
        pred = trainer.predict_from_history(history, seq_len=seq_len, model_name=model_name)
        return jsonify({'prediction': pred})
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/models', methods=['GET'])
def list_models():
    models = trainer.list_models()
    return jsonify({'models': models})

@app.route('/train-history', methods=['GET'])
def train_history():
    # Return the latest training history JSON if exists (search latest model folder)
    try:
        model_root = trainer.model_dir
        all_models = sorted([d for d in os.listdir(model_root) if os.path.isdir(os.path.join(model_root,d))])
        if not all_models:
            return jsonify({'error':'no models'}), 404
        latest = os.path.join(model_root, all_models[-1])
        hist_file = os.path.join(latest, 'history.json')
        if not os.path.exists(hist_file):
            return jsonify({'error':'no history for latest model'}), 404
        with open(hist_file,'r') as fh:
            data = json.load(fh)
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/download-model/<name>', methods=['GET'])
def download_model(name):
    try:
        # model files stored under models/<name>/
        model_root = trainer.model_dir
        if not os.path.exists(os.path.join(model_root, name)):
            return jsonify({'error':'model not found'}), 404
        # return saved_model.pb if present
        sm = os.path.join(model_root, name, 'saved_model.pb')
        if os.path.exists(sm):
            return send_file(sm, as_attachment=True)
        return jsonify({'error':'saved model file not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

if __name__ == '__main__':
    os.makedirs(os.path.join(os.path.dirname(__file__), 'models'), exist_ok=True)
    app.run(host='0.0.0.0', port=5000, debug=True)
