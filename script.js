let backendUrl = localStorage.getItem('backendUrl') || '';

function saveBackendUrl() {
  backendUrl = document.getElementById('backend-url').value;
  localStorage.setItem('backendUrl', backendUrl);
  document.getElementById('status').innerText = 'Backend URL saved: ' + backendUrl;
}

function showScreen(id) {
  document.querySelectorAll('main section').forEach(sec => sec.classList.add('hidden'));
  document.getElementById(id).classList.remove('hidden');
}

function uploadHistory() {
  const history = document.getElementById('upload-history').value.trim().split(/\s+/);
  fetch(backendUrl + '/upload-history', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ history })
  }).then(r => r.json()).then(data => {
    document.getElementById('upload-result').innerText = JSON.stringify(data);
  }).catch(err => document.getElementById('upload-result').innerText = err);
}

function trainModel() {
  const history = document.getElementById('train-history').value.trim().split(/\s+/);
  const config = {
    seq_len: parseInt(document.getElementById('seq-len').value),
    model_type: document.getElementById('model-type').value,
    units: parseInt(document.getElementById('units').value),
    layers: parseInt(document.getElementById('layers').value),
    epochs: parseInt(document.getElementById('epochs').value),
    batch: parseInt(document.getElementById('batch').value)
  };
  fetch(backendUrl + '/train', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ history, config })
  }).then(r => r.json()).then(data => {
    document.getElementById('train-result').innerText = JSON.stringify(data);
  }).catch(err => document.getElementById('train-result').innerText = err);
}

function predict() {
  const history = document.getElementById('predict-history').value.trim().split(/\s+/);
  const seq_len = parseInt(document.getElementById('predict-seq-len').value);
  fetch(backendUrl + '/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ history, seq_len })
  }).then(r => r.json()).then(data => {
    document.getElementById('predict-result').innerText = JSON.stringify(data);
  }).catch(err => document.getElementById('predict-result').innerText = err);
}

function listModels() {
  fetch(backendUrl + '/models').then(r => r.json()).then(data => {
    document.getElementById('models-list').innerText = JSON.stringify(data, null, 2);
  }).catch(err => document.getElementById('models-list').innerText = err);
}

function loadCharts() {
  fetch(backendUrl + '/train-history').then(r => r.json()).then(data => {
    const ctx = document.getElementById('trainChart').getContext('2d');
    new Chart(ctx, {
      type: 'line',
      data: {
        labels: data.epochs,
        datasets: [
          { label: 'Loss', data: data.loss, borderColor: 'red', fill: false },
          { label: 'Accuracy', data: data.accuracy, borderColor: 'green', fill: false }
        ]
      }
    });
  }).catch(err => alert(err));
}

if (backendUrl) document.getElementById('backend-url').value = backendUrl;
