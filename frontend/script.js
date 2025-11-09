// Simple frontend JS to call the backend API
const API_URL = 'http://localhost:8001'; // change if your backend runs on a different port

function toJSONForm() {
  return {
    athlete_id: document.getElementById('athlete_id').value,
    age: parseInt(document.getElementById('age').value || '25', 10),
    gender: document.getElementById('gender').value,
    fitness_level: document.getElementById('fitness_level').value,
    sport: document.getElementById('sport').value,
    injury: document.getElementById('injury').value,
    goal: document.getElementById('goal').value,
    target_improvement: 10.0,
    weekly_hours: parseFloat(document.getElementById('weekly_hours').value || '5'),
    available_days: parseInt(document.getElementById('available_days').value || '5', 10),
    preferred_start_hour: parseInt(document.getElementById('preferred_start_hour').value || '6', 10),
    daily_session_hours: parseFloat(document.getElementById('daily_session_hours').value || '1'),
    equipment_available: document.getElementById('equipment_available').value || '',
    recent_weekly_hours: parseFloat(document.getElementById('recent_weekly_hours').value || '0'),
    preferred_styles: document.getElementById('preferred_styles').value || '',
    injury_severity: document.getElementById('injury_severity').value || 'None',
    sleep_hours: parseFloat(document.getElementById('sleep_hours').value || '7'),
    competition_date: null,
    preferred_time: 'Morning',
    height: parseFloat(document.getElementById('height').value || '175'),
    weight: parseFloat(document.getElementById('weight').value || '70'),
    top_k: 7
  };
}

async function postRecommend() {
  const payload = toJSONForm();
  setLoading(true);
  try {
    const res = await fetch(`${API_URL}/recommend`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    renderResult(data);
  } catch (err) {
    document.getElementById('resultArea').innerHTML = `<div class="alert alert-danger">Error calling API: ${err}</div>`;
  }
  setLoading(false);
}

function setLoading(on) {
  const btn = document.getElementById('submitBtn');
  btn.disabled = on;
  if (on) btn.innerText = 'Generating...'; else btn.innerText = 'Generate Weekly Plan';
}

function renderResult(data) {
  if (data.error) {
    document.getElementById('resultArea').innerHTML = `<div class="alert alert-warning">${data.error}</div>`;
    return;
  }
  // The backend now returns only the weekly schedule by default.
  const schedule = data.schedule || [];
  let html = '';
  if (schedule.length === 0) {
    html = '<div class="alert alert-info">No schedule returned. Try adjusting inputs or ensure the backend has model artifacts.</div>';
  } else {
    html += '<h6 class="mt-3">Weekly Schedule</h6>';
    html += '<div class="table-responsive"><table class="table table-sm table-bordered"><thead><tr>';
    const schedCols = Object.keys(schedule[0]);
    schedCols.forEach(c => { html += `<th>${c}</th>`; });
    html += '</tr></thead><tbody>';
    schedule.forEach(s => {
      html += '<tr>';
      schedCols.forEach(c => { html += `<td>${s[c] ?? ''}</td>`; });
      html += '</tr>';
    });
    html += '</tbody></table></div>';
  }

  document.getElementById('resultArea').innerHTML = html;

  // enable CSV download for the schedule
  const downloadBtn = document.getElementById('downloadCsv');
  if (schedule.length > 0) {
    downloadBtn.disabled = false;
    downloadBtn.onclick = () => downloadCSV(schedule, 'weekly_plan.csv');
  } else {
    downloadBtn.disabled = true;
  }
}

function downloadCSV(objArray, filename) {
  const array = typeof objArray !== 'object' ? JSON.parse(objArray) : objArray;
  let str = '';
  if (array.length === 0) return;
  const keys = Object.keys(array[0]);
  str += keys.join(',') + '\n';
  array.forEach(item => {
    const row = keys.map(k => '"' + (item[k] !== undefined ? String(item[k]).replace(/"/g, '""') : '') + '"').join(',');
    str += row + '\n';
  });
  const blob = new Blob([str], { type: 'text/csv;charset=utf-8;' });
  const link = document.createElement('a');
  if (link.download !== undefined) {
    const url = URL.createObjectURL(blob);
    link.setAttribute('href', url);
    link.setAttribute('download', filename);
    link.style.visibility = 'hidden';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  }
}

async function loadReport() {
  try {
    const res = await fetch(`${API_URL}/report`);
    const data = await res.json();
    const report = data.report || [];
    if (report.length === 0) {
      document.getElementById('reportArea').innerHTML = '<div class="text-muted">No evaluation report available.</div>';
      return;
    }
    let html = '<div class="table-responsive"><table class="table table-sm"><thead><tr>';
    Object.keys(report[0]).forEach(c => { html += `<th>${c}</th>`; });
    html += '</tr></thead><tbody>';
    report.forEach(r => {
      html += '<tr>';
      Object.keys(r).forEach(c => { html += `<td>${r[c] ?? ''}</td>`; });
      html += '</tr>';
    });
    html += '</tbody></table></div>';
    document.getElementById('reportArea').innerHTML = html;
  } catch (err) {
    document.getElementById('reportArea').innerHTML = `<div class="text-danger">Error loading report: ${err}</div>`;
  }
}

// Attach events
document.getElementById('submitBtn').addEventListener('click', postRecommend);
document.getElementById('refreshReport').addEventListener('click', loadReport);

// Optionally load report on start
// loadReport();
