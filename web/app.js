const $ = id => document.getElementById(id);
let samples = [];

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error('HTTP ' + r.status);
  return r.json();
}

async function loadSamples(kind) {
  samples = await api('/api/samples?type=' + kind);
  $('sample').innerHTML = samples.map(s => `<option value="${s.qid}">${s.qid} · ${s.question}</option>`).join('');
  showQuestion();
}

function showQuestion() {
  const s = samples.find(x => x.qid === $('sample').value);
  $('question').textContent = s ? s.question : '—';
}

function renderPaths(el, paths) {
  el.innerHTML = paths && paths.length ? paths.map(p => '· ' + p.join(' → ')).join('<br>') : '（无）';
}

async function run() {
  $('answer').textContent = '推理中…';
  const out = await api('/api/ask', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({qid: $('sample').value})
  });
  const ev = out.evidence;
  $('answer').textContent = ev.abstain ? '拒答（证据不足）' : (ev.answer || '—');
  $('verdict').textContent = ev.abstain ? '已抑制幻觉' : (out.gold.includes(ev.answer) ? '回答正确' : '回答错误');
  $('verdict').style.color = ev.abstain ? '#2f6fb1' : (out.gold.includes(ev.answer) ? '#1a7f4b' : '#c0392b');
  $('conf').textContent = ev.confidence.toFixed(3);
  $('ratio').textContent = (ev.contrast_ratio ?? 0).toFixed(3);
  $('exp').textContent = out.expansions;
  $('time').textContent = out.time_ms.toFixed(2) + ' ms';
  const start = `<span class="node">${out.start}</span>`;
  $('path').innerHTML = out.path.length
    ? start + out.path.map(([r, t]) => `<span class="rel">—${r}→</span><span class="node">${t}</span>`).join('')
    : '（无可用推理路径）';
  $('reason').textContent = ev.reason;
  renderPaths($('support'), ev.support_paths);
  renderPaths($('contrast'), ev.contrast_paths);
  $('gold').textContent = out.gold.length ? out.gold.join('、') : '（无解：证据缺失，正确行为是拒答）';
}

async function loadMetrics() {
  const d = await api('/api/metrics');
  const keys = ['hit@1', 'answer_precision', 'hallucination_rate', 'correct_reject_rate', 'reliable_accuracy', 'avg_expansions'];
  $('metrics').querySelector('tbody').innerHTML = Object.entries(d.metrics).map(([k, v]) =>
    `<tr class="${k.includes('完整') ? 'hl' : ''}"><td>${k}</td>` +
    keys.map(c => `<td>${c === 'avg_expansions' ? v[c] : (v[c] * 100).toFixed(1) + '%'}</td>`).join('') + '</tr>'
  ).join('');
}

(async () => {
  try {
    const h = await api('/api/health');
    $('health').textContent = `已就绪 · ${h.kg.entities} 实体 / ${h.kg.edges} 边 · ${h.test_size} 测试样本`;
    await loadSamples('answerable');
    await loadMetrics();
  } catch (e) { $('health').textContent = '服务未就绪：' + e.message; }
  document.querySelectorAll('input[name=kind]').forEach(el =>
    el.addEventListener('change', () => loadSamples(el.value)));
  $('sample').addEventListener('change', showQuestion);
  $('run').addEventListener('click', () => run().catch(e => { $('answer').textContent = '错误：' + e.message; }));
})();
