const crypto = require('crypto');
const express = require('express');

const app = express();
const PORT = 3000;

// Fault state (off by default)
let activeFault = null;
let faultParams = {};
let leakedBuffers = [];
let leakTimer = null;
let cpuTimer = null;
let cpuHash = 'burn';
let errorRate = 0.0;
let errorRampSec = 0.0;
let faultStartTimeMs = 0;

function stopAllFaults() {
  if (leakTimer) {
    clearInterval(leakTimer);
    leakTimer = null;
  }
  leakedBuffers = [];

  if (cpuTimer) {
    clearTimeout(cpuTimer);
    cpuTimer = null;
  }
  cpuHash = 'burn';

  errorRate = 0.0;
  errorRampSec = 0.0;
  faultStartTimeMs = 0;
  activeFault = null;
  faultParams = {};
}


app.use((req, res, next) => {
  const start = process.hrtime.bigint();
  res.on('finish', () => {
    const latencyMs = Number(process.hrtime.bigint() - start) / 1e6;
    const log = {
      timestamp: new Date().toISOString(),
      route: req.path,
      status_code: res.statusCode,
      latency_ms: Math.round(latencyMs * 100) / 100,
    };
    process.stdout.write(JSON.stringify(log) + '\n');
  });
  next();
});

app.get('/health', (req, res) => {
  res.status(200).json({ status: 'ok', service: 'app-node' });
});

app.get('/work', (req, res) => {
  if (activeFault === 'error_spike') {
    const elapsedSec = (Date.now() - faultStartTimeMs) / 1000;
    const frac = errorRampSec > 0 ? Math.min(1.0, Math.max(0.0, elapsedSec / errorRampSec)) : 1.0;
    if (Math.random() < errorRate * frac) {
      return res.status(500).json({ error: 'injected_error', service: 'app-node' });
    }
  }

  // Small temporary memory allocation (256 KB), released after handler returns
  const tempBuf = Buffer.alloc(256 * 1024, 1);
  let digest = 'seed';
  for (let i = 0; i < 300; i++) {
    digest = crypto.createHash('sha256').update(digest).digest('hex');
  }
  const bytesAllocated = tempBuf.length;

  res.status(200).json({
    status: 'ok',
    service: 'app-node',
    work_hash: digest.slice(0, 12),
    temp_bytes: bytesAllocated,
  });
});

app.post('/fault/memory-leak', (req, res) => {
  const mbPerSec = parseFloat(req.query.mb_per_sec ?? '5');
  if (Number.isNaN(mbPerSec) || mbPerSec <= 0) {
    return res.status(400).json({ error: 'mb_per_sec must be > 0' });
  }
  stopAllFaults();
  activeFault = 'memory_leak';
  faultParams = { mb_per_sec: mbPerSec };

  // Allocate every 500ms (half of mb_per_sec per tick) and fill to commit real RSS
  const bytesPerTick = Math.max(1024, Math.floor((mbPerSec * 1024 * 1024) / 2));
  const allocTick = () => {
    leakedBuffers.push(Buffer.alloc(bytesPerTick, 1));
  };
  allocTick();
  leakTimer = setInterval(allocTick, 500);

  res.status(200).json({ active_fault: activeFault, params: faultParams });
});

app.post('/fault/cpu-loop', (req, res) => {
  const intensity = parseFloat(req.query.intensity ?? '1.0');
  const rampSec = parseFloat(req.query.ramp_sec ?? '0');
  if (Number.isNaN(intensity) || intensity <= 0) {
    return res.status(400).json({ error: 'intensity must be > 0' });
  }
  if (Number.isNaN(rampSec) || rampSec < 0) {
    return res.status(400).json({ error: 'ramp_sec must be >= 0' });
  }
  stopAllFaults();
  activeFault = 'cpu_loop';
  faultStartTimeMs = Date.now();
  faultParams = { intensity, ramp_sec: rampSec };

  const sliceMs = 100;
  const targetShare = Math.min(0.98, Math.max(0.1, intensity / 5.0));

  const cpuTick = () => {
    if (activeFault !== 'cpu_loop') return;
    const elapsedSec = (Date.now() - faultStartTimeMs) / 1000;
    const frac = rampSec > 0 ? Math.min(1.0, Math.max(0.0, elapsedSec / rampSec)) : 1.0;
    const duty = targetShare * frac;
    const busyMs = sliceMs * duty;
    const idleMs = Math.max(1, sliceMs - busyMs);

    if (busyMs > 0) {
      const endBusy = Date.now() + busyMs;
      while (Date.now() < endBusy) {
        cpuHash = crypto.createHash('sha256').update(cpuHash).digest('hex');
      }
    }
    cpuTimer = setTimeout(cpuTick, idleMs);
  };
  cpuTimer = setTimeout(cpuTick, 0);

  res.status(200).json({ active_fault: activeFault, params: faultParams });
});

app.post('/fault/error-spike', (req, res) => {
  const rate = parseFloat(req.query.rate ?? '0.7');
  const rampSec = parseFloat(req.query.ramp_sec ?? '0');
  if (Number.isNaN(rate) || rate < 0 || rate > 1) {
    return res.status(400).json({ error: 'rate must be between 0.0 and 1.0' });
  }
  if (Number.isNaN(rampSec) || rampSec < 0) {
    return res.status(400).json({ error: 'ramp_sec must be >= 0' });
  }
  stopAllFaults();
  activeFault = 'error_spike';
  errorRate = rate;
  errorRampSec = rampSec;
  faultStartTimeMs = Date.now();
  faultParams = { rate, ramp_sec: rampSec };

  res.status(200).json({ active_fault: activeFault, params: faultParams });
});

app.post('/fault/stop', (req, res) => {
  stopAllFaults();
  res.status(200).json({ active_fault: null, params: {} });
});

app.get('/fault/status', (req, res) => {
  res.status(200).json({ active_fault: activeFault, params: faultParams });
});

app.listen(PORT, '0.0.0.0', () => {
  console.error(`app-node listening on port ${PORT}`);
});
