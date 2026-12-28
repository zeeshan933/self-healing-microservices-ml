<?php

$start = hrtime(true);
$route = parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH);
$method = $_SERVER['REQUEST_METHOD'] ?? 'GET';
$stateFile = '/tmp/fault_state.json';

function load_fault_state(string $path): array {
    if (!file_exists($path)) {
        return ['active_fault' => null, 'params' => [], 'pids' => []];
    }
    $data = json_decode((string)file_get_contents($path), true);
    if (!is_array($data)) {
        return ['active_fault' => null, 'params' => [], 'pids' => []];
    }
    return [
        'active_fault' => $data['active_fault'] ?? null,
        'params' => is_array($data['params'] ?? null) ? $data['params'] : [],
        'pids' => is_array($data['pids'] ?? null) ? $data['pids'] : [],
        'started_at' => isset($data['started_at']) ? (float)$data['started_at'] : 0.0,
    ];
}

function save_fault_state(string $path, array $state): void {
    file_put_contents($path, json_encode($state), LOCK_EX);
}

function stop_all_faults(string $path): void {
    $state = load_fault_state($path);
    foreach ($state['pids'] as $pid) {
        $pidInt = (int)$pid;
        if ($pidInt > 1) {
            @exec("kill -9 {$pidInt} >/dev/null 2>&1");
        }
    }
    save_fault_state($path, ['active_fault' => null, 'params' => [], 'pids' => []]);
}

header('Content-Type: application/json');

if ($method === 'GET' && $route === '/health') {
    $statusCode = 200;
    http_response_code($statusCode);
    echo json_encode(['status' => 'ok', 'service' => 'app-php']);
} elseif ($method === 'GET' && $route === '/work') {
    $state = load_fault_state($stateFile);
    $rate = (float)($state['params']['rate'] ?? 0.0);
    $rampSec = (float)($state['params']['ramp_sec'] ?? 0.0);
    $startedAt = (float)($state['started_at'] ?? 0.0);
    $frac = $rampSec > 0.0 ? min(1.0, max(0.0, (microtime(true) - $startedAt) / $rampSec)) : 1.0;
    if ($state['active_fault'] === 'error_spike' && (mt_rand() / mt_getrandmax()) < ($rate * $frac)) {
        $statusCode = 500;
        http_response_code($statusCode);
        echo json_encode(['error' => 'injected_error', 'service' => 'app-php']);
    } else {
        // Small temporary memory allocation (256 KB), freed after request
        $tempBuf = str_repeat('a', 256 * 1024);
        $digest = 'seed';
        for ($i = 0; $i < 300; $i++) {
            $digest = hash('sha256', $digest);
        }
        $bytesAllocated = strlen($tempBuf);
        unset($tempBuf);

        $statusCode = 200;
        http_response_code($statusCode);
        echo json_encode([
            'status' => 'ok',
            'service' => 'app-php',
            'work_hash' => substr($digest, 0, 12),
            'temp_bytes' => $bytesAllocated,
        ]);
    }
} elseif ($method === 'POST' && $route === '/fault/memory-leak') {
    $mbPerSec = isset($_GET['mb_per_sec']) ? (float)$_GET['mb_per_sec'] : 5.0;
    if ($mbPerSec <= 0) {
        $statusCode = 400;
        http_response_code($statusCode);
        echo json_encode(['error' => 'mb_per_sec must be > 0']);
    } else {
        stop_all_faults($stateFile);
        $arg = escapeshellarg((string)$mbPerSec);
        $pid = (int)trim((string)shell_exec("php /app/fault_worker.php memory_leak {$arg} >/dev/null 2>&1 & echo $!"));
        $state = [
            'active_fault' => 'memory_leak',
            'params' => ['mb_per_sec' => $mbPerSec],
            'pids' => $pid > 1 ? [$pid] : [],
        ];
        save_fault_state($stateFile, $state);
        $statusCode = 200;
        http_response_code($statusCode);
        echo json_encode(['active_fault' => 'memory_leak', 'params' => $state['params']]);
    }
} elseif ($method === 'POST' && $route === '/fault/cpu-loop') {
    $intensity = isset($_GET['intensity']) ? (float)$_GET['intensity'] : 1.0;
    $rampSec = isset($_GET['ramp_sec']) ? (float)$_GET['ramp_sec'] : 0.0;
    if ($intensity <= 0) {
        $statusCode = 400;
        http_response_code($statusCode);
        echo json_encode(['error' => 'intensity must be > 0']);
    } elseif ($rampSec < 0) {
        $statusCode = 400;
        http_response_code($statusCode);
        echo json_encode(['error' => 'ramp_sec must be >= 0']);
    } else {
        stop_all_faults($stateFile);
        $numWorkers = max(1, min(16, (int)ceil($intensity * 2)));
        $startedAt = microtime(true);
        $pids = [];
        for ($i = 0; $i < $numWorkers; $i++) {
            $aIdx = escapeshellarg((string)$i);
            $aNum = escapeshellarg((string)$numWorkers);
            $aRamp = escapeshellarg((string)$rampSec);
            $aStart = escapeshellarg(sprintf('%.6f', $startedAt));
            $pid = (int)trim((string)shell_exec("php /app/fault_worker.php cpu_loop {$aIdx} {$aNum} {$aRamp} {$aStart} >/dev/null 2>&1 & echo $!"));
            if ($pid > 1) {
                $pids[] = $pid;
            }
        }
        $state = [
            'active_fault' => 'cpu_loop',
            'params' => ['intensity' => $intensity, 'ramp_sec' => $rampSec],
            'pids' => $pids,
            'started_at' => $startedAt,
        ];
        save_fault_state($stateFile, $state);
        $statusCode = 200;
        http_response_code($statusCode);
        echo json_encode(['active_fault' => 'cpu_loop', 'params' => $state['params']]);
    }
} elseif ($method === 'POST' && $route === '/fault/error-spike') {
    $rate = isset($_GET['rate']) ? (float)$_GET['rate'] : 0.7;
    $rampSec = isset($_GET['ramp_sec']) ? (float)$_GET['ramp_sec'] : 0.0;
    if ($rate < 0.0 || $rate > 1.0) {
        $statusCode = 400;
        http_response_code($statusCode);
        echo json_encode(['error' => 'rate must be between 0.0 and 1.0']);
    } elseif ($rampSec < 0) {
        $statusCode = 400;
        http_response_code($statusCode);
        echo json_encode(['error' => 'ramp_sec must be >= 0']);
    } else {
        stop_all_faults($stateFile);
        $state = [
            'active_fault' => 'error_spike',
            'params' => ['rate' => $rate, 'ramp_sec' => $rampSec],
            'pids' => [],
            'started_at' => microtime(true),
        ];
        save_fault_state($stateFile, $state);
        $statusCode = 200;
        http_response_code($statusCode);
        echo json_encode(['active_fault' => 'error_spike', 'params' => $state['params']]);
    }
} elseif ($method === 'POST' && $route === '/fault/stop') {
    stop_all_faults($stateFile);
    $statusCode = 200;
    http_response_code($statusCode);
    echo json_encode(['active_fault' => null, 'params' => (object)[]]);
} elseif ($method === 'GET' && $route === '/fault/status') {
    $state = load_fault_state($stateFile);
    $statusCode = 200;
    http_response_code($statusCode);
    echo json_encode([
        'active_fault' => $state['active_fault'],
        'params' => empty($state['params']) ? (object)[] : $state['params'],
    ]);
} else {
    $statusCode = 404;
    http_response_code($statusCode);
    echo json_encode(['error' => 'not_found', 'service' => 'app-php']);
}

$latencyMs = round((hrtime(true) - $start) / 1e6, 2);
$nowMs = (int)floor(microtime(true) * 1000);
$timestamp = gmdate('Y-m-d\TH:i:s', (int)floor($nowMs / 1000)) . sprintf('.%03dZ', $nowMs % 1000);

$logLine = json_encode([
    'timestamp' => $timestamp,
    'route' => $route,
    'status_code' => $statusCode,
    'latency_ms' => $latencyMs,
], JSON_UNESCAPED_SLASHES) . "\n";

file_put_contents('php://stderr', $logLine);
