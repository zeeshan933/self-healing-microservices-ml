<?php
// Background CLI worker for PHP fault injection (memory_leak or cpu_loop).
ini_set('memory_limit', '-1');

$mode = $argv[1] ?? '';
$param = (float)($argv[2] ?? 1.0);

if ($mode === 'memory_leak') {
    $mbPerSec = max(0.1, $param);
    $bytesPerTick = max(1024, (int)floor(($mbPerSec * 1024 * 1024) / 2));
    $leaked = [];
    while (true) {
        $leaked[] = str_repeat('A', $bytesPerTick);
        usleep(500000); // 0.5s
    }
} elseif ($mode === 'cpu_loop') {
    $workerIndex = (int)($argv[2] ?? 0);
    $numWorkers = max(1, (int)($argv[3] ?? 1));
    $rampSec = max(0.0, (float)($argv[4] ?? 0.0));
    $startTime = (float)($argv[5] ?? microtime(true));
    $sliceSec = 0.1;
    $h = 'burn';
    while (true) {
        $elapsed = microtime(true) - $startTime;
        $frac = $rampSec > 0.0 ? min(1.0, max(0.0, $elapsed / $rampSec)) : 1.0;
        $duty = max(0.0, min(1.0, $numWorkers * $frac - $workerIndex));
        $busySec = $sliceSec * $duty;
        $idleSec = $sliceSec - $busySec;
        if ($busySec > 0.0) {
            $endBusy = microtime(true) + $busySec;
            while (microtime(true) < $endBusy) {
                $h = hash('sha256', $h);
            }
        }
        if ($idleSec > 0.001) {
            usleep((int)($idleSec * 1000000));
        }
    }
}
