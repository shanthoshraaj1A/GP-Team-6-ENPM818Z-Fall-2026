"""GP4: wall time per lock-step tick over a whole run, from its launch log.

    python3 tools/gp4_checks/gp4_tick_time.py ../results/gp4/logs/run_ekf.log ../results/gp4/logs/run_truth.log

From the sensor manager's 'Lock step on' line to its 'simulated time done'
line, divided by the tick count in 'Lock step: N timeouts in M ticks'.
"""
import re
import sys

for path in sys.argv[1:]:
    text = open(path).read()
    t_on = float(re.search(r'\[(\d+\.\d+)\] \[sensor_manager\]: Lock step on', text).group(1))
    t_end = float(re.search(r'\[(\d+\.\d+)\] \[sensor_manager\]: [\d.]+ s of simulated time done',
                            text).group(1))
    timeouts, ticks = map(int, re.search(r'Lock step: (\d+) timeouts in (\d+) ticks', text).groups())
    print(f'{path.split("/")[-1]}: {ticks} ticks, {timeouts} timeouts, {t_end - t_on:.1f} s wall time, '
          f'{1000 * (t_end - t_on) / ticks:.1f} ms per tick')
