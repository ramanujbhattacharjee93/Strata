#!/bin/bash
# downtime window 2: device-hits A/C, then prefill traces B/C
D=/home/rambhatt/.local/state/strata-bench/loop-20261202; cd $D
$D/run_cfg.sh A-devhits parity decode reason
$D/run_cfg.sh C-devhits parity decode reason
for L in B C; do
  rm -f prof2/start-$L
  systemd-run --user --unit=strata-loop-test -q -p WorkingDirectory=/home/rambhatt/.local/opt/Strata-up -p Environment=MALLOC_ARENA_MAX=2 \
    /home/rambhatt/.local/opt/Strata-up/.venv/bin/python /home/rambhatt/.local/opt/Strata-up/terminal/serve/server.py --engine strata --config $D/prof2/$L.json --port 18081 --host 127.0.0.1
  while [ ! -f prof2/start-$L ]; do sleep 1; done
  echo "== prefill-trace $L"; python3 prof2/drive_pf.py prof2/$L.json prof2/start-$L 190
  sleep 12; systemctl --user stop strata-loop-test; sleep 8; systemctl --user reset-failed strata-loop-test 2>/dev/null
done
echo WINDOW2-DONE
