#!/bin/bash
# run_cfg.sh LABEL [parts...]: start the test server for LABEL on :18081, run the A/B, stop it
set -u
D=/home/rambhatt/.local/state/strata-bench/loop-20261202; L=$1; shift
cd $D
systemd-run --user --unit=strata-loop-test -q -p WorkingDirectory=/home/rambhatt/.local/opt/Strata-up -p Environment=MALLOC_ARENA_MAX=2 \
  /home/rambhatt/.local/opt/Strata-up/.venv/bin/python /home/rambhatt/.local/opt/Strata-up/terminal/serve/server.py \
  --engine strata --config $D/$L.json --port 18081 --host 127.0.0.1
python3 $D/loop_ab.py $D/$L.json $L "$@"
rc=$?
grep -a -E "loop adapter|loop:" $D/$L.log | head -5
systemctl --user stop strata-loop-test; sleep 5; systemctl --user reset-failed strata-loop-test 2>/dev/null
exit $rc
