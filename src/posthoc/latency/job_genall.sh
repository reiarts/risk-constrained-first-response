cd /srv/phd_exp; nohup sh -c "sh job_gen.sh 20 2 E0 && sh job_gen.sh 8 1 E1 && echo GENALL > posthoc_latency_20261116/gen_status.txt || echo GENFAIL > posthoc_latency_20261116/gen_status.txt" > posthoc_latency_20261116/gen_all.log 2>&1 &
echo "시작 $(date +%T)"
