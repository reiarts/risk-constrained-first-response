cd /srv/phd_exp
nohup sh -c "until grep -qE \"GENALL|GENFAIL\" posthoc_latency_20261116/gen_status.txt 2>/dev/null; do sleep 30; done; grep -q GENALL posthoc_latency_20261116/gen_status.txt && for c in E0:trace E0:fix1.4 E1:fix0.5 E1:fix0.75 E1:fix1.0; do sh job_cell.sh \$c; done" > posthoc_latency_20261116/launch.log 2>&1 &
echo "대기 작업 걸림 $(date +%T)"
