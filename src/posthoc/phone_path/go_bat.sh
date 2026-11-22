sh job_ref.sh phone _bat_r0
sh job_score.sh _bat_r0
sh job_ref.sh phone _bat_r1
sh job_score.sh _bat_r1
cd /srv/phd_exp/posthoc_phone_path_20261117/phone && for i in $(seq 0 11); do cmp -s out_usb_r0_$i.f32 out_bat_r0_$i.f32 && cmp -s out_bat_r0_$i.f32 out_bat_r1_$i.f32 && cmp -s out_bat_r0_$i.f32 out_vap_r0_$i.f32 || echo DIFF $i; done; echo VAPOUT_CMP_DONE
