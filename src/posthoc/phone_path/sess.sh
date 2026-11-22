# 충전 분리 세션(휴대폰에서 실행): 180초 분리 대기 → 대기 600초 → VAP 만 1회 → 통합 2회 · 화면 유지는 2분마다 WAKEUP 키 · 끝나면 sess_done
D=/data/local/tmp/r1path; cd $D; rm -f sess_done
(while [ ! -f $D/sess_done ]; do input keyevent 224; sleep 120; done) &
sleep 180
dalvikvm -Xmx1g -Djava.library.path=$D -cp classes3.dex PathRun idle $D 600 _idle > sess_idle.log 2>&1
dalvikvm -Xmx1g -Djava.library.path=$D -cp classes3.dex PathRun path $D 4 1 _vap vaponly > sess_vap.log 2>&1
dalvikvm -Xmx1g -Djava.library.path=$D -cp classes3.dex PathRun path $D 4 2 _bat > sess_bat.log 2>&1
touch sess_done
