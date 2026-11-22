set -e
B=/srv/phd_exp; O=$B/posthoc_stream_phone_20261117; mkdir -p $O; mv -f $B/export_step.py $O/; cp -f $B/vap_stream.py $O/
A=$B/confirm_dev/root_c3_71558/art/code/pkg
docker run --rm --cpus 4 -e PYTHONIOENCODING=utf-8 -e HOME=/tmp \
  -v $B/vap1:/work:ro -v $A:/pkg:ro -v $O:/o --entrypoint sh phd-vap1-snap:20261104 \
  -c "pip install -q onnx==1.17.0 onnxruntime==1.20.0 > /o/pip.log 2>&1; python3 /o/export_step.py /work/VoiceActivityProjection /work/v71/best.pt /pkg /o /work/val2/wav /o" > $O/export_step.log 2>&1 || { tail -40 $O/export_step.log; exit 3; }
grep STEPEXPORT $O/export_step.log | cut -c1-4000; ls -la $O
