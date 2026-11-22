D=/data/local/tmp/r1stream; cd $D; V="dalvikvm -Xmx1g -Djava.library.path=$D -cp classes.dex"
st() { echo "STATE $1 $(date +%T) $(dumpsys battery | grep -E '^  (level|temperature|AC powered|USB powered)' | tr -d ' ' | tr '\n' ' ') thermal $(dumpsys thermalservice | grep 'Thermal Status' | head -1)"; }
echo "DEVICE $(getprop ro.product.model) $(getprop ro.build.version.release) $(getprop ro.soc.model)"
st start
$V StreamBench parity $D 4
$V StreamBench parity $D 1
st parity
$V StreamBench bench $D 4 120
st bench4
$V StreamBench bench $D 1 120
st bench1
$V StreamBench rt $D 4 600 $D/rt4_trace.jsonl
st rt4
echo S24STREAMDONE
