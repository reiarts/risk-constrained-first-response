set -e
df -h ~ | tail -1
docker run --rm --entrypoint python3 -v /srv/phd_exp/train/hf:/root/.cache/huggingface vllm/vllm-openai:v0.11.0 -c "
from huggingface_hub import snapshot_download, HfApi
i=HfApi().model_info('LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct'); print('REV', i.sha)
p=snapshot_download('LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct', revision=i.sha, allow_patterns=['*.json','*.safetensors','*.py','*.txt','*.model','tokenizer*']); print('PATH', p)
import os; print('SIZE', sum(os.path.getsize(os.path.join(r,f)) for r,_,fs in os.walk(p) for f in fs))
"
df -h ~ | tail -1
