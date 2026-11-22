docker run --rm --entrypoint python3 -v /srv/phd_exp/train/hf:/root/.cache/huggingface vllm/vllm-openai:v0.11.0 -c "
from huggingface_hub import HfApi, snapshot_download
a=HfApi(); R='LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct'
full=[c.commit_id for c in a.list_repo_commits(R) if c.commit_id.startswith('e949c91dec92')][0]; print('FULL', full)
def lfs(rev): return {f.path:(f.lfs.sha256 if f.lfs else f.blob_id) for f in a.list_repo_tree(R, revision=rev, recursive=True) if hasattr(f,'blob_id')}
o=lfs(full); n=lfs('ccce25bd39c141fe053e0bc75818a8f5fe962802')
for k in sorted(set(o)|set(n)): print('F', k, 'same' if o.get(k)==n.get(k) else 'DIFF', 'old' if k in o else '', 'new' if k in n else '')
same_w = all(o.get(k)==n.get(k) for k in o if k.endswith('.safetensors'))
print('WEIGHTS_SAME', same_w)
if same_w:
    p=snapshot_download(R, revision=full, allow_patterns=['*.json','*.safetensors','*.py','*.txt','*.model','tokenizer*']); print('PATH', p)
"
df -h ~ | tail -1
