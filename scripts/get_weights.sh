set -e
cd /home/utsah/dev/synapse
uv pip install -q -p .venv torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -q -p .venv open_clip_torch
HF_HOME=$PWD/data/models .venv/bin/python -I -c "
import open_clip
m,_,_=open_clip.create_model_and_transforms('ViT-B-32',pretrained='laion2b_s34b_b79k')
open_clip.get_tokenizer('ViT-B-32');print('weights ok')"
