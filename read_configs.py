import yaml
import argparse
from easydict import EasyDict as edict


parser = argparse.ArgumentParser()
parser.add_argument('--message', type = str, default='hello world', help = "招呼")

args = parser.parse_args()

with open('./configs/test_1.yaml', 'r', encoding='utf-8') as f:
    cfg = edict(yaml.safe_load(f))
    
cfg.logs.message = args.message
print(cfg.logs.message)