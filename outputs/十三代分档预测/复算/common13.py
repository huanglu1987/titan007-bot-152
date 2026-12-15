"""仅处理本机球探历史与模拟数据。时间均为北京时间。"""
from pathlib import Path
from datetime import datetime,timedelta
from hashlib import sha256
import sys, json, csv, gzip
import numpy as np
O=Path(__file__).resolve().parents[2]
P=O/'球探胜平负'
T=O/'十二代独立预测'
D=O/'十三代分档预测'
V=O.parent/'work/v13'
W=V.parent/'v12'
sys.path.insert(0,str(P))
import bot12, predict
from model import LABELS
from dataset import csv_safe
from titan import ZONE
CODES=list(predict.EU)
def gz(file):
    with gzip.open(file) as f:
        yield from map(json.loads,f)
def rd(f):
    return json.loads(f.read_text())
def save(file,data):
    tmp=file.with_suffix(file.suffix+'.temp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(file)
def digest(file):
    return sha256(file.read_bytes()).hexdigest()
def cutoff(start):
    return (datetime.fromisoformat(start)-timedelta(hours=32)).strftime('%Y-%m-%d %H:%M')
def batch(at):
    return (datetime.fromisoformat(at)-timedelta(hours=12)).strftime('%Y-%m-%d')
def stamp():
    return datetime.now(ZONE).isoformat(timespec='seconds')
def textrows(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
