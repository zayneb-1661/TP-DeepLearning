#!/usr/bin/env python3
"""Extrait uniquement les mesures réellement enregistrées par TensorBoard.
Usage sur Arcadia: python exporter_courbes_tb.py
Produit des CSV dans figures_tb_csv/. Nécessite tensorboard, déjà installé.
"""
from pathlib import Path
import csv
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

wanted={
    'runs/simclr_e30':['train/loss','eval/knn_acc','train/lr'],
    'runs/cub_triplet':['train/loss','train/active_frac','val/recall@1'],
    'runs/cub_arcface':['train/loss','val/recall@1']
}
out=Path('figures_tb_csv');out.mkdir(exist_ok=True)
for path,tags in wanted.items():
    if not Path(path).exists():
        print('[ABSENT]',path);continue
    ea=EventAccumulator(path,size_guidance={'scalars':0});ea.Reload()
    present=ea.Tags().get('scalars',[])
    for tag in tags:
        if tag not in present:
            print('[ABSENT]',path,tag);continue
        dest=out/(Path(path).name+'_'+tag.replace('/','_').replace('@','at')+'.csv')
        with dest.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['step','value','wall_time'])
            for e in ea.Scalars(tag):w.writerow([e.step,e.value,e.wall_time])
        print('[OK]',dest)
