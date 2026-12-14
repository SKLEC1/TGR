"""Portable entry points for the published architecture and shared evaluation.

Run from the package root. Commands never launch themselves or a job scheduler.
Raw data, initialization weights and external repositories
are supplied separately; see README.md and checkpoints.json.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/'src/evaluation'))
from formal_common import atomic_json, sha256

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def raw_location(value=None):
    locations=ROOT/'data/locations.json'
    return Path(value or (read(locations)['raw_root'] if locations.exists() else
                         ROOT/'data/raw/cassava_whitefly_v3/Cassava Whitefly Dataset')).resolve()

def run_script(relative, args):
    subprocess.run([sys.executable,'-X','utf8',str(ROOT/relative),*map(str,args)],
                   cwd=ROOT, check=True)

def prepare(args):
    raw=raw_location(args.raw_root)
    if not raw.is_dir():raise FileNotFoundError(raw)
    tiles=ROOT/'data/processed/tiles1280_o20'
    if tiles.exists():raise FileExistsError(f'Existing derived tiles preserved: {tiles}')
    atomic_json(ROOT/'data/locations.json',{'raw_root':str(raw)})
    run_script('src/data/prepare_yolo_tiles.py',[
        '--raw-root',raw,'--split-manifest',ROOT/'data_split.jsonl',
        '--output',tiles,'--tile-size',1280,'--overlap',.2,'--min-visible-fraction',.5,
        '--splits','train','val'])
    run_script('src/evaluation/export_coco_ground_truth.py',[
        '--raw-root',raw,'--split-manifest',ROOT/'data_split.jsonl',
        '--output',ROOT/'data/processed/coco_gt_v1','--splits','val','test'])

def make_view(args):
    import shutil
    import yaml
    cfg=read(args.config)
    directory=cfg.get('dataset_root') or str(Path(cfg['data']).parent)
    target=(ROOT/directory).resolve()
    if not target.is_relative_to(ROOT/'data/interim/baseline_views'):
        raise ValueError('Views must be private derived-input directories')
    if target.exists():raise FileExistsError(f'Existing view preserved: {target}')
    tiles=ROOT/'data/processed/tiles1280_o20'
    for split in ('train','val'):
        for kind in ('images','labels'):
            src=tiles/kind/split;dest=target/kind/split
            if not src.is_dir():raise FileNotFoundError(src)
            dest.mkdir(parents=True)
            for file in src.iterdir():
                if file.is_file():shutil.copy2(file,dest/file.name)
    (target/'dataset.yaml').write_text(yaml.safe_dump(
        {'path':str(target),'train':'images/train','val':'images/val','names':{0:'whitefly'}},
        sort_keys=False),encoding='utf-8')
    if cfg['model_id'] in ('rtdetr_r18','fasterrcnn_mobilenet_v3_fpn'):
        category=0 if cfg['model_id']=='rtdetr_r18' else 1
        run_script('src/data/export_tile_coco.py',['--dataset-root',target,
            '--project-root',ROOT,'--category-id',category])
    print(f'Private view prepared: {target}')

def train(args):
    cfg=read(args.config)
    backend={'rtdetr_r18':'rtdetr','fasterrcnn_mobilenet_v3_fpn':'fasterrcnn',
             'yolov5n_v7':'yolov5'}.get(cfg['model_id'],'ultralytics')
    os.environ['CASSAVA_RAW_ROOT']=str(raw_location(args.raw_root))
    command=['--config',Path(args.config).resolve()]+(['--resume'] if args.resume else [])
    run_script(f'scripts/train_formal_{backend}.py',command)

def checkpoint(model_id, override=None):
    item=next(m for m in read(ROOT/'checkpoints.json') if m['model_id']==model_id)
    weight=Path(override).resolve() if override else ROOT/item['file']
    if not weight.is_file():raise FileNotFoundError(weight)
    return item,weight

def make_pipeline(model_id, weights, configure=True):
    from formal_sliced_pipeline import FormalSlicedPipeline
    inputs={'weights':str(weights),'rtdetr_config':str(ROOT/'configs/models/rtdetr_r18_formal_v1.yaml')}
    return FormalSlicedPipeline(ROOT,model_id,inputs,configure=configure)

def predict(args):
    record,weights=checkpoint(args.model_id,args.weights)
    output=Path(args.output).resolve()
    if output.exists():raise FileExistsError(output)
    coco=read(args.coco_gt);raw=raw_location(args.raw_root)
    selected=sorted(coco['images'],key=lambda r:r['id'])
    if args.limit:selected=selected[:args.limit]
    pipeline=make_pipeline(args.model_id,weights)
    head = None
    head_parameters = 0
    head_digest = None
    if args.native_refinement or args.half_refinement:
        if args.model_id != "yolo26n_p2p3_context" or args.prune:
            raise ValueError("The supplied head was fitted to the directly trained P2/P3 detector.")
        from local_box_refiner import LocalBoxRefiner, refine_boxes
        head_path = ROOT / "checkpoints" / ("half_box_refiner.pt" if args.half_refinement else "native_box_refiner.pt")
        head = LocalBoxRefiner().cuda().eval()
        head.load_state_dict(pipeline.torch.load(head_path, map_location="cpu", weights_only=True))
        head_parameters = sum(p.numel() for p in head.parameters())
        head_digest = sha256(head_path)
    if args.prune:
        from goal_scale_pruning import prune_p2_prefix,prune_n_p3
        if args.prune=='p3':prune_n_p3(pipeline.detector.model,pipeline.torch)
        else:
            levels = {'p2': 1, 'p2p3': 2, 'p2p3p4': 3}
            prune_p2_prefix(pipeline.detector.model, pipeline.torch, keep_levels=levels[args.prune])
    predictions=[]
    for image in selected:
        decoded=pipeline.cv2.imread(str(raw/image['file_name']))
        if decoded is None:raise FileNotFoundError(raw/image['file_name'])
        result=pipeline.infer(decoded)
        if head is not None:
            result["boxes"] = refine_boxes(head, decoded, result["boxes"], half_resolution=args.half_refinement)
        for box,score in zip(result['boxes'],result['scores']):
            x,y,x2,y2=map(float,box)
            predictions.append({'image_id':int(image['id']),'category_id':1,
                                'bbox':[x,y,x2-x,y2-y],'score':float(score)})
    atomic_json(output/'predictions.json',predictions)
    atomic_json(output/'inference-summary.json',{
        'model_id':args.model_id,'images':len(selected),'image_ids':[i['id'] for i in selected],
        'weights_sha256':sha256(weights),'coco_gt_sha256':sha256(Path(args.coco_gt)),
        'deployed_parameters':sum(p.numel() for p in pipeline.detector.model.parameters()) + head_parameters,
        'native_refinement_sha256':head_digest if args.native_refinement else None,
        'half_refinement_sha256':head_digest if args.half_refinement else None,
        'pruning':args.prune,'validation_threshold':record['validation_threshold'],
        'limited_smoke_run':bool(args.limit)})

def evaluate(args):
    from final_metrics import fixed_metrics
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    coco=read(args.coco_gt)
    predictions=read(args.predictions)
    metrics,rows,log=fixed_metrics(coco,predictions,args.threshold,len(coco['images']))
    metrics.update(coco_gt_sha256=sha256(Path(args.coco_gt)),predictions_sha256=sha256(Path(args.predictions)))
    atomic_json(output/'metrics.json',metrics)
    atomic_json(output/'per-image-metrics.json',rows)
    (output/'coco-evaluation.log').write_text(log,encoding='utf-8')

def benchmark(args):
    import cv2
    import numpy as np
    import torch
    from formal_execution_mode import configure_common_mode
    from formal_sliced_pipeline import timing_sample_records
    from protocol import PROTOCOL
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    coco=read(args.coco_gt)
    raw=raw_location(args.raw_root)
    selected=timing_sample_records(coco)
    images=[cv2.imread(str(raw/r['file_name'])) for r in selected]
    if any(im is None for im in images):raise FileNotFoundError('An original image could not be decoded')
    configure_common_mode(torch,cv2)
    methods={mid:make_pipeline(mid,checkpoint(mid)[1],configure=False) for mid in args.models}
    for pipe in methods.values():
        for image in images[:PROTOCOL['warmup_images']]:pipe.infer(image)
    timings={mid:[] for mid in methods}
    ids=list(methods)
    for repeat in range(PROTOCOL['repeats']):
        for i,image in enumerate(images):
            offset=(repeat+i)%len(ids)
            order=ids[offset:]+ids[:offset]
            if (repeat+i)%2:order=order[::-1]
            for mid in order:
                torch.cuda.synchronize();start=time.perf_counter()
                methods[mid].infer(image)
                torch.cuda.synchronize()
                timings[mid].append((time.perf_counter()-start)*1000)
    rows={mid:{'mean_ms':float(np.mean(v)),'median_ms':float(np.median(v)),
               'p95_ms':float(np.percentile(v,95)),'measurements':len(v)} for mid,v in timings.items()}
    atomic_json(output/'timing.json',{'methods':rows,'protocol':PROTOCOL,
                'image_ids':[r['id'] for r in selected],'raw_ms':timings,
                'scope':'Decoded validation originals to fused boxes; three interleaved repeats.'})

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='stage',required=True)
    p=subs.add_parser('prepare');p.add_argument('--raw-root')
    p=subs.add_parser('view');p.add_argument('--config',required=True)
    p=subs.add_parser('train');p.add_argument('--config',required=True);p.add_argument('--raw-root');p.add_argument('--resume',action='store_true')
    p=subs.add_parser('predict');p.add_argument('--model-id',required=True);p.add_argument('--weights');p.add_argument('--raw-root');p.add_argument('--coco-gt',required=True);p.add_argument('--output',required=True);p.add_argument('--limit',type=int,default=0);p.add_argument('--prune',choices=['p2','p2p3','p2p3p4','p3'])
    refinement = p.add_mutually_exclusive_group()
    refinement.add_argument('--half-refinement', action='store_true', help='Apply the head fitted to half-resolution patches.')
    refinement.add_argument('--native-refinement', action='store_true', help='Refine each merged P2/P3 box from a 24-by-24 sample of the decoded photograph.')
    p=subs.add_parser('evaluate');p.add_argument('--coco-gt',required=True);p.add_argument('--predictions',required=True);p.add_argument('--threshold',type=float,required=True);p.add_argument('--output',required=True)
    p=subs.add_parser('benchmark');p.add_argument('--models',nargs='+',required=True);p.add_argument('--raw-root');p.add_argument('--coco-gt',required=True);p.add_argument('--output',required=True)
    args=parser.parse_args()
    if Path.cwd().resolve()!=ROOT:parser.error('Run from the TGR repository root.')
    {'prepare':prepare,'view':make_view,'train':train,'predict':predict,'evaluate':evaluate,'benchmark':benchmark}[args.stage](args)

if __name__=='__main__':main()
