"""Time each native detector on the same decoded photographs in three orders."""
import argparse
from pathlib import Path
import platform
import subprocess
import sys
import time

from formal_common import atomic_json, sha256
from reproduce import ROOT, checkpoint, make_pipeline, raw_location, read

REFINED = "p2p3_native"
TWO_GRID = "yolo26n_p2p3_context"


def measure(args):
    from formal_execution_mode import ForwardPrecisionProbe, require_probe_record
    from formal_sliced_pipeline import timing_sample_records
    from protocol import PROTOCOL

    model_id = TWO_GRID if args.model == REFINED else args.model
    entry, weight = checkpoint(model_id)
    digest = sha256(weight)
    if digest not in {entry['sha256'], entry.get('original_sha256')}:
        raise ValueError(f'Unexpected checkpoint for {args.model}')
    pipe = make_pipeline(model_id, weight)
    infer = pipe.infer
    head_digest = None
    head_parameters = 0
    if args.model == REFINED:
        from local_box_refiner import LocalBoxRefiner, refine_boxes

        head_path = ROOT / "checkpoints/native_box_refiner.pt"
        head_digest = sha256(head_path)
        manifest = read(ROOT / "release-manifest.json")
        recorded = next(row["sha256"] for row in manifest["files"]
                        if row["path"] == "checkpoints/native_box_refiner.pt")
        if head_digest != recorded:
            raise ValueError("Unexpected native refinement checkpoint")
        head = LocalBoxRefiner().cuda().eval()
        head.load_state_dict(pipe.torch.load(head_path, map_location="cpu", weights_only=True))
        head_parameters = sum(p.numel() for p in head.parameters())

        def infer(image):
            result = pipe.infer(image)
            result["boxes"] = refine_boxes(head, image, result["boxes"])
            return result

    sample = timing_sample_records(read(args.coco_gt))
    raw = raw_location(args.raw_root)

    def decode(record):
        path = raw / record['file_name']
        image = pipe.cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        return image

    for record in sample[:PROTOCOL['warmup_images']]:
        infer(decode(record))
    probe = ForwardPrecisionProbe(pipe.torch, pipe.cv2)
    with probe:
        infer(decode(sample[0]))
    precision = probe.capture(pipe.detector, 'after_warmup')
    require_probe_record(precision)
    parameters = sum(p.numel() for p in pipe.detector.model.parameters()) + head_parameters

    rows = []
    for record in sample:
        image = decode(record)
        pipe.torch.cuda.synchronize()
        start = time.perf_counter()
        result = infer(image)
        pipe.torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        if len(result['tile_rectangles']) != 8:
            raise ValueError(f"Expected eight tiles for image {record['id']}")
        rows.append(dict(image_id=record['id'], group=record['density_group'], elapsed_ms=elapsed))
    atomic_json(args.output / f'{args.repeat}_{args.model}.json', dict(
        model=args.model, repeat=args.repeat, rows=rows, weights_sha256=digest, head_sha256=head_digest,
        parameters=parameters, probe=precision,
        torch=str(pipe.torch.__version__), python=platform.python_version(), backend=pipe.backend))


def run(args):
    ids = [row['model_id'] for row in read(ROOT / 'checkpoints.json')]
    if args.with_native_refinement:
        ids.append(REFINED)
    half = len(ids) // 2
    orders = [ids, ids[::-1], ids[half:] + ids[:half]]
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / 'design.json', dict(orders=orders, warmup_images=20,
                validation_sha256=sha256(args.coco_gt), checkpoints_sha256=sha256(ROOT / 'checkpoints.json')))
    for repeat, order in enumerate(orders, 1):
        for mid in order:
            python = args.rtdetr_python if mid == 'rtdetr_r18' else sys.executable
            subprocess.run([str(python), '-X', 'utf8', str(Path(__file__).resolve()),
                            '--model', mid, '--repeat', str(repeat), '--raw-root', str(raw_location(args.raw_root)),
                            '--coco-gt', str(args.coco_gt), '--output', str(args.output)], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coco-gt', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--raw-root', type=Path)
    parser.add_argument('--rtdetr-python', type=Path)
    parser.add_argument('--with-native-refinement', action='store_true',
                        help='Include the native-pixel P2/P3 head in the matched comparison (Table 3).')
    parser.add_argument('--model', help=argparse.SUPPRESS)
    parser.add_argument('--repeat', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.model:
        measure(args)
    elif args.rtdetr_python and args.rtdetr_python.is_file():
        run(args)
    else:
        parser.error('--rtdetr-python must be the executable from the RT-DETR environment')
