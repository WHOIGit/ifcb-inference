import os

import ifcbkit
import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torchvision.transforms import v2
from tqdm import tqdm

from ifcb_infer.cli import (
    get_embedding_output_path,
    get_output_path,
    get_providers,
    pad_batch,
    resolve_emit_embeddings,
    validate_score_output_model,
    write_embeddings,
    write_output,
)
from ifcb_infer.datasets_torch import IfcbBinsDataset

MAX_ORT_SESSION_INTRAOP_THREADS = 2
# Each worker decodes whole bins; past about 16 the GPU, not decoding, is the
# limit, and every worker holds its prefetched chunks in shared memory.
MAX_DECODE_WORKERS = 16


def available_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def default_worker_count(n_bins: int) -> int:
    cpus = available_cpu_count() - MAX_ORT_SESSION_INTRAOP_THREADS
    return max(0, min(MAX_DECODE_WORKERS, cpus, n_bins))


def get_bin_relative_path(args, bin_accessor):
    input_dir = args.bin_to_input_dir.get(bin_accessor)
    if not (input_dir and os.path.isdir(input_dir)):
        return None
    try:
        rel_path = os.path.relpath(bin_accessor, input_dir)
    except ValueError:
        return None
    bin_name = os.path.basename(bin_accessor)
    if rel_path == bin_name:
        return bin_name
    return os.path.join(os.path.dirname(rel_path), bin_name)


class BinChunks(IterableDataset):
    """Decodes args.BINS into chunks of at most ``chunk_size`` images.

    Worker k of N handles bins k, k+N, k+2N, ..., so a bin's chunks all come
    from one worker, in order. Each item is a dict with the bin's ``index`` in
    args.BINS, its ``pid``, the ``images`` (uint8, or None if there are none),
    their ``pids``, ``last`` (the bin's final chunk) and ``skipped`` (output
    already exists).
    """

    def __init__(self, args, chunk_size, transform):
        self.args = args
        self.chunk_size = chunk_size
        self.transform = transform

    def __iter__(self):
        info = get_worker_info()
        worker, n_workers = (info.id, info.num_workers) if info else (0, 1)
        listings = {}
        for index in range(worker, len(self.args.BINS), n_workers):
            yield from self.bin_chunks(index, listings)

    def bin_chunks(self, index, listings):
        bin_accessor = self.args.BINS[index]
        root_dir, bin_id = os.path.split(bin_accessor)
        if root_dir not in listings:
            listings[root_dir] = {
                entry["pid"]: entry
                for entry in ifcbkit.SyncIfcbDataDirectory(root_dir).list()
            }
        entry = listings[root_dir].get(bin_id)
        bin_pid = entry["pid"] if entry else bin_id

        bin_relative_path = get_bin_relative_path(self.args, bin_accessor)
        if self.args.embeddings_only:
            expected = get_embedding_output_path(self.args, bin_pid, bin_relative_path)
        else:
            expected = get_output_path(self.args, bin_pid, bin_relative_path)
        if os.path.exists(expected):
            yield self.item(index, bin_pid, [], [], last=True, skipped=True)
            return
        if entry is None:
            yield self.item(index, bin_pid, [], [], last=True)
            return

        images, pids = [], []
        for img, pid in IfcbBinsDataset.iter_bin_images(
            entry, transform=self.transform
        ):
            images.append(img)
            pids.append(pid)
            if len(images) == self.chunk_size:
                yield self.item(index, bin_pid, images, pids, last=False)
                images, pids = [], []
        yield self.item(index, bin_pid, images, pids, last=True)

    @staticmethod
    def item(index, bin_pid, images, pids, last, skipped=False):
        return {
            "index": index,
            "pid": bin_pid,
            "images": torch.stack(images) if images else None,
            "pids": pids,
            "last": last,
            "skipped": skipped,
        }


def main(args):
    providers = get_providers(args)
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = min(
        MAX_ORT_SESSION_INTRAOP_THREADS, available_cpu_count()
    )
    sess_options.inter_op_num_threads = 1
    ort_session = ort.InferenceSession(
        args.MODEL, sess_options=sess_options, providers=providers
    )

    validate_score_output_model(args, ort_session)
    emit_embeddings = resolve_emit_embeddings(args, ort_session)

    input0 = ort_session.get_inputs()[0]
    model_batch = input0.shape[0]
    img_size = input0.shape[-1]
    input_type = getattr(torch, input0.type[7:-1])

    dynamic_batching = True
    if isinstance(model_batch, str):
        assert (
            args.batch is not None
        ), "Must specify inference batch size for dynamically batched MODEL"
        inference_batchsize = args.batch
    else:
        assert (
            args.batch is None or model_batch == args.batch
        ), "MODEL is statically batched, inference batch size cannot be adjusted"
        dynamic_batching = False
        inference_batchsize = model_batch

    # Workers stop at uint8 images, a quarter of the bytes to pass back; the
    # main process converts whole batches to the model's input type.
    decode = v2.Compose([v2.Resize((img_size, img_size)), v2.ToImage()])
    to_input_type = v2.ToDtype(input_type, scale=True)

    workers = getattr(args, "workers", None)
    if workers is None:
        workers = default_worker_count(len(args.BINS))
    dataloader = DataLoader(
        BinChunks(args, inference_batchsize, decode),
        batch_size=None,
        num_workers=workers,
        prefetch_factor=2 if workers else None,
    )

    pbar = tqdm(
        total=len(args.BINS),
        desc=f"batchsize={inference_batchsize}",
        unit="bins",
        dynamic_ncols=False,
        ncols=80,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )
    # Workers decode several bins at once, so their chunks interleave; collect
    # each bin's outputs until its last chunk arrives.
    in_progress = {}
    for chunk in dataloader:
        if chunk["skipped"]:
            pbar.set_description(
                f"batchsize={inference_batchsize} (skipping {chunk['pid']})"
            )
            pbar.update(1)
            continue

        img_pids, scores, embeddings = in_progress.pop(chunk["index"], ([], [], []))
        if chunk["images"] is not None:
            batch = to_input_type(chunk["images"]).numpy()
            size_of_batch = batch.shape[0]

            if dynamic_batching or size_of_batch == inference_batchsize:
                outputs = ort_session.run(None, {input0.name: batch})
            else:
                batch = pad_batch(batch, inference_batchsize)
                outputs = ort_session.run(None, {input0.name: batch})
                outputs = [output[:size_of_batch] for output in outputs]

            scores.append(outputs[0])
            if emit_embeddings:
                embeddings.append(outputs[1])
            img_pids.extend(chunk["pids"])

        if not chunk["last"]:
            in_progress[chunk["index"]] = (img_pids, scores, embeddings)
            continue

        pbar.update(1)
        bin_pid = chunk["pid"]
        bin_relative_path = get_bin_relative_path(args, args.BINS[chunk["index"]])
        if not args.embeddings_only:
            score_matrix = np.concatenate(scores, axis=0) if scores else None
            write_output(args, bin_pid, img_pids, score_matrix, bin_relative_path)
        if emit_embeddings:
            embedding_matrix = (
                np.concatenate(embeddings, axis=0) if embeddings else None
            )
            write_embeddings(
                args, bin_pid, img_pids, embedding_matrix, bin_relative_path
            )
    pbar.close()
