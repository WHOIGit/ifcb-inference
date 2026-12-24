import os

import numpy as np
import onnxruntime as ort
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
from ifcb_infer.datasets import IfcbBinDataset, IfcbBinImageTransformer, MyDataLoader


def available_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def main(args):
    providers = get_providers(args)
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = available_cpu_count()
    sess_options.inter_op_num_threads = 1
    ort_session = ort.InferenceSession(
        args.MODEL, sess_options=sess_options, providers=providers
    )

    validate_score_output_model(args, ort_session)
    emit_embeddings = resolve_emit_embeddings(args, ort_session)

    input0 = ort_session.get_inputs()[0]
    model_batch = input0.shape[0]
    img_size = input0.shape[-1]
    input_type = input0.type
    input_type = (
        getattr(np, input_type[7:-1]) if input_type != "tensor(float)" else np.float32
    )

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

    transformer = IfcbBinImageTransformer(img_size, dtype=input_type)

    pbar = tqdm(args.BINS, desc=f"batchsize={inference_batchsize}", unit="bins")
    for bin_accessor in pbar:
        img_pids = []
        score_matrix = None
        embedding_matrix = None

        bin_relative_path = None
        input_dir = args.bin_to_input_dir.get(bin_accessor)
        if input_dir and os.path.isdir(input_dir):
            try:
                rel_path = os.path.relpath(bin_accessor, input_dir)
                bin_name = os.path.basename(bin_accessor)
                if rel_path != bin_name:
                    rel_dir = os.path.dirname(rel_path)
                    bin_relative_path = os.path.join(rel_dir, bin_name)
                else:
                    bin_relative_path = bin_name
            except ValueError:
                bin_relative_path = None

        dataset = IfcbBinDataset(bin_accessor)
        dataloader = MyDataLoader(dataset, inference_batchsize, transformer)
        bin_pid = dataset.pid

        if args.embeddings_only:
            expected_output_path = get_embedding_output_path(
                args, bin_pid, bin_relative_path
            )
        else:
            expected_output_path = get_output_path(args, bin_pid, bin_relative_path)
        if os.path.exists(expected_output_path):
            pbar.set_description(
                f"batchsize={inference_batchsize} (skipping {bin_pid})"
            )
            continue

        for batch_tuple in dataloader:
            batch, batch_pids = batch_tuple[0], batch_tuple[1]
            size_of_batch = batch.shape[0]

            if dynamic_batching or size_of_batch == inference_batchsize:
                outputs = ort_session.run(None, {input0.name: batch})
            else:
                batch = pad_batch(batch, inference_batchsize)
                outputs = ort_session.run(None, {input0.name: batch})
                outputs = [output[:size_of_batch] for output in outputs]

            batch_score_matrix = outputs[0]
            if score_matrix is None:
                score_matrix = batch_score_matrix
            else:
                score_matrix = np.concatenate(
                    [score_matrix, batch_score_matrix], axis=0
                )

            if emit_embeddings:
                batch_embedding_matrix = outputs[1]
                if embedding_matrix is None:
                    embedding_matrix = batch_embedding_matrix
                else:
                    embedding_matrix = np.concatenate(
                        [embedding_matrix, batch_embedding_matrix], axis=0
                    )

            img_pids.extend(batch_pids)

        if not args.embeddings_only:
            write_output(args, bin_pid, img_pids, score_matrix, bin_relative_path)
        if emit_embeddings:
            write_embeddings(
                args, bin_pid, img_pids, embedding_matrix, bin_relative_path
            )
