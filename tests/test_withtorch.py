import os
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image  # noqa: E402

from ifcb_infer import withtorch  # noqa: E402

# Bin pid -> number of images. Sizes straddle the batch size of 4.
BINS = {
    "D20260101T000000_IFCB1": 9,
    "D20260101T010000_IFCB1": 0,
    "D20260101T020000_IFCB1": 4,
}
N_CLASSES = 3


def fake_images(entry, transform=None, with_sources=True):
    # Image k of a bin is a flat gray square of value k, so its expected score
    # row can be recomputed from its pid.
    for k in range(1, BINS[entry["pid"]] + 1):
        img = transform(Image.new("RGB", (10, 7), (k, k, k)))
        yield img, f"{entry['pid']}_{k:05d}"


class FakeDataDirectory:
    def __init__(self, path):
        self.path = path

    def list(self):
        return [{"pid": pid} for pid in BINS]


class FakeSession:
    """Static batch of 4 at 8x8; scores are each image's mean pixel value in
    every column, and the embedding is the same value twice."""

    def __init__(self, *args, **kwargs):
        self.batches = []

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=[4, 3, 8, 8], type="tensor(float)")]

    def get_outputs(self):
        return [
            SimpleNamespace(name="scores", shape=[4, N_CLASSES]),
            SimpleNamespace(name="emb", shape=[4, 2]),
        ]

    def run(self, names, feeds):
        x = feeds["input"]
        self.batches.append(x.shape[0])
        mean = x.reshape(x.shape[0], -1).mean(axis=1, keepdims=True)
        return [np.repeat(mean, N_CLASSES, axis=1), np.repeat(mean, 2, axis=1)]


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(withtorch.ifcbkit, "SyncIfcbDataDirectory", FakeDataDirectory)
    monkeypatch.setattr(
        withtorch.IfcbBinsDataset, "iter_bin_images", staticmethod(fake_images)
    )
    session = FakeSession()
    monkeypatch.setattr(withtorch.ort, "InferenceSession", lambda *a, **k: session)
    written = {}

    def write_output(args, bin_pid, pids, score_matrix, bin_relative_path=None):
        written[bin_pid] = (list(pids), score_matrix, bin_relative_path)

    def write_embeddings(args, bin_pid, pids, embedding_matrix, bin_relative_path=None):
        written[bin_pid + ".emb"] = (list(pids), embedding_matrix, bin_relative_path)

    monkeypatch.setattr(withtorch, "write_output", write_output)
    monkeypatch.setattr(withtorch, "write_embeddings", write_embeddings)
    input_dir = tmp_path / "in"
    day = input_dir / "D20260101"
    day.mkdir(parents=True)

    def go(workers, embeddings=False, done=()):
        bins = [str(day / pid) for pid in BINS]
        args = SimpleNamespace(
            MODEL="model.onnx",
            BINS=bins,
            bin_to_input_dir={b: str(input_dir) for b in bins},
            batch=None,
            classes=None,
            cpuonly=True,
            workers=workers,
            embeddings=embeddings,
            embeddings_only=False,
            outdir=str(tmp_path / "out"),
            outfile="{SUBPATH}/{BIN}.csv",
            run_date_str="2026-01-01",
            model_name="model",
        )
        for pid in done:
            path = withtorch.get_output_path(args, pid, os.path.join("D20260101", pid))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").close()
        withtorch.main(args)
        return written, session

    return go


def expected_scores(pids):
    # ToDtype(float, scale=True) maps gray level k to k/255.
    values = np.array(
        [int(pid.rsplit("_", 1)[1]) / 255 for pid in pids], dtype=np.float32
    )
    return np.repeat(values[:, None], N_CLASSES, axis=1)


@pytest.mark.parametrize("workers", [0, 2])
def test_each_bin_gets_its_images_scores_in_order(run, workers):
    written, session = run(workers)

    pids, scores, rel = written["D20260101T000000_IFCB1"]
    assert pids == [f"D20260101T000000_IFCB1_{k:05d}" for k in range(1, 10)]
    np.testing.assert_allclose(scores, expected_scores(pids), rtol=1e-6)
    assert rel == os.path.join("D20260101", "D20260101T000000_IFCB1")

    pids, scores, _ = written["D20260101T020000_IFCB1"]
    assert len(pids) == 4
    np.testing.assert_allclose(scores, expected_scores(pids), rtol=1e-6)

    # A bin with no images is still reported, with no scores.
    assert written["D20260101T010000_IFCB1"] == (
        [],
        None,
        os.path.join("D20260101", "D20260101T010000_IFCB1"),
    )
    # The static batch of 4 is padded: 9 images -> 4+4+1(padded), 4 -> 4.
    assert sorted(session.batches) == [4, 4, 4, 4]


def test_embeddings_follow_the_scores(run):
    written, _ = run(workers=2, embeddings=True)
    pids, embeddings, _ = written["D20260101T000000_IFCB1.emb"]
    assert pids == written["D20260101T000000_IFCB1"][0]
    np.testing.assert_allclose(embeddings[:, 0], expected_scores(pids)[:, 0], rtol=1e-6)


def test_bins_with_output_are_skipped(run):
    written, session = run(workers=2, done=["D20260101T000000_IFCB1"])
    assert "D20260101T000000_IFCB1" not in written
    assert set(written) == {"D20260101T010000_IFCB1", "D20260101T020000_IFCB1"}
    assert session.batches == [4]


def test_default_worker_count_is_capped(monkeypatch):
    monkeypatch.setattr(withtorch, "available_cpu_count", lambda: 160)
    assert withtorch.default_worker_count(5000) == withtorch.MAX_DECODE_WORKERS
    assert withtorch.default_worker_count(3) == 3
    monkeypatch.setattr(withtorch, "available_cpu_count", lambda: 2)
    assert withtorch.default_worker_count(5000) == 0
