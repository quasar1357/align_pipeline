import numpy as np
import pytest

image_io = pytest.importorskip("align_toolbox.foundation.image_io")
zarr = pytest.importorskip("zarr")

from align_pipeline import utils  # noqa: E402


def _output_store(tmp_path, n_t, shard_size):
    # Raw store with one shard, and a pre-created sharded output store for it.
    root = zarr.open_group(str(tmp_path / "raw" / "exp_Point0.zarr"), mode="w")
    root.create_array("s0", shape=(n_t, 1, 8, 8), chunks=(1, 1, 8, 8), dtype="uint8")
    root.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [
            {
                "axes": [{"name": a} for a in "tcyx"],
                "datasets": [{"path": "s0"}],
            }
        ],
    }
    raw_store = tmp_path / "raw" / "exp_Point0.zarr"
    inputs = [image_io.make_ref(raw_store, t) for t in range(n_t)]
    outputs = [image_io.output_ref(ref, str(tmp_path / "out")) for ref in inputs]
    image_io.create_output_stores(
        inputs, outputs, (8, 8), np.uint8, "yx", shard_size=shard_size
    )
    return outputs


def test_shard_jobs_group_by_output_shard(tmp_path):
    outputs = _output_store(tmp_path, 5, 2)
    jobs = utils.shard_jobs(list("abcde"), outputs)
    assert [inputs for inputs, _ in jobs] == [["a", "b"], ["c", "d"], ["e"]]


def test_shard_writer_writes_each_shard_once_complete(tmp_path):
    outputs = _output_store(tmp_path, 4, 2)
    writer = utils.ShardWriter(outputs)
    frame = np.ones((8, 8), dtype=np.uint8)

    writer.add(outputs[0], frame)
    assert not image_io.exists(outputs[0])  # shard 0 still incomplete
    writer.add(outputs[1], frame * 2)
    assert image_io.exists(outputs[0]) and image_io.exists(outputs[1])

    writer.add(outputs[2], frame * 3)  # t=3 never comes (e.g. failed image)
    writer.flush()
    assert np.array_equal(image_io.read_image(outputs[2]), frame * 3)
    assert not image_io.read_image(outputs[3]).any()
