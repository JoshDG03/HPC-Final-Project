import numpy as np
import pytest

from hpc import reference
from hpc.native import Cpu, Gpu, library_path


def example():
    # The odd 513th row starts a partial block for all three launch sizes.
    x = np.random.default_rng(5019).normal(size=(513, 4))
    x[:, 2] = 3.0
    x[::7, 3] = np.inf
    x[::9, 0] = np.nan
    x[:3] = [[-10000., 0., 3., -np.inf],
             [0., 0., 3., np.nan],
             [10000., 0., 3., np.inf]]
    model = dict(median=[0., 0., 3., 0.], mean=[0., 0., 3., 0.],
                 scale=[2., 1., 1., 1.], weights=[1., -0.5, 0., 0.25], intercept=0.0)
    return x, model


def agree(engine, x, model):
    expected = reference.probabilities(x, model)
    actual = engine.run()
    np.testing.assert_array_equal(engine.transformed, reference.transform(x, model))
    agreement = reference.agreement(expected, actual)
    assert agreement["max_abs_diff"] <= reference.ATOL
    assert agreement["outside_tolerance"] == agreement["label_mismatches"] == 0
    np.testing.assert_array_equal(actual[:3], [0., 0.5, 1.])
    np.testing.assert_array_equal(reference.labels(actual[:3]), [0, 1, 1])


@pytest.mark.parametrize(("threads", "schedule", "chunk"),
                         [(0, "static", 0), (1, "static", 0), (2, "static", 0),
                          (2, "dynamic", 3), (2, "guided", 3)])
def test_cpu(threads, schedule, chunk):
    raw, model = example()
    engine = Cpu(raw, **model, threads=threads, schedule=schedule, chunk=chunk)
    agree(engine, raw, model)
    assert engine.team_size == max(1, threads)
    assert engine.preprocess_seconds >= 0 and engine.score_seconds >= 0


def test_reuse_rank_buffer_and_empty_partition():
    raw, model = example()
    engine = Cpu(raw, **model)
    output = engine.run()
    raw[0] = raw[2]
    assert engine.run() is output and output[0] == 1.
    empty = Cpu(raw[:0], **model)
    assert empty.run().shape == (0,)
    assert empty.transformed.shape == (0, 4)


@pytest.mark.skipif(not library_path("gpu").exists(), reason="CUDA host library has not been built")
@pytest.mark.parametrize("block", [128, 256, 512])
def test_cuda_partial_block(block):
    raw, model = example()
    with Gpu(raw, **model, block=block) as engine:
        agree(engine, raw, model)
        baseline = Cpu(raw, **model).run()
        agreement = reference.agreement(baseline, engine.probability)
        assert agreement["outside_tolerance"] == agreement["label_mismatches"] == 0
        assert engine.kernel_seconds >= 0
    with pytest.raises(RuntimeError, match="closed"):
        engine.run()
