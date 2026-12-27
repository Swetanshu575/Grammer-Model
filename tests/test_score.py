import numpy as np

from score import cross_validate, summarise


def test_every_clip_gives_the_same_number_of_features():
    rng = np.random.default_rng(0)
    short, long = summarise(rng.normal(size=(5, 20))), summarise(rng.normal(size=(900, 20)))
    assert short.shape == long.shape == (40,)


def test_cross_validation_beats_the_baseline_when_there_is_a_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 6))
    y = np.clip(2.5 + x[:, 0], 0, 5)
    scores = cross_validate(x, y)
    assert scores["rmse"] < 0.7 * scores["baseline_rmse"] and scores["pearson"] > 0.8


def test_noise_does_not_look_like_a_good_model():
    rng = np.random.default_rng(1)
    scores = cross_validate(rng.normal(size=(120, 6)), rng.uniform(0, 5, 120))
    assert scores["pearson"] < 0.4
