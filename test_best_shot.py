from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

import best_shot
import scoring

NOW = datetime(2026, 1, 10, tzinfo=timezone.utc)


def shot(i, t, camera="Pixel", favorite=False, age=5):
    return SimpleNamespace(id=str(i), name=f"{i}.jpg", favorite=favorite, camera=camera, time=1000.0 + t,
                           created=NOW - timedelta(days=age))


def face(blink=0.1, smile=0.5, yaw=0, sharp=100.0, size=0.2):
    return {"size": size, "sharp": sharp, "read": {"blink": blink, "smile": smile, "yaw": yaw}}


def feat(*faces, sharp=100.0, light=0.5, emb=(1.0, 0.0)):
    return {"faces": list(faces), "sharp": sharp, "light": light, "emb": np.array(emb)}


def kept(*feats, **kwargs):
    run = [shot(i, i) for i in range(len(feats))]
    return [int(i) for i, v in scoring.pick(run, {str(i): f for i, f in enumerate(feats)}, **kwargs).items() if v["keep"]]


def test_weights_add_up():
    assert all(abs(sum(w.values()) - 1) < 1e-9 for w in (scoring.FACE, scoring.PEOPLE, scoring.PHOTO, scoring.SCENERY))


def test_expression_beats_sharpness():
    assert kept(feat(face(blink=0.9, sharp=300)), feat(face(sharp=100))) == [1]
    assert kept(feat(face(smile=0, sharp=300)), feat(face(smile=0.6, sharp=160))) == [1]


def test_unusable_photo_loses_even_with_a_smile():
    assert kept(feat(face(smile=0.3)), feat(face(smile=0.6, sharp=10))) == [0]


def test_everybody_counts():
    assert kept(feat(face(smile=0.6), face(blink=0.9)), feat(face(smile=0.4), face(smile=0.4))) == [1]


def test_missing_person_counts_as_unreadable():
    two = feat(face(), face())
    assert kept(feat(face()), two, two) == [1]


def test_bystanders_do_not_count():
    assert kept(feat(face(), face(blink=0.9, size=0.05), sharp=1), feat(face(smile=0.2))) == [0]


def test_scenery_is_judged_by_sharpness():
    assert kept(feat(sharp=50), feat(sharp=100)) == [1]


def test_other_moment_stays_unless_much_worse():
    other = {"emb": (0.6, 0.8)}
    assert kept(feat(face()), feat(face(smile=0.3), **other)) == [0, 1]
    assert kept(feat(face()), feat(face(blink=0.9, smile=0), **other)) == [0]
    assert kept(feat(face()), feat(face(smile=0.3), **other), one=True) == [0]


def test_series():
    run = [shot(1, 0), shot(2, 1), shot(3, 10), shot(4, 20)]
    feats = {"1": feat(), "2": feat(emb=(0, 1)), "3": feat(emb=(0, 1)), "4": feat()}
    assert [[s.id for s in g] for g in scoring.series(run, feats)] == [["1", "2", "3"], ["4"]]


def test_candidates():
    shots = [shot(1, 0), shot(2, 5), shot(3, 500), shot(4, 6, camera="Other"), shot(5, 7, camera=None)]
    assert [[s.id for s in r] for r in best_shot.candidates(shots, NOW)] == [["1", "2"]]
    assert best_shot.candidates([shot(1, 0), shot(2, 5, age=0)], NOW) == []  # the series may still be uploading


def test_favorite_is_never_offered():
    [(photos, v)] = best_shot.judge([shot(1, 0, favorite=True), shot(2, 1)], {"1": feat(face(blink=0.9)), "2": feat(face())})
    assert photos is None and v["1"]["keep"] and v["2"]["keep"]


def test_unreadable_photo_gets_no_verdict():
    [(photos, v)] = best_shot.judge([shot(1, 0), shot(2, 1)], {"1": feat(face())})
    assert photos is None and list(v) == ["1"] and v["1"]["keep"]


def test_group_is_written_before_verdicts(monkeypatch):
    calls = []
    monkeypatch.setattr(best_shot, "api", lambda *a: calls.append(a[:2]))
    best_shot.save([shot(1, 0)], {"1": {"keep": True}})
    assert calls == [("PUT", "/assets"), ("PUT", "/assets/metadata")]
