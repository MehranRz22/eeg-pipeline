"""Bad-channel detector (v3.1 rules) on synthetic recordings with known bad channels."""
import pytest

from eegpipe.preprocessing import detect_bad_channels, notch_and_highpass
from conftest import make_raw

DEAD, FLAT, DC = ["P1", "PO3"], ["FC4"], ["FC6"]


def run(cfg, ch, **kw):
    raw = make_raw(ch, **kw)
    notch_and_highpass(raw, cfg)
    hp = raw.copy().crop(2.0, raw.times[-1] - 2.0)
    cand = [c for c in ch if c != "Cz"]
    bads, crit, met = detect_bad_channels(hp, cand, cfg)
    return set(bads), crit


def test_dead_channels_flagged_flat(cfg, ch61):
    bads, crit = run(cfg, ch61, dead=DEAD)
    assert set(DEAD) <= set(crit["flat"]) and set(DEAD) <= bads


def test_exact_zero_channels_flagged_flat(cfg, ch61):
    bads, crit = run(cfg, ch61, zero=DEAD)
    assert set(DEAD) <= set(crit["flat"])


def test_hf_criterion_survives_exact_zero_channel(cfg, ch61):
    bads, crit = run(cfg, ch61, zero=["P1"], hf=["T7"])
    assert "T7" in crit["hf_noise"]


def test_low_amplitude_and_dc_channels_flagged_flat(cfg, ch61):
    bads, crit = run(cfg, ch61, flat=FLAT, dc=DC)
    assert set(FLAT + DC) <= set(crit["flat"])


def test_no_false_flat(cfg, ch61):
    bads, crit = run(cfg, ch61, dead=DEAD, flat=FLAT, dc=DC)
    assert set(crit["flat"]) == set(DEAD + FLAT + DC)


def test_clean_recording_has_no_bad_channels(cfg, ch61):
    bads, crit = run(cfg, ch61)
    assert bads == set()


@pytest.mark.parametrize("kw,expected,criterion", [
    (dict(hf=["T7"]), "T7", "hf_noise"),
    (dict(loud=["O1"]), "O1", "deviation"),
])
def test_noisy_and_loud_channels(cfg, ch61, kw, expected, criterion):
    bads, crit = run(cfg, ch61, **kw)
    assert expected in crit[criterion]
