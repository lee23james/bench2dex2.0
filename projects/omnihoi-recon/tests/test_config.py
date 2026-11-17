import json
import pytest
from omnihoi_recon.common import ROOT, config


def test_default_config_keeps_historical_sam3(monkeypatch):
    monkeypatch.delenv('OMNIHOI_CONFIG', raising=False)
    cfg = config()
    assert cfg == json.loads((ROOT / 'configs/phone_stand.json').read_text())
    assert cfg['segmentation_mode'] == 'shared_sam3_observation_control_not_sam3_1'


def test_config_environment_and_explicit_precedence(monkeypatch, tmp_path):
    selected = tmp_path / 'selected.json'
    selected.write_text(json.dumps({'observation_masks': 'new-mask.npz'}))
    monkeypatch.setenv('OMNIHOI_CONFIG', str(selected))
    assert config()['observation_masks'] == 'new-mask.npz'
    assert config('configs/phone_stand.json')['segmentation_mode'].startswith('shared_sam3_')


def test_relative_config_is_project_relative(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('OMNIHOI_CONFIG', 'configs/phone_stand.json')
    assert config() == config(ROOT / 'configs/phone_stand.json')


def test_missing_selected_config_never_silently_falls_back(monkeypatch, tmp_path):
    monkeypatch.setenv('OMNIHOI_CONFIG', str(tmp_path / 'missing.json'))
    with pytest.raises(FileNotFoundError):
        config()
