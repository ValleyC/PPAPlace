"""Load model architecture and feature/target semantics from a checkpoint."""

from pathlib import PurePath

import torch
from .model import PPAPredictor
from .targets import TARGET_CONVENTION


def checkpoint_exposure(checkpoint):
    """Collect recorded training/selection exposure, including model ancestry.

    Reserved test identities are not training or model-selection exposure.
    Group identities keep baseline/refined siblings out of a held-out report.
    """
    samples = {key: set() for key in ('train', 'validation')}
    groups = {key: set() for key in samples}
    ancestry = checkpoint.get('training_ancestry', {})
    for key in samples:
        for metadata in (checkpoint.get('split', {}), ancestry):
            samples[key].update(map(tuple, metadata.get(key, [])))
        for metadata in (checkpoint.get('split_groups', {}), ancestry.get('groups', {})):
            groups[key].update(map(tuple, metadata.get(key, [])))
    selection = checkpoint.get('native_adaptation_selection', {})
    samples['validation'].update(map(tuple, selection.get('validation_ids', [])))
    groups['validation'].update(map(tuple, selection.get('validation_groups', [])))
    for member in checkpoint.get('ensemble_members', []):
        member_samples, member_groups = checkpoint_exposure(member)
        for key in samples:
            samples[key].update(member_samples[key])
            groups[key].update(member_groups[key])
    return samples, groups


def portable_metadata(value):
    """Store filesystem paths as text, not OS-specific pathlib pickle objects."""
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, dict):
        return {key: portable_metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable_metadata(item) for item in value]
    if isinstance(value, tuple):
        return tuple(portable_metadata(item) for item in value)
    return value


def portable_checkpoint(checkpoint):
    """Copy metadata for cross-platform loading without rebuilding state dicts.

    In particular, keep PyTorch's OrderedDict and its module-version _metadata
    intact. This changes packaging only, not learned parameters or semantics.
    """
    return {
        key: (value if key == 'model_state_dict' else
              [portable_checkpoint(member) for member in value] if key == 'ensemble_members' else
              portable_metadata(value))
        for key, value in checkpoint.items()
    }


class MeanEnsemble(torch.nn.Module):
    """A differentiable mean of predictors with identical input/output semantics."""
    def __init__(self, members):
        super().__init__()
        if len(members) < 2:
            raise ValueError('An ensemble requires at least two predictors')
        self.members = torch.nn.ModuleList(members)

    def forward(self, *args, **kwargs):
        return torch.stack([member(*args, **kwargs) for member in self.members]).mean(0)


def validate_ensemble_members(members):
    if len(members) < 2:
        raise ValueError('An ensemble requires at least two checkpoints')
    first = members[0]
    keys = ('feature_version', 'feature_config', 'target_convention', 'norm_stats', 'split')
    for member in members:
        if 'ensemble_members' in member:
            raise ValueError('Nested ensembles are unsupported')
        if any(key not in member or member[key] != first.get(key) for key in keys):
            raise ValueError('Ensemble members must use identical features, targets, normalization, and splits')
        if member.get('target_transform', 'standardize') != first.get('target_transform', 'standardize'):
            raise ValueError('Ensemble target transforms differ')
        if member.get('target_convention') != TARGET_CONVENTION:
            raise ValueError('Ensembles require corrected lower-is-better checkpoints')


def predictor_from_checkpoint(checkpoint, device='cpu'):
    if 'ensemble_members' in checkpoint:
        validate_ensemble_members(checkpoint['ensemble_members'])
        model = MeanEnsemble([predictor_from_checkpoint(member, device)
                              for member in checkpoint['ensemble_members']]).to(device)
        source = checkpoint['ensemble_members'][0]
        for key in ('feature_version', 'feature_config', 'target_convention', 'norm_stats', 'split'):
            if checkpoint.get(key) != source[key]:
                raise ValueError(f'Ensemble metadata disagrees with members: {key}')
        if checkpoint.get('target_transform', 'standardize') != source.get('target_transform', 'standardize'):
            raise ValueError('Ensemble metadata disagrees with member target transform')
    else:
        config = checkpoint.get('model_config', {'cnn_downsample': False})
        model = PPAPredictor(**config).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
    model.target_convention = checkpoint.get('target_convention', 'raw_legacy')
    model.target_transform = checkpoint.get('target_transform', 'standardize')
    model.feature_version = checkpoint.get('feature_version', 'static_legacy')
    model.feature_config = checkpoint.get('feature_config', {})
    model.eval()
    return model


def load_predictor(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = predictor_from_checkpoint(checkpoint, device)
    return model, checkpoint


def require_cost_model(model):
    if getattr(model, 'target_convention', None) != TARGET_CONVENTION:
        raise ValueError('Gradient optimization requires a checkpoint trained with lower-is-better targets')
