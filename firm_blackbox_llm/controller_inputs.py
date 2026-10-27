from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from .firm_core import FIRMConfig, FIRMController, PoincareKernel

VARIANTS = {
    'care': 'full', 'firm': 'full',
    'care_euclidean': 'cosine',
    'care_no_retention': 'no_retention',
    'care_binary_weight': 'binary_weight',
    'care_no_delayed_validation': 'no_delayed_validation',
    'care_no_anytime': 'no_anytime',
    'care_no_utility': 'no_utility',
}


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_object(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected a JSON object')
    return value


def controller_for_method(args, method, profile=False):
    paths = {name: getattr(args, name, None) for name in ('embeddings', 'controller_config', 'policy_utilities')}
    manifest = getattr(args, 'controller_inputs', None)
    if manifest:
        manifest_path = Path(manifest)
        entries = read_object(manifest_path)
        entry = entries.get(method, entries.get('*'))
        if not isinstance(entry, dict):
            raise ValueError(f'controller inputs must include {method}')
        for name in paths:
            if name not in entry:
                continue
            value = entry[name]
            if value:
                value = Path(value)
                paths[name] = str(value if value.is_absolute() else manifest_path.parent / value)
            else:
                paths[name] = None
    for name, path in paths.items():
        if not path or not Path(path).is_file():
            raise ValueError(f'{method} requires an existing {name} input file')
    config_raw = read_object(paths['controller_config'])
    overrides = {'theta': 'ltt_risk_tolerance', 'alpha': 'care_alpha', 'm_v': 'care_delay_window',
                 'gamma_r': 'care_retention_gamma', 'xi': 'care_validation_threshold'}
    for field, name in overrides.items():
        value = getattr(args, name, None)
        if value is not None:
            config_raw[field] = value
    config = FIRMConfig(**config_raw)
    embeddings = read_object(paths['embeddings'])
    utilities = read_object(paths['policy_utilities'])
    for value, split, name in ((embeddings, 'initialization', 'embeddings'), (utilities, 'validation', 'policy utilities')):
        provenance = value.get('provenance', {})
        if not isinstance(provenance, dict) or provenance.get('split') != split:
            raise ValueError(f'{name} must declare provenance.split={split}')
        if not isinstance(provenance.get('description'), str) or not provenance['description'].strip():
            raise ValueError(f'{name} requires a provenance description')
        for key in ('dataset', 'seed'):
            expected = getattr(args, 'dataset_name' if key == 'dataset' else 'seed', None)
            if key in provenance and provenance[key] != expected:
                raise ValueError(f'{name} provenance {key} does not match this run')
    variant = VARIANTS[method]
    calibration = utilities.get('calibration', {})
    normalized = json.loads(json.dumps(asdict(config)))
    if calibration.get('controller_config') != normalized:
        raise ValueError(f'{method}: utility calibration must match the effective controller configuration')
    if calibration.get('embeddings_sha256') != fingerprint(paths['embeddings']):
        raise ValueError(f'{method}: utility calibration does not match the embeddings')
    if calibration.get('variant', 'full') != variant:
        raise ValueError(f'{method}: utility calibration must match variant {variant}')
    kernel = PoincareKernel(embeddings['embeddings'], embeddings['curvature'], embeddings['sigma'])
    controller = FIRMController(config, kernel, utilities['utilities'], variant=variant, profile=profile)
    return controller, {'variant': variant, 'config': normalized,
                        'input_sha256': {key: fingerprint(path) for key, path in paths.items()}}
