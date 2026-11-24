"""Seeded image-only corruptions. Layouts are fixed before evaluating any model."""
import copy
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from rswm.visual_occlusion import polygon

CONDITIONS = ('clean', 'static_t', 'moving_t', 'clutter', 'texture', 'blur', 'composed', 'random_t', 'random_t_mild')
WALK_SIGMA_SCALE = {'random_t': 1.0, 'random_t_mild': 0.5}   # random_t_mild: the same random walk with sigma halved
WALK_MARGIN = 16          # random_t: the occluder centre is reflected into [margin, size - margin]
WALK_FRAMESKIP = 5        # sigma is set so that the displacement over one frameskip has std = half the occluder size


def foreground(image, env):
    x = np.asarray(image, dtype=float)
    if env == 'pusht':
        colors = np.array([[119, 136, 153], [143, 163, 184]])
        return np.linalg.norm(x[..., None, :]-colors, axis=-1).min(-1) <= 24
    if env != 'wall':
        raise ValueError(env)
    interior = np.zeros(x.shape[:2], bool)
    h, w = interior.shape
    interior[int(.15*h):int(.85*h), int(.15*w):int(.85*w)] = True
    wall = (x.max(-1) < 80) & interior
    agent = (x[..., 0] > x[..., 1]+40) & (x[..., 0] > x[..., 2]+40)
    return wall | agent


def occluder_size(spec, severity='strong'):
    """mean bounding-box extent (px) of the T occluder polygon at the given severity."""
    pts = np.asarray(polygon(spec, spec['scales'][severity]), dtype=float)
    return float(np.mean(pts.max(0)-pts.min(0)))


def walk_sigma(spec, scale=1.0):
    """per-env-step std of the random walk: size/2 over WALK_FRAMESKIP steps -> sigma = size / (2 sqrt(frameskip)); random_t_mild scale 0.5."""
    return occluder_size(spec, 'strong')/2/np.sqrt(WALK_FRAMESKIP)*scale


def walk_positions(spec, n, shape, scale=1.0):
    """random_t: occluder centre for env steps 0..n-1. One RNG per episode (spec['walk_seed']); x_{t+1} = x_t + N(0, sigma^2 I)
    per env step, reflected at the image border (WALK_MARGIN); starts at the layout centre at step 0. Deterministic in
    (walk_seed, t): the same walk continues across the frames of one episode / training window."""
    rng = np.random.default_rng(int(spec['walk_seed']))
    sigma = walk_sigma(spec, scale)
    lo = float(WALK_MARGIN); hi = (float(shape[1]-WALK_MARGIN), float(shape[0]-WALK_MARGIN))
    pos = np.array(spec['center'], dtype=float)
    out = [pos.copy()]
    for _ in range(max(0, n-1)):
        pos = pos+rng.normal(0., sigma, 2)
        for d in range(2):
            while pos[d] < lo or pos[d] > hi[d]:
                pos[d] = 2*lo-pos[d] if pos[d] < lo else 2*hi[d]-pos[d]
        out.append(pos.copy())
    return np.array(out)


def t_mask(shape, spec, severity, time=0, moving=False, random=False, walk_scale=1.0):
    s = copy.deepcopy(spec)
    if moving:
        phase = 2*np.pi*(time-s['origin'])/40
        s['center'][0] += s['amplitude']*np.sin(phase)
        s['center'][1] += .5*s['amplitude']*np.sin(2*phase)
    if random:
        s['center'] = walk_positions(spec, int(time)+1, shape, walk_scale)[int(time)].tolist()
    mask = Image.new('L', (shape[1], shape[0]), 0)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in polygon(s, s['scales'][severity])], fill=255)
    return np.asarray(mask) > 0


def make_layout(image, env, seed, origin=0):
    mask = foreground(image, env)
    yy, xx = np.where(mask)
    if len(xx) < 10:
        raise ValueError(f'No foreground in {env}')
    rng = np.random.default_rng(seed)
    s = {'seed': int(seed), 'env': env, 'origin': int(origin),
         'center': (np.array([xx.mean(), yy.mean()])+rng.uniform(-10, 10, 2)).tolist(),
         'angle': float(rng.uniform(-np.pi, np.pi)), 'scales': {},
         'color': [149, 146, 151], 'amplitude': 22.0}
    for lv, target in [('mild', .2), ('strong', .4)]:
        lo, hi, best = 0., 8., None
        for _ in range(24):
            scale = (lo+hi)/2
            s['scales'][lv] = scale
            coverage = float((mask & t_mask(image.shape, s, lv)).sum()/mask.sum())
            if best is None or abs(coverage-target) < best[0]:
                best = (abs(coverage-target), scale, coverage)
            if coverage < target:
                lo = scale
            else:
                hi = scale
        s['scales'][lv] = best[1]
        s[lv+'_initial_fraction'] = best[2]
        if best[0] > .04:
            raise ValueError(f'Partial occlusion calibration failed: {best}')
    s['distractors'] = [{'center': rng.uniform(24, 200, 2).tolist(),
                         'angle': float(rng.uniform(-np.pi, np.pi)),
                         'scale': float(rng.uniform(.45, .85))} for _ in range(5)]
    s['texture_phase'] = rng.uniform(-np.pi, np.pi, 2).tolist()
    s['texture_period'] = float(rng.uniform(12, 24))
    # random_t: the walk RNG of dataset frames; planning overrides it with a (task id, task seed) derived value.
    s['walk_seed'] = int(rng.integers(2**31-1))
    return s


def occluded_fraction(image, spec, condition, severity, time=0):
    if condition not in ('static_t', 'moving_t', 'composed', 'random_t', 'random_t_mild'):
        return 0.
    f = foreground(image, spec['env'])
    m = t_mask(image.shape, spec, severity, time, condition == 'moving_t', condition in WALK_SIGMA_SCALE, WALK_SIGMA_SCALE.get(condition, 1.0))
    return float((f & m).sum()/max(1, f.sum()))


def corrupt(image, spec, condition, severity='strong', time=0):
    if condition not in CONDITIONS or severity not in ('mild', 'strong'):
        raise ValueError((condition, severity))
    out = np.asarray(image).copy()
    if condition == 'clean':
        return out
    if condition == 'composed':
        # This combination is deliberately absent from adaptation training.
        out = corrupt(out, spec, 'texture', severity, time)
        out = corrupt(out, spec, 'static_t', severity, time)
        return corrupt(out, spec, 'blur', severity, time)
    if condition in ('static_t', 'moving_t', 'random_t', 'random_t_mild'):
        out[t_mask(out.shape, spec, severity, time, condition == 'moving_t', condition in WALK_SIGMA_SCALE, WALK_SIGMA_SCALE.get(condition, 1.0))] = spec['color']
    elif condition == 'clutter':
        layer = Image.new('RGB', (out.shape[1], out.shape[0]), 'white')
        draw = ImageDraw.Draw(layer)
        for obj in spec['distractors'][:2 if severity == 'mild' else 5]:
            x, y = obj['center']
            if spec['env'] == 'pusht':
                draw.polygon([tuple(p) for p in polygon(obj, obj['scale'])], fill=(119, 136, 153))
            else:
                radius = 4+obj['scale']*5
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=(255, 35, 35))
        layer = np.asarray(layer)
        # Render distractors behind all original nonwhite pixels, preserving real object/geometry.
        use = (out.min(-1) > 240) & (layer.min(-1) < 240)
        out[use] = layer[use]
    elif condition == 'texture':
        yy, xx = np.indices(out.shape[:2])
        p, q = spec['texture_phase']
        pattern = .5+.25*np.sin(2*np.pi*xx/spec['texture_period']+p)+.25*np.cos(2*np.pi*yy/spec['texture_period']+q)
        amplitude = 45 if severity == 'mild' else 110
        background = np.stack([255-amplitude*pattern, 255-amplitude*(1-pattern), 255-.7*amplitude*pattern], -1)
        use = out.min(-1) > 240
        out[use] = background[use].astype(out.dtype)
    elif condition == 'blur':
        radius = 1.2 if severity == 'mild' else 2.8
        out = np.asarray(Image.fromarray(np.round(out).clip(0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(radius))).astype(out.dtype)
    return out

