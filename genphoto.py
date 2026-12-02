#!/usr/bin/env python3
"""GenPhoto — AI photo generation studio (frontend for Stable Diffusion Forge)"""

import base64, collections, hashlib, html, json, math, mimetypes, os, re, secrets, shutil, sqlite3, struct
import contextlib, threading, time, uuid
from datetime import datetime
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote
import urllib.request, urllib.error

# ── Config ───────────────────────────────────────────────────────────────────
PORT         = int(os.environ.get('GP_PORT', '7862'))
OUTPUTS_DIR  = Path(os.environ.get('GP_OUTPUTS_DIR', '/home/bartek/forge/outputs'))

FORGE_URL    = os.environ.get('GP_FORGE_URL',  'http://localhost:7860').rstrip('/')
COMFY_URL    = os.environ.get('GP_COMFY_URL', 'http://localhost:8189').rstrip('/')
COMFY_OUTPUTS = Path(os.environ.get('GP_COMFY_OUTPUTS', '/home/bartek/comfyui/output'))

# WAN 2.2 A14B (MoE: high+low noise expert) — wideo
WAN_CLIP_NAME       = 'umt5_xxl_fp8_e4m3fn_scaled.safetensors'
WAN_VAE_NAME        = 'Wan2.1_VAE.safetensors'

# Oficjalny negatyw Wan 2.2 — działa przy CFG > 1 (Wysoka / Maks) oraz z NAG.
WAN_DEFAULT_NEGATIVE = (
    '色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，'
    '最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，'
    '画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，'
    '杂乱的背景，三条腿，背景人很多，倒着走'
)

# Rejestr modeli wideo (skan dostępności na dysku, rozszerzalny o Q8_0 / FP8 aimdo / finetune'y).
VIDEO_MODELS = {
    'wan22_a14b_q4ks': {
        'label': 'Wan 2.2 A14B (Q4_K_S GGUF)',
        'family': 'wan22_moe',
        'loader': 'gguf',
        'te': WAN_CLIP_NAME,
        'te_device': 'default',
        'vae': WAN_VAE_NAME,
        'distilled': False,
        'fps': 16,
        'max_frames': 121,
        'allowed_profiles': ['szkic', 'wysoka', 'maks480', 'maks720'],
        't2v': {
            'unet_high': 'Wan2.2-T2V-A14B-HighNoise-Q4_K_S.gguf',
            'unet_low':  'Wan2.2-T2V-A14B-LowNoise-Q4_K_S.gguf',
            'lora_high': 'wan2.2_t2v_lightning_4steps_seko_v2_high_noise.safetensors',
            'lora_low':  'wan2.2_t2v_lightning_4steps_seko_v2_low_noise.safetensors',
        },
        'i2v': {
            'unet_high': 'Wan2.2-I2V-A14B-HighNoise-Q4_K_S.gguf',
            'unet_low':  'Wan2.2-I2V-A14B-LowNoise-Q4_K_S.gguf',
            'lora_high': 'wan2.2_i2v_lightning_4steps_seko_v1_high_noise.safetensors',
            'lora_low':  'wan2.2_i2v_lightning_4steps_seko_v1_low_noise.safetensors',
        },
    },
    'wan22_a14b_q6k': {
        'label': 'Wan 2.2 A14B (Q6_K GGUF)',
        'family': 'wan22_moe',
        'loader': 'gguf',
        'te': WAN_CLIP_NAME,
        'te_device': 'default',
        'vae': WAN_VAE_NAME,
        'distilled': False,
        'fps': 16,
        'max_frames': 121,
        'allowed_profiles': ['szkic', 'wysoka', 'maks480', 'maks720'],
        't2v': {
            'unet_high': 'Wan2.2-T2V-A14B-HighNoise-Q6_K.gguf',
            'unet_low':  'Wan2.2-T2V-A14B-LowNoise-Q6_K.gguf',
            'lora_high': 'wan2.2_t2v_lightning_4steps_seko_v2_high_noise.safetensors',
            'lora_low':  'wan2.2_t2v_lightning_4steps_seko_v2_low_noise.safetensors',
        },
        'i2v': {
            'unet_high': 'Wan2.2-I2V-A14B-HighNoise-Q6_K.gguf',
            'unet_low':  'Wan2.2-I2V-A14B-LowNoise-Q6_K.gguf',
            'lora_high': 'wan2.2_i2v_lightning_4steps_seko_v1_high_noise.safetensors',
            'lora_low':  'wan2.2_i2v_lightning_4steps_seko_v1_low_noise.safetensors',
        },
    },
    'wan22_a14b_q8': {
        'label': 'Wan 2.2 A14B (Q8_0 GGUF — maks jakość)',
        'family': 'wan22_moe',
        'loader': 'gguf',
        'te': WAN_CLIP_NAME,
        'te_device': 'default',
        'vae': WAN_VAE_NAME,
        'distilled': False,
        'fps': 16,
        'max_frames': 121,
        'allowed_profiles': ['szkic', 'wysoka', 'maks480', 'maks720'],
        't2v': {
            'unet_high': 'Wan2.2-T2V-A14B-HighNoise-Q8_0.gguf',
            'unet_low':  'Wan2.2-T2V-A14B-LowNoise-Q8_0.gguf',
            'lora_high': 'wan2.2_t2v_lightning_4steps_seko_v2_high_noise.safetensors',
            'lora_low':  'wan2.2_t2v_lightning_4steps_seko_v2_low_noise.safetensors',
        },
        'i2v': {
            'unet_high': 'Wan2.2-I2V-A14B-HighNoise-Q8_0.gguf',
            'unet_low':  'Wan2.2-I2V-A14B-LowNoise-Q8_0.gguf',
            'lora_high': 'wan2.2_i2v_lightning_4steps_seko_v1_high_noise.safetensors',
            'lora_low':  'wan2.2_i2v_lightning_4steps_seko_v1_low_noise.safetensors',
        },
    },
    'wan22_a14b_fp8': {
        'label': 'Wan 2.2 A14B (FP8 scaled + aimdo DynamicVRAM)',
        'family': 'wan22_moe',
        'loader': 'unet',
        'te': WAN_CLIP_NAME,
        'te_device': 'default',
        'vae': WAN_VAE_NAME,
        'distilled': False,
        'fps': 16,
        'max_frames': 121,
        'allowed_profiles': ['szkic', 'wysoka', 'maks480', 'maks720'],
        't2v': {
            'unet_high': 'wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors',
            'unet_low':  'wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors',
            'lora_high': 'wan2.2_t2v_lightning_4steps_seko_v2_high_noise.safetensors',
            'lora_low':  'wan2.2_t2v_lightning_4steps_seko_v2_low_noise.safetensors',
        },
        'i2v': {
            'unet_high': 'wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors',
            'unet_low':  'wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors',
            'lora_high': 'wan2.2_i2v_lightning_4steps_seko_v1_high_noise.safetensors',
            'lora_low':  'wan2.2_i2v_lightning_4steps_seko_v1_low_noise.safetensors',
        },
    },
}

# Awaryjny powrót do Q3_K_M: ustawić GP_WAN_FALLBACK_Q3=1 w .env.genphoto.
WAN_WEIGHTS_Q3_FALLBACK = {
    't2v': {
        'unet_high': 'Wan2.2-T2V-A14B-HighNoise-Q3_K_M.gguf',
        'unet_low':  'Wan2.2-T2V-A14B-LowNoise-Q3_K_M.gguf',
        'lora_high': 'wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors',
        'lora_low':  'wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors',
    },
    'i2v': {
        'unet_high': 'Wan2.2-I2V-A14B-HighNoise-Q3_K_M.gguf',
        'unet_low':  'Wan2.2-I2V-A14B-LowNoise-Q3_K_M.gguf',
        'lora_high': 'wan2.2_i2v_lightning_4steps_seko_v1_high_noise.safetensors',
        'lora_low':  'wan2.2_i2v_lightning_4steps_seko_v1_low_noise.safetensors',
    },
}
if os.environ.get('GP_WAN_FALLBACK_Q3') == '1':
    VIDEO_MODELS['wan22_a14b_q4ks']['t2v'] = WAN_WEIGHTS_Q3_FALLBACK['t2v']
    VIDEO_MODELS['wan22_a14b_q4ks']['i2v'] = WAN_WEIGHTS_Q3_FALLBACK['i2v']

DEFAULT_VIDEO_MODEL = os.environ.get('GP_DEFAULT_VIDEO_MODEL', 'wan22_a14b_fp8')
WAN_WEIGHTS = {
    't2v': VIDEO_MODELS[DEFAULT_VIDEO_MODEL]['t2v'],
    'i2v': VIDEO_MODELS[DEFAULT_VIDEO_MODEL]['i2v'],
}

# Profile jakości wideo (Szkic / Wysoka Hybrid 3-stage / Maks Non-Distilled).
VIDEO_PROFILES = {
    'szkic': {
        'label': 'Szkic (4 kroki, szybki podgląd)',
        'hint': 'Lightning 4 kroki (2 High + 2 Low), CFG=1, bez RIFE. Do sprawdzenia kadru i ruchu.',
        'steps': 4,
        'sampler': 'euler',
        'scheduler': 'simple',
        'shift_t2v': 5.0,
        'shift_i2v': 5.0,
        'cfg_high': 1.0,
        'cfg_low': 1.0,
        'default_res': '480p',
        'interpolate': False,
        'uses_accel_lora': True,
        'supports_nag': True,
        'min_steps': 2,
        'max_steps': 12,
    },
    'wysoka': {
        'label': 'Wysoka — Hybrid 3-etapowy (domyślny finał)',
        'hint': 'Etap 1: High BEZ Lightning (CFG 3.5 — usuwa efekt slow-mo i włącza negatyw), Etap 2: High+Lightning, Etap 3: Low+Lightning + RIFE 32 fps.',
        'steps': 8,
        'sampler': 'euler',
        'scheduler': 'simple',
        'shift_t2v': 5.0,
        'shift_i2v': 5.0,
        'cfg_high': 3.5,
        'cfg_low': 1.0,
        'default_res': '720p',
        'interpolate': True,
        'uses_accel_lora': True,
        'supports_nag': True,
        'min_steps': 6,
        'max_steps': 20,
    },
    'maks480': {
        'label': 'Maks — Non-Distilled (bez Lightning, pełne CFG)',
        'hint': 'Pełny MoE 30 kroków bez LoRA przyspieszających, pełne CFG (4.0/3.0 T2V, 3.5/3.5 I2V), prawdziwy negatyw, RIFE 32 fps. Maksymalna jakość twarzy i ruchu.',
        'steps': 30,
        'sampler': 'euler',
        'scheduler': 'simple',
        'shift_t2v': 8.0,
        'shift_i2v': 5.0,
        'cfg_high': 4.0,
        'cfg_low': 3.0,
        'cfg_i2v_high': 3.5,
        'cfg_i2v_low': 3.5,
        'default_res': '480p',
        'interpolate': True,
        'uses_accel_lora': False,
        'supports_nag': False,
        'min_steps': 12,
        'max_steps': 50,
    },
    'maks720': {
        'label': 'Maks 720p (24 kr., High CFG 3.5 / Low CFG 1.0)',
        'hint': 'Natywne 720p bez Lightning: High 3.5 CFG + Low 1.0 CFG (24 kroki) + RIFE 32 fps. Najwyższa natywna ostrość; możesz odpalić od razu albo w oknie nocnym.',
        'steps': 24,
        'sampler': 'euler',
        'scheduler': 'simple',
        'shift_t2v': 8.0,
        'shift_i2v': 5.0,
        'cfg_high': 3.5,
        'cfg_low': 1.0,
        'cfg_i2v_high': 3.5,
        'cfg_i2v_low': 1.0,
        'default_res': '720p',
        'interpolate': True,
        'uses_accel_lora': False,
        'supports_nag': False,
        'min_steps': 12,
        'max_steps': 36,
    },
}
DEFAULT_VIDEO_PROFILE = 'wysoka'

# SeedVR2 3B int8 — wbudowany upscaler wideo ComfyUI 0.43 (drugi prompt w tej samej dzierżawie GPU)
SEEDVR2_UNET = 'seedvr2_3b_int8_convrot.safetensors'
SEEDVR2_VAE  = 'seedvr2_ema_vae_fp16.safetensors'

KREA2_URL    = os.environ.get('GP_KREA2_URL', 'http://localhost:7870').rstrip('/')
DEEPSEEK_KEY   = os.environ.get('GP_DEEPSEEK_KEY', '')
DEEPSEEK_MODEL = os.environ.get('GP_DEEPSEEK_MODEL', 'deepseek-v4-flash')
AI_PROVIDER    = os.environ.get('GP_AI_PROVIDER', 'deepseek')
OR_KEY         = os.environ.get('GP_OR_KEY', '')
OR_MODEL       = os.environ.get('GP_OR_MODEL', 'nousresearch/hermes-4-405b')
OR_VISION_MODEL = os.environ.get('GP_OR_VISION_MODEL', 'qwen/qwen3-vl-235b-a22b-instruct')
LOCAL_VISION_URL   = os.environ.get('GP_LOCAL_VISION_URL', '').rstrip('/')
LOCAL_VISION_MODEL = os.environ.get('GP_LOCAL_VISION_MODEL', 'qwen2.5vl:32b')
DB_PATH      = Path(os.environ.get('GP_DB_PATH', '/home/bartek/genphoto.db'))
GP_USERNAME  = os.environ.get('GP_USERNAME', 'admin')
GP_PW_HASH   = os.environ.get('GP_PASSWORD_HASH', '')
COOKIE_NAME  = 'gp_sess'
GALLERY_URL  = os.environ.get('GP_GALLERY_URL', 'https://gallery.ebartnet.pl')
PORTAL_URL   = os.environ.get('GP_PORTAL_URL', 'https://images.ebartnet.pl')
PORTAL_KEY   = os.environ.get('GP_PORTAL_KEY', '')

if not GP_PW_HASH:
    raise SystemExit(
        'GP_PASSWORD_HASH not set. '
        'Run: python3 -c "import hashlib; print(hashlib.sha256(b\'pass\').hexdigest())"'
    )

# ── Database ──────────────────────────────────────────────────────────────────
_db_lock = threading.Lock()

@contextlib.contextmanager
def db():
    # UWAGA: sqlite3.Connection jako context manager zarzadza tylko transakcja
    # (commit/rollback), NIE zamyka polaczenia. Bez jawnego close() kazde
    # 'with db() as con' przecieka deskryptor pliku -> po ~1000 zapytaniach
    # proces uderza w limit 'open files' i pada z 'unable to open database file'.
    con = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        with con:
            yield con
    finally:
        con.close()

with db() as _c:
    _c.execute('''CREATE TABLE IF NOT EXISTS generations (
        id TEXT PRIMARY KEY, ts INTEGER, description TEXT,
        positive TEXT, negative TEXT, model TEXT,
        sampler TEXT, scheduler TEXT, steps INTEGER, cfg REAL,
        width INTEGER, height INTEGER, seed INTEGER, batch INTEGER,
        preset TEXT, paths TEXT
    )''')
    _c.execute('''CREATE TABLE IF NOT EXISTS edits (
        id TEXT PRIMARY KEY, ts INTEGER,
        description TEXT, positive TEXT, negative TEXT,
        model TEXT, sampler TEXT, scheduler TEXT,
        steps INTEGER, cfg REAL, denoising REAL,
        width INTEGER, height INTEGER, seed INTEGER,
        paths TEXT, source_path TEXT
    )''')
    # Trwałe ustawienia generowania per model — przeżywają restart procesu
    # (w przeciwieństwie do _auto_cache, który jest tylko w pamięci).
    # source: 'manual' (Bartek ręcznie zapisał) | 'civitai' (tag Base Model z Civitai)
    # | 'llm' (zgadnięte przez model językowy, fallback).
    _c.execute('''CREATE TABLE IF NOT EXISTS model_settings (
        model_name TEXT PRIMARY KEY,
        sampler TEXT, scheduler TEXT, steps INTEGER, cfg REAL,
        width INTEGER, height INTEGER, source TEXT, updated_ts INTEGER
    )''')
    # Osobna tabela metadanych wideo — NIE zmieniamy schematu `generations`
    # (10 pozycyjnych INSERT INTO generations VALUES (16x?)).
    _c.execute('''CREATE TABLE IF NOT EXISTS video_meta (
        gen_id TEXT PRIMARY KEY,
        parent_gen_id TEXT,
        model_key TEXT,
        profile TEXT,
        frames INTEGER,
        fps REAL,
        duration_s REAL,
        meta_json TEXT,
        ts INTEGER
    )''')
    # Kalibracja czasu kroku wideo (EMA) per model / klasa rozdzielczości / tryb CFG.
    _c.execute('''CREATE TABLE IF NOT EXISTS video_perf (
        model_key TEXT,
        res_class TEXT,
        cfg_mode TEXT,
        ema_s_per_step REAL,
        n INTEGER,
        ts INTEGER,
        PRIMARY KEY (model_key, res_class, cfg_mode)
    )''')

# ── Sessions ──────────────────────────────────────────────────────────────────
# token -> timestamp wygasniecia. Wczesniej byl to set() bez TTL i bez limitu:
# kazde zalogowanie dokladalo token, ktory zyl az do restartu procesu.
SESSIONS = {}
SESSION_TTL_S = 24 * 3600
_sess_lock = threading.Lock()

def session_new():
    tok = secrets.token_hex(32)
    now = time.time()
    with _sess_lock:
        for t in [t for t, exp in SESSIONS.items() if exp <= now]:
            SESSIONS.pop(t, None)
        SESSIONS[tok] = now + SESSION_TTL_S
    return tok

def session_valid(tok):
    if not tok:
        return False
    with _sess_lock:
        exp = SESSIONS.get(tok)
        if exp is None:
            return False
        if exp <= time.time():
            SESSIONS.pop(tok, None)
            return False
        return True

def session_drop(tok):
    with _sess_lock:
        SESSIONS.pop(tok, None)

# Rate-limit logowania: max LOGIN_MAX_TRIES nieudanych prob z jednego IP
# w oknie LOGIN_WINDOW_S. Bez tego haslo (gole sha256) jest do rozbicia brute-force.
LOGIN_MAX_TRIES = 5
LOGIN_WINDOW_S  = 300
_login_fails = {}            # ip -> [timestamp, ...]
_login_lock  = threading.Lock()

def login_blocked(ip):
    now = time.time()
    with _login_lock:
        hits = [t for t in _login_fails.get(ip, []) if now - t < LOGIN_WINDOW_S]
        _login_fails[ip] = hits
        return len(hits) >= LOGIN_MAX_TRIES

def login_note_fail(ip):
    now = time.time()
    with _login_lock:
        hits = [t for t in _login_fails.get(ip, []) if now - t < LOGIN_WINDOW_S]
        hits.append(now)
        _login_fails[ip] = hits
        # eviction: nie trzymaj wpisow dla IP ktore dawno nie probowaly
        if len(_login_fails) > 500:
            for k in [k for k, v in _login_fails.items() if not v or now - v[-1] > LOGIN_WINDOW_S]:
                _login_fails.pop(k, None)

def login_note_ok(ip):
    with _login_lock:
        _login_fails.pop(ip, None)
_auto_cache = {}  # model_name -> {settings, ts}
AUTO_CACHE_MAX = 300

def auto_cache_put(key, value):
    """Zapis z gornym limitem — bez tego cache rosl z kazdym nowym promptem."""
    if len(_auto_cache) >= AUTO_CACHE_MAX:
        for k in sorted(_auto_cache, key=lambda x: _auto_cache[x].get('ts', 0))[:AUTO_CACHE_MAX // 4]:
            _auto_cache.pop(k, None)
    _auto_cache[key] = value

# ── Jobs ──────────────────────────────────────────────────────────────────────
JOBS = {}
_jlock = threading.Lock()
TERMINAL_JOB_STATUSES = ('done', 'error', 'cancelled')


class JobCancelled(Exception):
    """Wyjątek sygnalizujący przerwanie zadania przez użytkownika lub timeout."""


def job_create():
    jid = uuid.uuid4().hex
    with _jlock:
        JOBS[jid] = {
            'status': 'queued',
            'phase': 'queued',
            'phase_label': 'W kolejce...',
            'images': [],
            'error': None,
            'seed': -1,
            't': time.time(),
            '_result_status': None,
        }
        if len(JOBS) > 60:
            terminal = [
                k for k in sorted(JOBS, key=lambda j: JOBS[j]['t'])
                if JOBS[k].get('status') in TERMINAL_JOB_STATUSES
            ]
            for k in terminal[:10]:
                del JOBS[k]
    return jid


def job_set(jid, **kw):
    with _jlock:
        if jid in JOBS:
            JOBS[jid].update(kw)


def job_finish(jid, status='done', **kw):
    """Zapisz wynik końcowy joba bez przedwczesnego otwierania statusu terminalnego.

    Końcowy status ('done'/'error'/'cancelled') publikuje dopiero koordynator
    w _execute_gpu_job PO zatrzymaniu backendu i potwierdzeniu powrotu embeddingu.
    """
    with _jlock:
        if jid in JOBS:
            JOBS[jid].update(kw)
            JOBS[jid]['_result_status'] = status


def job_get(jid):
    with _jlock:
        raw = JOBS.get(jid)
        if not raw:
            return {}
        return {k: v for k, v in raw.items() if not k.startswith('_')}


# ── GPU orchestration via system coordinator (/run/ai-system-gpu/lease.sock) ─
# Jeden nadrzędny koordynator GPU (ai-system-gpu.service) serializuje dostęp
# do RTX 3060 12 GB między GenPhoto, VM ai-system, lokalnym pi oraz Hermesem.
# Cykl życia każdego zadania w GenPhoto (także całych grup batch=4 / all_models / wideo):
#   queued -> waiting_for_lease -> unloading_embedding -> starting_backend
#   -> generating -> stopping_backend -> restoring_embedding -> done/error/cancelled
GP_COORDINATOR_SOCK = os.environ.get('GP_COORDINATOR_SOCK', '/run/ai-system-gpu/lease.sock')
GPU_QUEUE_MAX_DEPTH = 1      # 1 job w toku + 1 w kolejce
GPU_LEASE_WAIT_MAX_S = int(os.environ.get('GP_LEASE_WAIT_MAX_S', '1800'))
GPU_HEARTBEAT_S = 15

PHASE_LABELS = {
    'queued': 'W kolejce — czeka na zakończenie poprzedniego zadania...',
    'waiting_for_lease': 'Czekam na wolną kartę GPU (koordynator)...',
    'unloading_embedding': 'Zwalniam model embeddingu z VRAM...',
    'starting_backend': 'Uruchamiam backend GPU...',
    'generating': 'Generowanie...',
    'stopping_backend': 'Wyłączam backend GPU i zwalniam VRAM...',
    'restoring_embedding': 'Przywracam model embeddingu do VRAM...',
}

_queue_lock = threading.Lock()
_queue_cond = threading.Condition(_queue_lock)
_gpu_active_job = None
_gpu_pending = collections.deque()

# ── Metryki (ring buffer + JSONL, endpoint /api/metrics) ──────────────────────
_metrics = collections.deque(maxlen=200)
_mlock   = threading.Lock()

METRICS_LOG     = os.environ.get("GP_METRICS_LOG",
                                 os.path.expanduser("~/genphoto-metrics.jsonl"))
METRICS_LOG_MAX = int(os.environ.get("GP_METRICS_LOG_MAX", 64 * 1024 * 1024))


def _metrics_rotate():
    try:
        if os.path.getsize(METRICS_LOG) < METRICS_LOG_MAX:
            return
        os.replace(METRICS_LOG, METRICS_LOG + ".1")
    except OSError:
        pass


def _free_vram_mb():
    import subprocess as _sp
    r = _sp.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=5)
    return int(r.stdout.strip().splitlines()[0].strip())


def metric(event, **kw):
    entry = {'ts': int(time.time()), 'event': event}
    entry.update(kw)
    try:
        entry['vram_free_mb'] = _free_vram_mb()
    except Exception:
        pass
    with _mlock:
        _metrics.append(entry)
        try:
            _metrics_rotate()
            with open(METRICS_LOG, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass


def _service_for_backend(backend):
    return {
        'forge': 'forge',
        'krea2': 'krea2',
        'zimage': 'comfyui',
        'wanvideo': 'comfyui',
        'flux': 'comfyui',
    }.get(backend)


def _backend_display_name(backend):
    return {
        'forge': 'Forge',
        'krea2': 'Krea 2',
        'zimage': 'ComfyUI (Z-Image)',
        'flux': 'ComfyUI (FLUX / MOSS)',
        'wanvideo': 'ComfyUI (Wideo WAN 2.2)',
    }.get(backend, backend)


def _backend_health_url(backend, deep=False):
    if backend == 'forge':
        return FORGE_URL + '/sdapi/v1/sd-models'
    if backend == 'krea2':
        return KREA2_URL + '/health'
    if backend in ('zimage', 'wanvideo', 'flux'):
        return COMFY_URL + ('/object_info' if deep else '/system_stats')
    return None


def _wait_backend_health(backend, timeout_s=180, cancel_evt=None):
    url = _backend_health_url(backend, deep=True)
    if not url:
        return False
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if cancel_evt and cancel_evt.is_set():
            return False
        try:
            req = urllib.request.Request(url, headers={'User-Agent': _UA})
            with urllib.request.urlopen(req, timeout=8) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def _job_budget_s(kind, params):
    try:
        batch = max(1, int(params.get('batch', 1)))
    except (TypeError, ValueError):
        batch = 1
    extra = batch - 1
    if kind == 'flux' and params.get('model') == 'flux_moss_sft':
        return min(14000, 3000 * batch + 600)
    if kind == 'flux':
        return min(14000, 900 + extra * 600)
    if kind == 'zimage':
        return min(7200, 420 + extra * 240)
    if kind == 'krea2':
        return min(7200, 600 + extra * 300)
    if kind == 'krea2_batch':
        return 2400
    if kind == 'wanvideo':
        est_info = estimate_video_s(params)
        return est_info['budget_s']
    if kind == 'batch_all':
        return 4200
    # forge (txt2img / img2img / edit / portrait / pose)
    return min(7200, 600 + extra * 180)


def coordinator_status(timeout=5):
    import socket as _sock
    try:
        with _sock.socket(_sock.AF_UNIX, _sock.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(GP_COORDINATOR_SOCK)
            s.sendall(b'STATUS\n')
            data = b''
            while not data.endswith(b'\n'):
                chunk = s.recv(4096)
                if not chunk:
                    break
                data += chunk
            return json.loads(data.decode('utf-8').strip())
    except Exception:
        return None


def coordinator_cleanup(timeout=120):
    import socket as _sock
    with _sock.socket(_sock.AF_UNIX, _sock.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(GP_COORDINATOR_SOCK)
        s.sendall(b'CLEANUP\n')
        line = s.makefile('rb').readline(256).decode('utf-8', errors='replace').strip()
        return line == 'RESTORED', line


class GpuLease:
    """Klient protokołu v2 koordynatora ai-system-gpu z heartbeatem."""

    def __init__(self, sock_path=GP_COORDINATOR_SOCK):
        self.sock_path = sock_path
        self.sock = None
        self.rfile = None
        self.lease_id = None
        self._io_lock = threading.Lock()
        self._hb_stop = threading.Event()
        self._hb_thread = None
        self.lost = threading.Event()
        self.lost_reason = ''

    def _close_raw(self):
        try:
            if self.rfile:
                self.rfile.close()
        except Exception:
            pass
        try:
            if self.sock:
                self.sock.close()
        except Exception:
            pass
        self.rfile = None
        self.sock = None

    def _heartbeat_loop(self):
        while not self._hb_stop.wait(GPU_HEARTBEAT_S):
            if self._hb_stop.is_set():
                return
            with self._io_lock:
                if self._hb_stop.is_set():
                    return
                if not self.sock or not self.rfile:
                    self.lost_reason = 'socket_closed'
                    self.lost.set()
                    metric('lease_lost', lease_id=self.lease_id, reason=self.lost_reason)
                    return
                try:
                    self.sock.settimeout(15)
                    self.sock.sendall(b'PING\n')
                    resp = self.rfile.readline(64).decode('utf-8', errors='replace').strip()
                    if resp != 'PONG':
                        self.lost_reason = f'unexpected_resp:{resp or "eof"}'
                        self.lost.set()
                        metric('lease_lost', lease_id=self.lease_id, reason=self.lost_reason)
                        return
                except Exception as exc:
                    if not self._hb_stop.is_set():
                        self.lost_reason = f'ping_error:{str(exc)[:120]}'
                        self.lost.set()
                        metric('lease_lost', lease_id=self.lease_id, reason=self.lost_reason)
                    return

    def acquire(self, job_id, service, budget_s, on_state=None, cancel_evt=None, max_wait_s=GPU_LEASE_WAIT_MAX_S):
        import socket as _sock
        deadline = time.monotonic() + max_wait_s
        while True:
            if cancel_evt and cancel_evt.is_set():
                raise JobCancelled('Anulowano podczas oczekiwania na kartę GPU')
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Przekroczono czas oczekiwania na koordynator GPU ({max_wait_s}s)')

            s = _sock.socket(_sock.AF_UNIX, _sock.SOCK_STREAM)
            rf = None
            try:
                s.settimeout(120)
                s.connect(self.sock_path)
                rf = s.makefile('rb')
                s.sendall(f'ACQUIRE {job_id} {service} {int(budget_s)}\n'.encode('utf-8'))
                while True:
                    raw = rf.readline(256)
                    if not raw:
                        raise RuntimeError('Koordynator GPU zamknął połączenie przed READY')
                    line = raw.decode('utf-8', errors='replace').strip()
                    if line.startswith('STATE '):
                        st = line.split(' ', 1)[1].strip()
                        if on_state:
                            on_state(st, '')
                        continue
                    if line.startswith('READY '):
                        self.sock = s
                        self.rfile = rf
                        self.lease_id = line.split(' ', 1)[1].strip()
                        self._hb_stop.clear()
                        self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
                        self._hb_thread.start()
                        return self.lease_id
                    if line.startswith('BUSY') or line.startswith('GPU_BUSY'):
                        info = line.split(' ', 1)[1].strip() if ' ' in line else line
                        if on_state:
                            on_state('waiting_for_lease', info)
                        break
                    raise RuntimeError(f'Błąd koordynatora GPU: {line}')
            except JobCancelled:
                if rf:
                    rf.close()
                s.close()
                raise
            except OSError as exc:
                if rf:
                    try:
                        rf.close()
                    except Exception:
                        pass
                try:
                    s.close()
                except Exception:
                    pass
                raise RuntimeError(f'Brak połączenia z koordynatorem GPU ({self.sock_path}): {exc}')
            else:
                if rf:
                    rf.close()
                s.close()

            for _ in range(4):
                if cancel_evt and cancel_evt.is_set():
                    raise JobCancelled('Anulowano podczas oczekiwania na kartę GPU')
                time.sleep(0.5)

    def start_backend(self, service):
        with self._io_lock:
            if not self.sock or not self.rfile:
                raise RuntimeError('Brak aktywnej dzierżawy GPU')
            self.sock.settimeout(60)
            self.sock.sendall(f'START {service}\n'.encode('utf-8'))
            line = self.rfile.readline(256).decode('utf-8', errors='replace').strip()
            if not line.startswith('STARTED'):
                raise RuntimeError(f'Koordynator nie uruchomił {service}: {line}')

    def stop_backend(self):
        with self._io_lock:
            if not self.sock or not self.rfile:
                return
            try:
                self.sock.settimeout(60)
                self.sock.sendall(b'STOP\n')
                self.rfile.readline(256)
            except Exception:
                pass

    def finish(self, abort=False, on_state=None):
        self._hb_stop.set()
        if self._hb_thread and self._hb_thread.is_alive():
            self._hb_thread.join(timeout=2)
        with self._io_lock:
            if not self.sock or not self.rfile:
                return False
            cmd = b'ABORT\n' if abort else b'FINISH\n'
            restored = False
            try:
                self.sock.settimeout(120)
                self.sock.sendall(cmd)
                while True:
                    raw = self.rfile.readline(256)
                    if not raw:
                        break
                    line = raw.decode('utf-8', errors='replace').strip()
                    if line.startswith('STATE '):
                        st = line.split(' ', 1)[1].strip()
                        if on_state:
                            on_state(st, '')
                        continue
                    if line == 'RESTORED':
                        restored = True
                        break
                    if line.startswith('ERR '):
                        metric('coordinator_restore_error', error=line[:160])
                        break
            except Exception as exc:
                metric('coordinator_finish_error', error=str(exc)[:160])
            finally:
                self._close_raw()
            return restored


def _check_cancelled(params):
    evt = params.get('_cancel_evt')
    if evt is not None and evt.is_set():
        raise JobCancelled('Zadanie anulowane przez użytkownika')


def _validate_gpu_job(kind, backend, params):
    """Walidacja modelu, backendu i zasobów PRZED kolejką i PRZED dotknięciem GPU."""
    svc = _service_for_backend(backend)
    if not svc:
        return f'Nieznany backend: {backend}'

    if kind == 'wanvideo':
        return _validate_video_params(params)

    if kind == 'krea2_batch':
        _refresh_models_once()
        missing = []
        for ckpt in KREA2_BATCH_VARIANTS:
            entry = _find_model_entry(f'krea2_{ckpt}')
            if not entry or not entry.get('available', True):
                missing.append(ckpt)
        if missing:
            return 'Brak wariantów Krea 2 na dysku: ' + ', '.join(missing)
        return None

    if kind == 'batch_all':
        _refresh_models_once()
        with _models_lock:
            eligible = [
                m for m in _models_cache
                if m.get('backend') == 'forge' and m.get('available', True)
                and m.get('filename') and not m.get('is_flux')
            ]
        if not eligible:
            return 'Brak modeli Forge SDXL/SD1.5 na dysku'
        return None

    model = (params.get('model') or '').strip()
    if backend == 'zimage':
        try:
            _zimage_unet_name(params)
        except Exception as exc:
            return str(exc)
        return None

    if backend == 'flux':
        m = FLUX_MODELS.get(model)
        if not m:
            return (f'Nieznany model FLUX/MOSS: {model!r} '
                    f'(dostępne: {", ".join(FLUX_MODELS)})')
        try:
            _flux_check_files(m)
        except Exception as exc:
            return str(exc)
        return None

    if backend == 'krea2':
        if not model.startswith('krea2_'):
            return f'Wybrany model ({model!r}) nie należy do backendu Krea 2.'
        entry = _find_model_entry(model)
        if not entry:
            _refresh_models_once()
            entry = _find_model_entry(model)
        if not entry:
            return f'Nieznany model Krea 2: {model!r}'
        if not entry.get('available', True):
            return entry.get('reason') or f'Model Krea 2 niedostępny na dysku: {model}'
        return None

    if backend == 'forge':
        if not model:
            return 'Nie wybrano modelu Forge.'
        entry = _find_model_entry(model)
        if not entry:
            _refresh_models_once()
            entry = _find_model_entry(model)
        if not entry or entry.get('backend') != 'forge':
            return f'Nie znaleziono modelu Forge na dysku: {model!r}'
        if not entry.get('available', True):
            return entry.get('reason') or f'Model Forge niedostępny: {model}'
        return None

    return None


def gpu_queue_full():
    with _queue_lock:
        return _gpu_active_job is not None and len(_gpu_pending) >= GPU_QUEUE_MAX_DEPTH


def submit_gpu_job(kind, backend, target, params):
    """Zwaliduj i wstaw zadanie do kolejki FIFO koordynatora GPU."""
    err = _validate_gpu_job(kind, backend, params)
    if err:
        return None, err, 400
    with _queue_lock:
        if _gpu_active_job is not None and len(_gpu_pending) >= GPU_QUEUE_MAX_DEPTH:
            metric('queue_reject', backend=backend, kind=kind)
            return None, (
                'GPU zajęte — 1 generacja w toku i 1 w kolejce. '
                'Poczekaj na zakończenie.'
            ), 503
        jid = job_create()
        job_set(
            jid,
            status='queued',
            phase='queued',
            phase_label=PHASE_LABELS['queued'],
            backend=backend,
            kind=kind,
            model=str(params.get('model', '')),
        )
        rec = {
            'jid': jid,
            'kind': kind,
            'backend': backend,
            'service': _service_for_backend(backend),
            'target': target,
            'params': params,
            'cancel_evt': threading.Event(),
            'done_evt': threading.Event(),
            'enqueued_at': time.time(),
        }
        _gpu_pending.append(rec)
        _queue_cond.notify()
        return jid, None, 200


def cancel_gpu_job(jid):
    with _queue_lock:
        for idx, rec in enumerate(_gpu_pending):
            if rec['jid'] == jid:
                del _gpu_pending[idx]
                rec['cancel_evt'].set()
                rec['done_evt'].set()
                job_set(
                    jid,
                    status='cancelled',
                    phase='cancelled',
                    phase_label='Anulowano',
                    error='Zadanie anulowane przez użytkownika',
                )
                return True, 'Anulowano zadanie z kolejki'
        if _gpu_active_job and _gpu_active_job['jid'] == jid:
            _gpu_active_job['cancel_evt'].set()
            job_set(jid, phase_label='Anulowanie — zatrzymuję backend i przywracam embedding...')
            return True, 'Przerywam aktywne zadanie i zwalniam GPU...'
    return False, 'Zadanie nie jest aktywne ani w kolejce'


def _execute_gpu_job(rec):
    jid = rec['jid']
    kind = rec['kind']
    backend = rec['backend']
    svc = rec['service']
    target = rec['target']
    params = dict(rec['params'])
    cancel_evt = rec['cancel_evt']
    params['_cancel_evt'] = cancel_evt

    budget_s = _job_budget_s(kind, params)
    params['_budget_s'] = budget_s
    lease = GpuLease()
    lease_acquired = False
    abort = False
    final_status = 'error'
    final_error = None
    tj = time.time()
    job_set(jid, budget_s=budget_s)

    def _on_state(phase, detail=''):
        label = PHASE_LABELS.get(phase, phase)
        if phase == 'waiting_for_lease' and detail:
            label = f'Czekam na wolną kartę GPU ({detail})...'
        job_set(jid, status=phase, phase=phase, phase_label=label)

    try:
        # Opcjonalne okno nocne (01:00-06:00): tylko gdy użytkownik zaznaczy checkbox.
        # Czeka BEZ zajmowania GPU i bez zwalniania embeddingu.
        if params.get('night_window'):
            while True:
                if cancel_evt.is_set():
                    raise JobCancelled('Anulowano przed startem okna nocnego')
                now_h = datetime.now().hour
                if 1 <= now_h < 6:
                    break
                job_set(jid, status='queued', phase='scheduled',
                        phase_label='Zaplanowano na okno nocne (start o 01:00) — GPU wolne...')
                for _ in range(10):
                    if cancel_evt.is_set():
                        raise JobCancelled('Anulowano przed startem okna nocnego')
                    time.sleep(1)

        waited = int(time.time() - rec['enqueued_at'])
        if waited > 1:
            metric('queue_wait', backend=backend, kind=kind, waited_s=waited)

        _on_state('waiting_for_lease')
        lease_id = lease.acquire(
            job_id=jid,
            service=svc,
            budget_s=budget_s + 240,
            on_state=_on_state,
            cancel_evt=cancel_evt,
            max_wait_s=GPU_LEASE_WAIT_MAX_S,
        )
        lease_acquired = True
        metric('lease_acquired', backend=backend, service=svc, lease_id=lease_id, budget_s=budget_s)

        if cancel_evt.is_set():
            raise JobCancelled('Anulowano przed uruchomieniem backendu')

        job_set(
            jid,
            status='starting_backend',
            phase='starting_backend',
            phase_label=f'Uruchamiam {_backend_display_name(backend)}...',
        )
        metric('backend_autostart', backend=backend, service=svc)
        lease.start_backend(svc)
        ok_health = _wait_backend_health(backend, timeout_s=180, cancel_evt=cancel_evt)
        metric('backend_autostart_done', backend=backend, service=svc, ok=ok_health)
        if cancel_evt.is_set():
            raise JobCancelled('Anulowano podczas uruchamiania backendu')
        if not ok_health:
            raise RuntimeError(f'Backend {_backend_display_name(backend)} nie odpowiedział w czasie 180s.')

        if backend == 'forge':
            _refresh_forge_live_titles()

        job_set(jid, status='generating', phase='generating', phase_label='Generowanie...')
        metric('job_start', backend=backend, kind=kind, model=str(params.get('model', '')))
        tj = time.time()

        worker_done = threading.Event()
        worker_exc = [None]

        def _run_target():
            try:
                target(params, jid)
            except Exception as exc:
                worker_exc[0] = exc
            finally:
                worker_done.set()

        wt = threading.Thread(target=_run_target, daemon=True)
        wt.start()

        deadline = time.monotonic() + budget_s
        while not worker_done.wait(timeout=0.5):
            if cancel_evt.is_set():
                abort = True
                if backend in ('zimage', 'flux', 'wanvideo'):
                    try:
                        comfy_post('/interrupt', {}, timeout=5)
                    except Exception:
                        pass
                elif backend == 'forge':
                    try:
                        forge_post('/sdapi/v1/interrupt', {}, timeout=5)
                    except Exception:
                        pass
                lease.stop_backend()
                worker_done.wait(timeout=15)
                raise JobCancelled('Zadanie anulowane przez użytkownika')
            if lease.lost.is_set():
                abort = True
                if backend in ('zimage', 'flux', 'wanvideo'):
                    try:
                        comfy_post('/interrupt', {}, timeout=5)
                    except Exception:
                        pass
                elif backend == 'forge':
                    try:
                        forge_post('/sdapi/v1/interrupt', {}, timeout=5)
                    except Exception:
                        pass
                lease.stop_backend()
                worker_done.wait(timeout=15)
                raise RuntimeError(f'Utracono dzierżawę GPU (heartbeat): {lease.lost_reason or "brak odpowiedzi"}')
            if time.monotonic() >= deadline:
                abort = True
                metric('watchdog_fire', backend=backend, kind=kind, budget_s=budget_s)
                lease.stop_backend()
                worker_done.wait(timeout=15)
                raise RuntimeError(f'Watchdog: zadanie przekroczyło limit {budget_s}s — zatrzymano backend.')

        if worker_exc[0] is not None:
            raise worker_exc[0]

        with _jlock:
            cur = dict(JOBS.get(jid, {}))
        res_st = cur.get('_result_status')
        if res_st == 'done':
            final_status = 'done'
            final_error = cur.get('error')
        elif res_st == 'cancelled':
            final_status = 'cancelled'
            final_error = cur.get('error') or 'Zadanie anulowane'
        elif res_st == 'error':
            final_status = 'error'
            final_error = cur.get('error') or 'Nieznany błąd generowania'
        else:
            # Fallback gdyby wątek ustawił bezpośrednio status lub nic nie ustawił
            final_status = 'done' if cur.get('images') else 'error'
            final_error = cur.get('error')
    except JobCancelled as exc:
        abort = True
        final_status = 'cancelled'
        final_error = str(exc)
    except Exception as exc:
        abort = True
        final_status = 'error'
        final_error = str(exc)
    finally:
        if lease_acquired:
            job_set(
                jid,
                status='finalizing',
                phase='stopping_backend',
                phase_label=PHASE_LABELS['stopping_backend'],
            )
            restored = lease.finish(abort=abort, on_state=lambda st, _: job_set(
                jid,
                status='finalizing',
                phase=st,
                phase_label=PHASE_LABELS.get(st, st),
            ))
            metric('lease_released', backend=backend, service=svc, abort=abort, restored=restored)
        job_set(
            jid,
            status=final_status,
            phase=final_status,
            phase_label='Gotowe' if final_status == 'done' else (final_error or final_status),
            error=final_error,
        )
        metric('job_end', backend=backend, kind=kind, duration_s=int(time.time() - tj),
               final_status=final_status)


def _gpu_worker_loop():
    global _gpu_active_job
    while True:
        with _queue_lock:
            while not _gpu_pending:
                _queue_cond.wait()
            rec = _gpu_pending.popleft()
            _gpu_active_job = rec
        try:
            _execute_gpu_job(rec)
        except Exception as exc:
            metric('gpu_worker_error', error=str(exc)[:160])
        finally:
            rec['done_evt'].set()
            with _queue_lock:
                _gpu_active_job = None


_gpu_worker_started = False
_gpu_worker_start_lock = threading.Lock()


def ensure_gpu_worker():
    global _gpu_worker_started
    with _gpu_worker_start_lock:
        if not _gpu_worker_started:
            threading.Thread(target=_gpu_worker_loop, daemon=True).start()
            _gpu_worker_started = True


def gpu_run(kind, backend, target, params, jid=None):
    """Kompatybilnościowe wywołanie synchroniczne (np. dla skryptów testowych)."""
    ensure_gpu_worker()
    submitted_jid, err, _code = submit_gpu_job(kind, backend, target, params)
    if err:
        if jid:
            job_set(jid, status='error', error=err)
        return
    # Czekaj aż worker skończy to zadanie
    while True:
        st = job_get(submitted_jid)
        if st.get('status') in TERMINAL_JOB_STATUSES:
            if jid and jid != submitted_jid:
                job_set(jid, **st)
            return
        time.sleep(0.5)

# ── Presets ───────────────────────────────────────────────────────────────────
NEG = ('(worst quality:2), (low quality:2), (blurry:1.3), deformed, ugly, extra limbs, '
       'mutated hands, (bad anatomy:1.3), watermark, text, signature, cropped, '
       'painting, artwork, cartoon, anime, 3d render, digital art, illustration, '
       'plastic skin, fake, overexposed, oversaturated, unnatural skin')

PRESETS = [
    {'id':'krea_turbo','name':'Krea 2 Turbo','icon':'&#9889;',
     'model':'krea2_oss_turbo','sampler':'','scheduler':'',
     'steps':6, 'cfg':0.0, 'width':1024, 'height':1024, 'batch':2,
     'prefix':'',
     'negative': ''},
    {'id':'krea_raw',  'name':'Krea 2 Raw',  'icon':'&#127922;',
     'model':'krea2_oss_raw','sampler':'','scheduler':'',
     'steps':28, 'cfg':3.5,'width':1024, 'height':1024, 'batch':1,
     'prefix':'',
     'negative': ''},
    {'id':'krea_moody', 'name':'Krea 2 Moody', 'icon':'&#127917;',
     'model':'krea2_oss_moody','sampler':'','scheduler':'',
     'steps':6, 'cfg':0.0, 'width':1024, 'height':1024, 'batch':2,
     'prefix':'',
     'negative': ''},
    {'id':'krea_krea2gpt', 'name':'Krea 2 GPT', 'icon':'&#129504;',
     'model':'krea2_oss_krea2gpt','sampler':'','scheduler':'',
     'steps':6, 'cfg':0.0, 'width':1024, 'height':1024, 'batch':2,
     'prefix':'',
     'negative': ''},
    {'id':'krea_krealism', 'name':'Krealism', 'icon':'&#128247;',
     'model':'krea2_oss_krealism','sampler':'','scheduler':'',
     'steps':6, 'cfg':0.0, 'width':1024, 'height':1024, 'batch':2,
     'prefix':'',
     'negative': ''},
    {'id':'krea_redcraft', 'name':'RedCraft 3.0', 'icon':'&#128293;',
     'model':'krea2_oss_redcraft','sampler':'','scheduler':'',
     'steps':6, 'cfg':0.0, 'width':1024, 'height':1024, 'batch':2,
     'prefix':'',
     'negative': ''},
    {'id':'zimage_turbo', 'name':'Z-Image Turbo', 'icon':'&#127916;',
     'model':'zimage_turbo','sampler':'','scheduler':'',
     'steps':8, 'cfg':1.0, 'width':832, 'height':1216, 'batch':1,
     'prefix':'',
     'negative': ''},
    {'id':'moss_sft', 'name':'MOSS Image SFT', 'icon':'&#127807;',
     'model':'flux_moss_sft','sampler':'','scheduler':'',
     'steps':25, 'cfg':2.5, 'width':1024, 'height':1024, 'batch':1,
     'prefix':'', 'negative':''},
    # FLUX — ustawienia dobrane pod realphoto. Prefiks mówi modelowi językiem
    # fotografii (obiektyw, światło, faktura), bo na tym Krea dev reaguje
    # najmocniej; guidance 3.0 zamiast domyślnych 3.5 zdejmuje "wypolerowanie".
    {'id':'flux_photo', 'name':'FLUX Foto', 'icon':'&#128248;',
     'model':'flux1_krea_dev','sampler':'','scheduler':'',
     'steps':24, 'cfg':3.0, 'width':896, 'height':1152, 'batch':1,
     'prefix':'editorial photograph, 50mm lens, soft natural light, shallow depth '
              'of field, natural skin texture with visible pores, subtle film grain, ',
     'negative': ''},
    {'id':'flux_klein', 'name':'FLUX Klein 9B', 'icon':'&#129513;',
     'model':'flux2_klein_9b','sampler':'','scheduler':'',
     'steps':20, 'cfg':0.0, 'width':1024, 'height':1024, 'batch':1,
     'prefix':'',
     'negative': ''},
]

# ── Kategorie i opisy modeli (dla dropdownu — optgroup + tooltip) ─────────────
MODEL_CATEGORIES = ['Fotorealizm', 'Anime / Stylizowane', 'Krea 2', 'FLUX', 'Z-Image', 'Inne']

MODEL_INFO = {
    'animagine-xl-3.1': {'cat': 'Anime / Stylizowane', 'desc': 'Anime/ilustracje — żywe kolory, dobre do postaci 2D'},
    'illustriousXL_v01': {'cat': 'Anime / Stylizowane', 'desc': 'Baza anime/ilustracje, mocna stylizacja, dobre do postaci 2D'},
    'BigLove_fp16': {'cat': 'Fotorealizm', 'desc': 'Realistyczne portrety, kobiece sylwetki, miękkie oświetlenie'},
    'CyberRealisticPony_V8': {'cat': 'Fotorealizm', 'desc': 'Baza Pony, realistyczne twarze i ciała, dobra elastyczność promptów'},
    'CyberRealisticXLPlay_V10.0_FP16': {'cat': 'Fotorealizm', 'desc': 'Wariant CyberRealistic pod sceny bardziej stylizowane/NSFW'},
    'epicphotogasm_lastUnicorn': {'cat': 'Fotorealizm', 'desc': 'SD1.5, bardzo realistyczna skóra i portrety, mniejszy VRAM'},
    'epicrealism_pureEvolutionV5': {'cat': 'Fotorealizm', 'desc': 'SD1.5, uniwersalny realizm, dobry balans jakość/szybkość'},
    'epicrealismXL_vxviiCrystalclear': {'cat': 'Fotorealizm', 'desc': 'SDXL, ostry czysty realizm, dobre światło i tekstury skóry'},
    'intorealismUltra_v40': {'cat': 'Fotorealizm', 'desc': 'Najnowsza wersja IntoRealism, wysoka wierność portretów'},
    'intorealismUltra_Asian_v10': {'cat': 'Fotorealizm', 'desc': 'Wariant pod urodę azjatycką, DMD2+Light, wspiera negative prompt'},
    'juggernautXL_ragnarok': {'cat': 'Fotorealizm', 'desc': 'Bardzo wszechstronny — pełne sceny, editorial, nie tylko portrety'},
    'leosamsHelloworldXL_helloworldXL70': {'cat': 'Fotorealizm', 'desc': 'Popularny do portretów, naturalne oświetlenie'},
    'ponyRealism_V23ULTRA': {'cat': 'Fotorealizm', 'desc': 'Baza Pony, realizm + elastyczność promptów w stylu Pony'},
    'pornmaster_proSDXLV7': {'cat': 'Fotorealizm', 'desc': 'NSFW, sceny erotyczne, wysoka szczegółowość'},
    'realisticLustXL_v09': {'cat': 'Fotorealizm', 'desc': 'NSFW, realistyczna skóra i anatomia'},
    'RealVisXL_V5_fp16': {'cat': 'Fotorealizm', 'desc': 'Najostrzejszy detal twarzy spośród modeli SDXL, najlepszy do portretów'},
}

def get_model_info(name):
    info = MODEL_INFO.get(name)
    if info:
        return info
    nl = name.lower()
    if nl.startswith('krea2_'):
        return {'cat': 'Krea 2', 'desc': 'Model Krea 2 (MMDiT + Qwen3-VL)'}
    if nl.startswith('zimage'):
        return {'cat': 'Z-Image', 'desc': 'Z-Image Turbo — szybki, dobre portrety, GGUF przez ComfyUI'}
    if name in FLUX_MODELS:
        return {'cat': 'FLUX', 'desc': FLUX_MODELS[name]['desc']}
    return {'cat': 'Inne', 'desc': ''}

def build_model_optgroups(models):
    buckets = {c: [] for c in MODEL_CATEGORIES}
    for m in models:
        name = m.get('model_name', '')
        info = get_model_info(name)
        desc = m.get('reason') if not m.get('available', True) else info.get('desc', '')
        buckets.get(info['cat'], buckets['Inne']).append((name, desc, m.get('available', True)))
    out = ''
    for cat in MODEL_CATEGORIES:
        items = buckets[cat]
        if not items:
            continue
        out += f'<optgroup label="{html.escape(cat)}">'
        for name, desc, avail in sorted(items, key=lambda x: x[0].lower()):
            n = html.escape(name)
            d = html.escape(desc or '')
            label = n if avail else f'{n} (brak plików)'
            out += f'<option value="{n}" title="{d}" data-available="{1 if avail else 0}">{label}</option>'
        out += '</optgroup>'
    return out

# ── Forge API ─────────────────────────────────────────────────────────────────
# Cloudflare (forge-ravnet.ebartnet.pl) blokuje domyślny UA urllib jako bota — udajemy przeglądarkę.
_UA = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36'

def forge_get(path, timeout=10, base_url=None):
    base_url = base_url or FORGE_URL
    try:
        req = urllib.request.Request(f'{base_url}{path}', headers={'User-Agent': _UA})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except:
        return None

def forge_post(path, data, timeout=600, base_url=None):
    base_url = base_url or FORGE_URL
    raw = json.dumps(data).encode()
    req = urllib.request.Request(
        f'{base_url}{path}', data=raw,
        headers={'Content-Type': 'application/json', 'User-Agent': _UA}, method='POST'
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

_flux_cache = {}

# Cache list LoRA. Wczesniej kazde zadanie /api/loras robilo pelny glob() po
# katalogu — przy kazdym otwarciu strony i kazdym odswiezeniu listy.
# Kluczem waznosci jest mtime katalogu: dorzucenie/usuniecie pliku je uniewaznia.
_lora_cache = {}          # str(dir) -> (mtime, [nazwy])
_lora_cache_lock = threading.Lock()

def list_lora_names(directory, stem=False):
    key = str(directory)
    try:
        mtime = directory.stat().st_mtime
    except OSError:
        return []
    with _lora_cache_lock:
        hit = _lora_cache.get(key)
        if hit and hit[0] == mtime:
            return hit[1]
    try:
        names = sorted(
            (p.stem if stem else p.name)
            for p in directory.glob('*')
            if p.is_file() and p.suffix in ('.safetensors', '.pt', '.ckpt')
            and not p.name.startswith('put_')
        )
    except Exception:
        names = []
    with _lora_cache_lock:
        _lora_cache[key] = (mtime, names)
    return names


def krea_post(path, data, timeout=120):
    """POST to Krea 2 API and return (binary_image_data, headers_dict)"""
    raw = json.dumps(data).encode()
    req = urllib.request.Request(
        f'{KREA2_URL}{path}', data=raw,
        headers={'Content-Type': 'application/json'}, method='POST'
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), dict(r.headers)

# Katalog modeli offline (skan dysku + konfiguracji) — działa przy wyłączonych backendach GPU
_models_cache = []
_models_lock  = threading.Lock()
_forge_live_titles = {}   # model_name -> dokładny title z /sdapi/v1/sd-models po starcie Forge
_sha256_cache = {}        # (path, size, mtime_ns) -> sha256 hex
_sha256_lock  = threading.Lock()
_downloads    = {}   # job_id -> {url,filename,percent,status,error,bytes_done,size,ts}
DOWNLOADS_KEEP    = 40
DOWNLOADS_KEEP_S  = 3600

KREA2_UNIT_PATH = Path(os.environ.get('GP_KREA2_UNIT', '/home/bartek/.config/systemd/user/krea2.service'))
KREA2_DEFAULT_PATHS = {
    'oss_turbo':    '/home/bartek/krea-2/models/turbo_sharded',
    'oss_raw':      '/home/bartek/krea-2/models/raw_sharded',
    'oss_moody':    '/home/bartek/krea-2/models/moody_sharded',
    'oss_krea2gpt': '/home/bartek/krea-2/models/krea2gpt_sharded',
    'oss_krealism': '/home/bartek/krea-2/models/krealism_sharded',
    'oss_redcraft': '/home/bartek/krea-2/models/redcraft_sharded',
}
ZIMAGE_CLIP_NAME = 'Qwen3-4B-UD-Q5_K_XL.gguf'
ZIMAGE_VAE_NAME  = 'ae.safetensors'


def downloads_gc():
    """Usun stare zakonczone pobrania. Bez tego _downloads rosl bez konca."""
    now = time.time()
    for k in [k for k, v in list(_downloads.items())
              if v.get('status') in ('done', 'error')
              and now - v.get('ts', now) > DOWNLOADS_KEEP_S]:
        _downloads.pop(k, None)
    if len(_downloads) > DOWNLOADS_KEEP:
        for k in sorted(_downloads, key=lambda j: _downloads[j].get('ts', 0))[:-DOWNLOADS_KEEP]:
            if _downloads[k].get('status') in ('done', 'error'):
                _downloads.pop(k, None)


MODELS_DIR      = Path('/home/bartek/forge/models/Stable-diffusion')
LORAS_DIR       = Path(os.environ.get('GP_LORAS_DIR', '/home/bartek/comfyui/models/loras'))
FORGE_LORAS_DIR = Path('/home/bartek/forge/models/Lora')


def _krea2_configured_paths():
    paths = dict(KREA2_DEFAULT_PATHS)
    try:
        for line in KREA2_UNIT_PATH.read_text(encoding='utf-8').splitlines():
            m = re.match(r'^Environment=(OSS_[A-Z0-9_]+)=(.+)$', line.strip())
            if m:
                key = m.group(1).lower()
                paths[key] = m.group(2).strip()
    except OSError:
        pass
    return paths


def _path_ready(path_str):
    p = Path(path_str)
    if not p.exists():
        return False
    if p.is_dir():
        try:
            return any(p.iterdir())
        except OSError:
            return False
    return p.is_file() and p.stat().st_size > 0


def _forge_family_and_caps(stem, is_flux):
    if is_flux:
        return 'flux', ['generate', 'edit']
    sl = stem.lower()
    if any(k in sl for k in ('v1-5', 'v1_5', 'sd15', 'sd1.5', 'pruned', 'epicphotogasm', 'epicrealism_pure')):
        return 'sd15', ['generate', 'edit']
    if 'pony' in sl:
        return 'pony', ['generate', 'edit', 'portrait', 'pose']
    return 'sdxl', ['generate', 'edit', 'portrait', 'pose']


def _refresh_forge_live_titles():
    """Po uruchomieniu Forge pobierz mapę dokładnych tytułów modeli (/sdapi/v1/sd-models)."""
    try:
        items = forge_get('/sdapi/v1/sd-models', timeout=15) or []
        mapping = {}
        for m in items:
            mname = m.get('model_name') or ''
            title = m.get('title') or ''
            fname = m.get('filename') or ''
            if mname and title:
                mapping[mname] = title
            if fname and title:
                mapping[Path(fname).stem] = title
                mapping[Path(fname).name] = title
        with _models_lock:
            _forge_live_titles.update(mapping)
    except Exception:
        pass


def _file_sha256_cached(path_str):
    p = Path(path_str)
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    with _sha256_lock:
        hit = _sha256_cache.get(key)
        if hit:
            return hit
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    with _sha256_lock:
        if len(_sha256_cache) > 64:
            _sha256_cache.clear()
        _sha256_cache[key] = digest
    return digest


def _find_model_entry(model_name):
    with _models_lock:
        for m in _models_cache:
            if m.get('model_name') == model_name:
                return dict(m)
    return None


def _refresh_models_once(rescan_disk=False):
    """Zbuduj pełny katalog modeli ze skanu dysku — bez potrzeby uruchamiania backendów GPU."""
    global _models_cache
    data = []

    # 1. Forge (skan katalogu checkpointów na dysku)
    if MODELS_DIR.exists():
        for p in sorted(MODELS_DIR.iterdir(), key=lambda x: x.name.lower()):
            if not p.is_file() or p.name.startswith('.') or p.name.startswith('put_'):
                continue
            if p.suffix.lower() not in ('.safetensors', '.ckpt', '.pt'):
                continue
            fname = str(p)
            stem = p.stem
            flux = is_flux_checkpoint(fname)
            fam, caps = _forge_family_and_caps(stem, flux)
            data.append({
                'model_name': stem,
                'title': p.name,
                'filename': fname,
                'hash': '',
                'backend': 'forge',
                'family': fam,
                'is_flux': flux,
                'capabilities': caps,
                'available': True,
                'reason': '',
            })

    # 2. Krea 2 (z konfiguracji krea2.service + sprawdzenie obecności na dysku)
    for key, path_str in _krea2_configured_paths().items():
        ok = _path_ready(path_str)
        data.append({
            'model_name': f'krea2_{key}',
            'title': f'Krea 2 {key}',
            'filename': path_str,
            'hash': '',
            'backend': 'krea2',
            'family': 'krea2',
            'is_flux': False,
            'capabilities': ['generate'],
            'available': ok,
            'reason': '' if ok else f'Brak wag Krea 2 na dysku: {Path(path_str).name}',
        })

    # 3. ComfyUI: Z-Image Turbo
    z_unets = sorted(COMFY_UNET_DIR.glob('z_image_turbo-*.gguf')) if COMFY_UNET_DIR.exists() else []
    z_clip_ok = any((COMFY_MODELS_DIR / d / ZIMAGE_CLIP_NAME).exists() for d in ('text_encoders', 'clip'))
    z_vae_ok = (COMFY_MODELS_DIR / 'vae' / ZIMAGE_VAE_NAME).exists()
    z_ok = bool(z_unets) and z_clip_ok and z_vae_ok
    z_reason = ''
    if not z_ok:
        miss = []
        if not z_unets: miss.append('z_image_turbo-*.gguf')
        if not z_clip_ok: miss.append(ZIMAGE_CLIP_NAME)
        if not z_vae_ok: miss.append(ZIMAGE_VAE_NAME)
        z_reason = 'Brak plików Z-Image: ' + ', '.join(miss)
    data.append({
        'model_name': 'zimage_turbo',
        'title': 'Z-Image Turbo',
        'filename': '',
        'hash': '',
        'backend': 'zimage',
        'family': 'zimage',
        'is_flux': False,
        'capabilities': ['generate'],
        'available': z_ok,
        'reason': z_reason,
    })

    # 4. ComfyUI: FLUX + MOSS
    for fid, fm in FLUX_MODELS.items():
        missing = []
        for kind, names in (('unet', (fm['unet'],)), ('clip', fm['clip']), ('vae', (fm['vae'],))):
            for name in names:
                if not any((COMFY_MODELS_DIR / d / name).exists() for d in _FLUX_DIRS[kind]):
                    missing.append(name)
        data.append({
            'model_name': fid,
            'title': fm['title'],
            'filename': '',
            'hash': '',
            'backend': 'flux',
            'family': fm['family'],
            'is_flux': fm['family'] != 'moss',
            'capabilities': ['generate'],
            'available': not missing,
            'reason': '' if not missing else 'Brak plików w ComfyUI: ' + ', '.join(missing),
        })

    with _models_lock:
        _models_cache = data


# Reguły ustawień per "Base Model" z Civitai — deterministyczne, oparte na
# realnym tagu z metadanych modelu, nie na zgadywaniu z nazwy pliku.
CIVITAI_BASE_MODEL_RULES = [
    (('pony',),                {'sampler': 'DPM++ SDE', 'scheduler': 'Karras', 'steps': 28, 'cfg': 5.5, 'width': 1024, 'height': 1024}),
    (('illustrious',),         {'sampler': 'DPM++ 2M',  'scheduler': 'Karras', 'steps': 30, 'cfg': 7.0, 'width': 1024, 'height': 1024}),
    (('flux',),                {'sampler': 'Euler',     'scheduler': 'Simple', 'steps': 20, 'cfg': 1.0, 'width': 1024, 'height': 1024}),
    (('sdxl', 'xl'),           {'sampler': 'DPM++ SDE', 'scheduler': 'Karras', 'steps': 28, 'cfg': 5.5, 'width': 1024, 'height': 1024}),
    (('sd 1.5', 'sd1.5'),      {'sampler': 'DPM++ SDE', 'scheduler': 'Karras', 'steps': 28, 'cfg': 7.0, 'width': 832,  'height': 1216}),
]

def _civitai_settings_for_base_model(base_model):
    bl = (base_model or '').lower()
    for keys, settings in CIVITAI_BASE_MODEL_RULES:
        if any(k in bl for k in keys):
            return settings
    return None

def _extract_civitai_settings(data):
    """Z odpowiedzi Civitai (model-version) wyciągnij najlepsze dostępne ustawienia:
    najpierw prawdziwe metadane z przykładowych obrazów twórcy (najdokładniejsze),
    z fallbackiem do ogólnej reguły dla danego Base Model."""
    base_model = data.get('baseModel', '')
    rule = _civitai_settings_for_base_model(base_model) or {}

    samplers, schedulers, steps_list, cfg_list = [], [], [], []
    KNOWN_SCHEDULERS = ('Karras', 'Exponential', 'Normal', 'Simple', 'SGM Uniform')
    for img in (data.get('images') or [])[:10]:
        meta = img.get('meta') or {}
        if isinstance(meta.get('steps'), (int, float)):
            steps_list.append(meta['steps'])
        if isinstance(meta.get('cfgScale'), (int, float)):
            cfg_list.append(meta['cfgScale'])
        samp = (meta.get('sampler') or '').strip()
        if samp:
            parts = samp.rsplit(' ', 1)
            if len(parts) == 2 and parts[1] in KNOWN_SCHEDULERS:
                samplers.append(parts[0]); schedulers.append(parts[1])
            else:
                samplers.append(samp)

    def _median(lst):
        if not lst: return None
        s = sorted(lst)
        return s[len(s) // 2]

    def _mode(lst):
        return max(set(lst), key=lst.count) if lst else None

    if not (steps_list or cfg_list) and not rule:
        return None

    settings = {
        'sampler':   _mode(samplers) or rule.get('sampler', 'Euler a'),
        'scheduler': _mode(schedulers) or rule.get('scheduler', 'Karras'),
        'steps':     int(_median(steps_list) or rule.get('steps', 20)),
        'cfg':       float(_median(cfg_list) or rule.get('cfg', 5.5)),
        'width':     rule.get('width', 1024),
        'height':    rule.get('height', 1024),
    }
    return {'settings': settings, 'base_model': base_model}

def _save_model_settings(model_name, settings, source):
    """Zapisz ustawienia trwale — nigdy nie nadpisuj ręcznej (manual) poprawki Bartka."""
    with _db_lock:
        with db() as con:
            row = con.execute('SELECT source FROM model_settings WHERE model_name=?', (model_name,)).fetchone()
            if row and row['source'] == 'manual' and source != 'manual':
                return
            con.execute('''INSERT INTO model_settings (model_name, sampler, scheduler, steps, cfg, width, height, source, updated_ts)
                            VALUES (?,?,?,?,?,?,?,?,?)
                            ON CONFLICT(model_name) DO UPDATE SET
                                sampler=excluded.sampler, scheduler=excluded.scheduler,
                                steps=excluded.steps, cfg=excluded.cfg,
                                width=excluded.width, height=excluded.height,
                                source=excluded.source, updated_ts=excluded.updated_ts''',
                        (model_name, settings['sampler'], settings['scheduler'], settings['steps'],
                         settings['cfg'], settings['width'], settings['height'], source, int(time.time())))

def _get_saved_model_settings(model_name):
    """Trwałe ustawienia dla modelu (manual/civitai/llm), albo None jeśli brak."""
    with db() as con:
        row = con.execute(
            'SELECT sampler, scheduler, steps, cfg, width, height, source FROM model_settings WHERE model_name=?',
            (model_name,)
        ).fetchone()
    if not row:
        return None
    return {
        'settings': {k: row[k] for k in ('sampler', 'scheduler', 'steps', 'cfg', 'width', 'height')},
        'source': row['source'],
    }

def _fetch_civitai_version_json(url_or_version_id):
    """Pobierz JSON model-version z Civitai — po pełnym URL pobierania albo po samym ID wersji."""
    m = re.search(r'/api/download/models/(\d+)', url_or_version_id)
    version_id = m.group(1) if m else url_or_version_id
    req = urllib.request.Request(
        f'https://civitai.com/api/v1/model-versions/{version_id}',
        headers={'User-Agent': 'Mozilla/5.0'}
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode())

def _fetch_civitai_settings_by_hash(sha256):
    """Znajdź model po SHA256 pliku (dokładne trafienie w konkretną wersję) i wyciągnij ustawienia."""
    req = urllib.request.Request(
        f'https://civitai.com/api/v1/model-versions/by-hash/{sha256}',
        headers={'User-Agent': 'Mozilla/5.0'}
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode())
    return _extract_civitai_settings(data)

def _seed_settings_from_civitai_url(url, model_name):
    """Po pobraniu modelu z civitai(.red) — wyciągnij prawdziwe ustawienia i zapisz je trwale."""
    try:
        data = _fetch_civitai_version_json(url)
        result = _extract_civitai_settings(data)
        if result:
            _save_model_settings(model_name, result['settings'], 'civitai')
    except Exception:
        pass

# Allowlist zrodel pobierania. Bez niej /api/download-model przyjmowal dowolny
# URL (takze http://127.0.0.1:7860/... — SSRF do uslug na loopbacku).
DOWNLOAD_ALLOWED_HOSTS = (
    'civitai.com', 'civitai.red',
    'huggingface.co', 'cdn-lfs.huggingface.co', 'cdn-lfs-us-1.huggingface.co',
)
DOWNLOAD_MAX_BYTES = 30 * 1024 ** 3   # 30 GB — powyzej najwiekszych sensownych checkpointow
DOWNLOAD_MIN_FREE  = 5 * 1024 ** 3    # zostaw 5 GB zapasu na dysku

def download_url_rejected(url):
    """Zwraca komunikat bledu, jesli URL nie nadaje sie do pobrania. None = OK."""
    from urllib.parse import urlparse
    try:
        u = urlparse(url)
    except Exception:
        return 'nieprawidłowy URL'
    if u.scheme not in ('http', 'https'):
        return 'dozwolone tylko http/https'
    host = (u.hostname or '').lower()
    if not any(host == h or host.endswith('.' + h) for h in DOWNLOAD_ALLOWED_HOSTS):
        return f'niedozwolony host: {host or "?"} (dozwolone: civitai, huggingface)'
    return None

def _download_model_thread(job_id, url, dest_dir=None, refresh=True):
    import time as _t
    dest_dir = dest_dir or MODELS_DIR
    d = _downloads[job_id]
    try:
        req = urllib.request.Request(url, headers={
            'User-Agent': 'Mozilla/5.0',
            'Referer': 'https://civitai.red/'
        })
        with urllib.request.urlopen(req, timeout=30) as resp:
            cd = resp.headers.get('Content-Disposition', '')
            fname = ''
            for part in cd.split(';'):
                part = part.strip()
                if part.startswith('filename=') or part.startswith('filename*='):
                    fname = part.split('=', 1)[1].strip().strip('"').split("''")[-1]
                    break
            if not fname:
                fname = url.split('?')[0].rstrip('/').split('/')[-1]
            if not (fname.endswith('.safetensors') or fname.endswith('.ckpt') or fname.endswith('.pt')):
                fname += '.safetensors'
            fname = fname.replace('/', '_').replace('\\', '_')
            dest  = dest_dir / fname
            d['filename'] = fname
            d['status']   = 'downloading'
            size = int(resp.headers.get('Content-Length', 0) or 0)
            if size and size > DOWNLOAD_MAX_BYTES:
                raise RuntimeError(f'plik za duzy: {size / 1024**3:.1f} GB '
                                   f'(limit {DOWNLOAD_MAX_BYTES / 1024**3:.0f} GB)')
            free = shutil.disk_usage(dest_dir).free
            if size and free - size < DOWNLOAD_MIN_FREE:
                raise RuntimeError(f'za malo miejsca: wolne {free / 1024**3:.1f} GB, '
                                   f'plik {size / 1024**3:.1f} GB')
            d['size'] = size
            done = 0
            chunk = 1024 * 256
            with open(dest, 'wb') as f:
                while True:
                    buf = resp.read(chunk)
                    if not buf: break
                    f.write(buf)
                    done += len(buf)
                    # serwer moze klamac w Content-Length albo go nie podac
                    if done > DOWNLOAD_MAX_BYTES:
                        raise RuntimeError('przekroczono limit rozmiaru pobierania')
                    d['bytes_done'] = done
                    d['percent'] = int(done * 100 / size) if size else -1
        d['percent'] = 100
        d['status']  = 'done'
        if refresh:
            _refresh_models_once(rescan_disk=True)
            model_name = fname.rsplit('.', 1)[0]
            _seed_settings_from_civitai_url(url, model_name)
    except Exception as e:
        d['status'] = 'error'
        d['error']  = str(e)
        if d.get('filename'):
            p = dest_dir / d['filename']
            if p.exists(): p.unlink()

def _models_cache_worker():
    import time as _time
    while True:
        _time.sleep(300)
        try:
            _refresh_models_once()
        except Exception:
            pass


# ── InsightFace auto-crop ──────────────────────────────────────────────────
_face_app = None
_face_app_lock = threading.Lock()

def _get_face_app():
    global _face_app
    with _face_app_lock:
        if _face_app is None:
            try:
                import insightface
                app = insightface.app.FaceAnalysis(
                    name='antelopev2',
                    root='/home/bartek/forge/models/insightface',
                    providers=['CPUExecutionProvider']
                )
                app.prepare(ctx_id=0, det_size=(1280, 1280))
                _face_app = app
            except Exception as e:
                _face_app = None
        return _face_app

def _crop_face_with_status(image_b64: str, padding: float = 0.40):
    """Zwraca (face_b64, detected). Jeśli brak twarzy: (oryginał, False)."""
    try:
        import numpy as np, cv2
        raw = base64.b64decode(image_b64)
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        app = _get_face_app()
        if app is None:
            return image_b64, False
        faces = app.get(img)
        if not faces:
            return image_b64, False
        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        fw, fh = x2 - x1, y2 - y1
        pad_x = int(fw * padding)
        pad_y = int(fh * padding)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        cropped = img[cy1:cy2, cx1:cx2]
        ch, cw = cropped.shape[:2]
        if cw < 512 or ch < 512:
            scale = 512 / min(cw, ch)
            new_w, new_h = int(cw * scale), int(ch * scale)
            cropped = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        _, buf = cv2.imencode('.jpg', cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return base64.b64encode(buf).decode(), True
    except Exception:
        return image_b64, False

def auto_crop_face(image_b64: str, padding: float = 0.40) -> str:
    face_b64, _ = _crop_face_with_status(image_b64, padding)
    return face_b64

def is_flux_checkpoint(filename):
    if filename in _flux_cache:
        return _flux_cache[filename]
    try:
        with open(filename, 'rb') as f:
            n = int.from_bytes(f.read(8), 'little')
            header = json.loads(f.read(n))
        result = any('double_blocks' in k for k in header.keys())
    except Exception:
        result = False
    if len(_flux_cache) > 500:
        _flux_cache.clear()
    _flux_cache[filename] = result
    return result

def resolve_model(model_name):
    with _models_lock:
        models = list(_models_cache)
        live_titles = dict(_forge_live_titles)
    for m in models:
        if m.get('model_name') == model_name:
            fname = m.get('filename', '')
            title = (
                live_titles.get(model_name)
                or (live_titles.get(Path(fname).name) if fname else None)
                or m['title']
            )
            return title, fname
    raise RuntimeError(f'Nie znaleziono modelu w katalogu: {model_name!r}')

FLUX_ADDITIONAL_MODULES = [
    '/home/bartek/forge/models/text_encoder/clip_l.safetensors',
    '/home/bartek/forge/models/text_encoder/t5xxl_fp8_e4m3fn.safetensors',
    '/home/bartek/forge/models/VAE/ae.safetensors',
]

# Modele z uszkodzonym/niekompatybilnym wbudowanym VAE (błąd twórcy przy mergu —
# np. przypadkowo wpięty VAE 16-kanałowy zamiast standardowego 4-kanałowego SDXL).
# Wymuszamy zewnętrzny, poprawny plik VAE. Klucz: nazwa modelu bez rozszerzenia, lowercase.
BROKEN_VAE_MODELS = {
    'gonzalomoxlfluxpony_v30unityxldmd': 'sdxl_vae.safetensors',
}

def model_override_settings(title, filename=''):
    name = title.split(' [')[0]
    s = {'sd_model_checkpoint': name, 'sd_vae': '', 'forge_additional_modules': []}
    # Wykrywanie Flux WYŁĄCZNIE po zawartości pliku (klucze double_blocks) — nazwa modelu
    # bywa myląca (np. "gonzalomoXLFluxPony" to zwykły SDXL mimo "flux" w nazwie).
    flux = bool(filename) and is_flux_checkpoint(filename)
    if flux:
        s['forge_additional_modules'] = FLUX_ADDITIONAL_MODULES
    override_vae = BROKEN_VAE_MODELS.get(name.lower().replace('.safetensors', ''))
    if override_vae:
        s['sd_vae'] = override_vae
    return s

def build_adetailer_scripts(params):
    model = params.get('adetailer_model')
    if not model:
        return None
    return {
        'ADetailer': {
            'args': [
                True, False,
                {
                    'ad_model': model,
                    'ad_prompt': params.get('adetailer_prompt', ''),
                    'ad_denoising_strength': float(params.get('adetailer_denoise', 0.4)),
                },
            ]
        }
    }

def _apply_lora_tags(prompt, loras):
    """Dokleja tagi <lora:name:strength> do prompta Forge (A1111 extra-networks syntax)."""
    for l in (loras or []):
        name = (l.get('name') or '').strip()
        if not name:
            continue
        name = name.rsplit('.', 1)[0] if name.lower().endswith(('.safetensors', '.pt', '.ckpt')) else name
        strength = float(l.get('strength', 1.0))
        prompt += f' <lora:{name}:{strength}>'
    return prompt

def forge_generate_thread(params, jid):
    paths = []
    first_seed = -1
    try:
        job_set(jid, status='generating', phase='generating', phase_label='Generowanie (Forge)...')
        title, fname = resolve_model(params['model'])
        prompt = _apply_lora_tags(params['positive'], params.get('loras'))
        batch = max(1, int(params.get('batch', 1)))
        req_seed = int(params.get('seed', -1))
        base_seed = req_seed if req_seed >= 0 else secrets.randbelow(2**31)

        today   = datetime.now().strftime('%Y-%m-%d')
        out_dir = OUTPUTS_DIR / 'genphoto' / today
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        adetailer_scripts = build_adetailer_scripts(params)
        override = model_override_settings(title, fname)

        # Sekwencyjnie batch_size=1 w jednej dzierżawie GPU: mniejszy szczyt VRAM na 12 GB,
        # bieżący postęp X/N w UI oraz możliwość przerwania między obrazami.
        for i in range(batch):
            _check_cancelled(params)
            if batch > 1:
                job_set(jid, progress={'current': i + 1, 'total': batch, 'model': params['model']},
                        phase_label=f'Generowanie (Forge) {i + 1}/{batch}...')
            cur_seed = base_seed + i
            body = {
                'prompt':          prompt,
                'negative_prompt': params['negative'],
                'sampler_name':    params['sampler'],
                'scheduler':       params.get('scheduler', 'Karras'),
                'steps':           int(params['steps']),
                'cfg_scale':       float(params['cfg']),
                'width':           int(params['width']),
                'height':          int(params['height']),
                'seed':            cur_seed,
                'batch_size':      1,
                'n_iter':          1,
                'override_settings': override,
                'override_settings_restore_afterwards': False,
                'save_images': False,
            }
            if adetailer_scripts:
                body['alwayson_scripts'] = adetailer_scripts
            data = forge_post('/sdapi/v1/txt2img', body)
            imgs_b64 = data.get('images', [])
            info     = json.loads(data.get('info', '{}'))
            s        = int(info.get('seed', cur_seed))
            if first_seed < 0:
                first_seed = s
            for b64 in imgs_b64:
                name = f'gp_{ts}_{i:02d}_s{s}.png'
                (out_dir / name).write_bytes(base64.b64decode(b64))
                paths.append(f'genphoto/{today}/{name}')

        gid = params.get('gen_id', uuid.uuid4().hex)
        with _db_lock:
            with db() as con:
                con.execute(
                    'INSERT INTO generations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (gid, int(time.time()), params.get('description',''),
                     params['positive'], params['negative'], params['model'],
                     params['sampler'], params.get('scheduler','Karras'),
                     int(params['steps']), float(params['cfg']),
                     int(params['width']), int(params['height']),
                     first_seed, len(paths),
                     params.get('preset','custom'), json.dumps(paths))
                )
        job_finish(jid, status='done', images=paths, seed=first_seed, gen_id=gid)
    except JobCancelled as e:
        job_finish(jid, status='cancelled', images=paths, seed=first_seed, error=str(e))
    except Exception as e:
        job_finish(jid, status='error', images=paths, seed=first_seed, error=str(e))

def forge_batch_all_models_thread(params, jid):
    """Generuj ten sam prompt sekwencyjnie na wszystkich modelach Forge —
    jeden model na raz (załaduj > wygeneruj > zwolnij VRAM > następny), żeby
    uniknąć OOM na 12 GB VRAM. Ustawienia (sampler/steps/cfg/wymiary) per model
    biorą się z trwałej bazy model_settings (Etap 1), z fallbackiem do wartości
    z formularza dla modeli bez zapisanych ustawień.
    """
    all_paths = []
    try:
        job_set(jid, status='generating', phase='generating', phase_label='Generowanie (wszystkie modele Forge)...')
        with _models_lock:
            # Pomijamy domyślnie modele architektury Flux (np. flux1-dev-fp8) —
            # znacznie wolniejsze od SDXL (minuty zamiast sekund na obraz),
            # rozwałałyby czas całego przebiegu "wszystkie modele".
            all_models = [
                m for m in _models_cache
                if m.get('backend') == 'forge' and m.get('available', True)
                and m.get('filename') and not is_flux_checkpoint(m['filename'])
            ]
        total = len(all_models)
        if total == 0:
            raise RuntimeError('Brak modeli Forge do wygenerowania')

        today   = datetime.now().strftime('%Y-%m-%d')
        out_dir = OUTPUTS_DIR / 'genphoto' / today
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        gid = params.get('gen_id', uuid.uuid4().hex)
        errors = []

        for idx, m in enumerate(all_models):
            _check_cancelled(params)
            model_name = m['model_name']
            title, fname = resolve_model(model_name)

            job_set(jid, status='generating',
                    progress={'current': idx + 1, 'total': total, 'model': model_name},
                    phase_label=f'Model {idx + 1}/{total}: {model_name}')

            saved = _get_saved_model_settings(model_name)
            if saved:
                s = saved['settings']
                sampler, scheduler = s['sampler'], s['scheduler']
                steps, cfg = s['steps'], s['cfg']
                width, height = s['width'], s['height']
            else:
                sampler   = params.get('sampler') or 'DPM++ SDE'
                scheduler = params.get('scheduler') or 'Karras'
                steps     = int(params.get('steps', 28))
                cfg       = float(params.get('cfg', 5.5))
                width     = int(params.get('width', 1024))
                height    = int(params.get('height', 1024))

            try:
                batch_prompt = _apply_lora_tags(params['positive'], params.get('loras'))
                body = {
                    'prompt':          batch_prompt,
                    'negative_prompt': params.get('negative', ''),
                    'sampler_name':    sampler,
                    'scheduler':       scheduler,
                    'steps':           steps,
                    'cfg_scale':       cfg,
                    'width':           width,
                    'height':          height,
                    'seed':            int(params.get('seed', -1)),
                    'batch_size':      1,
                    'n_iter':          1,
                    'override_settings': model_override_settings(title, fname),
                    'override_settings_restore_afterwards': False,
                    'save_images': False,
                }
                data = forge_post('/sdapi/v1/txt2img', body, timeout=180)
                imgs_b64 = data.get('images', [])
                info = json.loads(data.get('info', '{}'))
                seed = info.get('seed', -1)

                paths = []
                for i, b64 in enumerate(imgs_b64):
                    name = f'gp_batch_{ts}_{idx:02d}_{model_name}_s{seed}.png'
                    (out_dir / name).write_bytes(base64.b64decode(b64))
                    p = f'genphoto/{today}/{name}'
                    paths.append(p)
                    all_paths.append(p)

                if paths:
                    with _db_lock:
                        with db() as con:
                            con.execute(
                                'INSERT INTO generations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                                (uuid.uuid4().hex, int(time.time()), params.get('description', ''),
                                 params['positive'], params.get('negative', ''), model_name,
                                 sampler, scheduler, steps, cfg, width, height,
                                 seed, 1, 'batch_all_models', json.dumps(paths))
                            )
            except Exception as model_err:
                errors.append(f'{model_name}: {model_err}')
            finally:
                # Zwolnij VRAM przed załadowaniem kolejnego modelu.
                try:
                    forge_post('/sdapi/v1/unload-checkpoint', {}, timeout=15)
                except Exception:
                    pass

        status = 'done' if all_paths else 'error'
        job_finish(jid, status=status, images=all_paths, seed=-1, gen_id=gid,
                   error=('; '.join(errors) if errors else None))
    except JobCancelled as e:
        job_finish(jid, status='cancelled', images=all_paths, seed=-1, error=str(e))
    except Exception as e:
        job_finish(jid, status='error', images=all_paths, seed=-1, error=str(e))

KREA2_BATCH_VARIANTS = ['oss_moody', 'oss_krea2gpt', 'oss_krealism', 'oss_redcraft']

def krea_batch_variants_thread(params, jid):
    """Generuj ten sam prompt sekwencyjnie na wszystkich wariantach Krea 2
    (Moody -> GPT -> Krealism -> RedCraft), po 2 zdjecia na wariant. Krea2 API
    samo zwalnia VRAM poprzedniego checkpointu przy zmianie (patrz get_pipeline
    w krea-2/api.py) — w przeciwienstwie do Forge nie trzeba tu wolac osobnego
    unload miedzy modelami."""
    all_paths = []
    try:
        job_set(jid, status='generating', phase='generating', phase_label='Generowanie (Krea 2 warianty)...')
        total = len(KREA2_BATCH_VARIANTS)
        images_per_variant = 2

        today   = datetime.now().strftime('%Y-%m-%d')
        out_dir = OUTPUTS_DIR / 'genphoto' / today
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        gid = params.get('gen_id', uuid.uuid4().hex)
        base_seed = int(params.get('seed', 0)) or secrets.randbelow(2**31)
        steps = int(params.get('steps') or 6)
        cfg   = float(params.get('cfg') or 0.0)
        width  = min(int(params.get('width', 1024)), 2048)
        height = min(int(params.get('height', 1024)), 2048)

        errors = []

        for idx, checkpoint in enumerate(KREA2_BATCH_VARIANTS):
            _check_cancelled(params)
            model_name = f'krea2_{checkpoint}'
            job_set(jid, status='generating',
                    progress={'current': idx + 1, 'total': total, 'model': model_name},
                    phase_label=f'Wariant {idx + 1}/{total}: {model_name}')
            try:
                paths = []
                first_seed = None
                for i in range(images_per_variant):
                    _check_cancelled(params)
                    body = {
                        'prompt': params['positive'],
                        'negative_prompt': params.get('negative', '') or '',
                        'checkpoint': checkpoint,
                        'width': width, 'height': height,
                        'num_images': 1,
                        'seed': base_seed + idx * 100 + i,
                        'steps': steps, 'cfg': cfg,
                    }
                    img_data, headers = krea_post('/generate', body, timeout=600)
                    seed = headers.get('X-Seed', str(body['seed']))
                    if first_seed is None:
                        first_seed = seed
                    name = f'krea_batch_{ts}_{idx:02d}_{checkpoint}_{i:02d}_s{seed}.png'
                    (out_dir / name).write_bytes(img_data)
                    p = f'genphoto/{today}/{name}'
                    paths.append(p)
                    all_paths.append(p)

                if paths:
                    with _db_lock:
                        with db() as con:
                            con.execute(
                                'INSERT INTO generations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                                (uuid.uuid4().hex, int(time.time()), params.get('description', ''),
                                 params['positive'], params.get('negative', ''), model_name,
                                 '', '', steps, cfg, width, height,
                                 int(first_seed), images_per_variant,
                                 'krea2_batch_variants', json.dumps(paths))
                            )
            except JobCancelled:
                raise
            except Exception as variant_err:
                errors.append(f'{model_name}: {variant_err}')

        status = 'done' if all_paths else 'error'
        job_finish(jid, status=status, images=all_paths, seed=-1, gen_id=gid,
                   error=('; '.join(errors) if errors else None))
    except JobCancelled as e:
        job_finish(jid, status='cancelled', images=all_paths, seed=-1, error=str(e))
    except Exception as e:
        job_finish(jid, status='error', images=all_paths, seed=-1, error=str(e))

def krea_generate_thread(params, jid):
    """Generate using Krea 2 API."""
    paths = []
    first_seed = None
    try:
        job_set(jid, status='generating', phase='generating', phase_label='Generowanie (Krea 2)...')
        
        model = (params.get('model') or '').strip()
        if model.startswith('krea2_'):
            checkpoint = model[len('krea2_'):]
        else:
            raise RuntimeError(
                f'Nieznany model Krea 2: {model!r}. '
                f'Odśwież stronę (lista modeli mogła być nieaktualna) i wybierz '
                f'jeden z modeli Krea 2 z listy.'
            )

        req_seed = int(params.get('seed', -1))
        base_seed = req_seed if req_seed >= 0 else secrets.randbelow(2**31)
        body = {
            'prompt': params['positive'],
            'negative_prompt': params.get('negative', '') or '',
            'checkpoint': checkpoint,
            'width': min(int(params['width']), 2048),
            'height': min(int(params['height']), 2048),
            'num_images': 1,
            'seed': base_seed,
        }

        if 'steps' in params and params['steps']:
            body['steps'] = int(params['steps'])

        if 'cfg' in params and params['cfg']:
            body['cfg'] = float(params['cfg'])

        today = datetime.now().strftime('%Y-%m-%d')
        out_dir = OUTPUTS_DIR / 'genphoto' / today
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        batch = max(1, int(params.get('batch', 1)))

        for i in range(batch):
            _check_cancelled(params)
            if batch > 1:
                job_set(jid, progress={'current': i + 1, 'total': batch, 'model': model},
                        phase_label=f'Generowanie (Krea 2) {i + 1}/{batch}...')
            body['seed'] = base_seed + i
            img_data, headers = krea_post('/generate', body, timeout=600)
            seed = headers.get('X-Seed', str(body['seed']))
            if first_seed is None:
                first_seed = seed
            name = f'krea_{ts}_{i:02d}_s{seed}.png'
            (out_dir / name).write_bytes(img_data)
            paths.append(f'genphoto/{today}/{name}')

        gid = params.get('gen_id', uuid.uuid4().hex)
        with _db_lock:
            with db() as con:
                con.execute(
                    'INSERT INTO generations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (gid, int(time.time()), params.get('description',''),
                     params['positive'], params.get('negative',''), model,
                     params.get('sampler',''), params.get('scheduler',''),
                     int(body.get('steps',8)), float(body.get('cfg',0.0)),
                     int(body['width']), int(body['height']),
                     int(first_seed), batch,
                     params.get('preset','krea'), json.dumps(paths))
                )
        job_finish(jid, status='done', images=paths, seed=first_seed, gen_id=gid)

    except JobCancelled as e:
        job_finish(jid, status='cancelled', images=paths, seed=first_seed or -1, error=str(e))
    except Exception as e:
        job_finish(jid, status='error', images=paths, seed=first_seed or -1, error=str(e))

def forge_img2img_ref_thread(params, jid):
    try:
        job_set(jid, status='generating', phase='generating', phase_label='Generowanie img2img (Forge)...')
        _check_cancelled(params)
        title, fname = resolve_model(params['model'])
        data  = forge_post('/sdapi/v1/img2img', {
            'init_images':        [params['init_image']],
            'denoising_strength': float(params.get('denoising', 0.65)),
            'mask_blur':          0,
            'inpainting_fill':    0,
            'prompt':             params['positive'],
            'negative_prompt':    params['negative'],
            'sampler_name':       params['sampler'],
            'scheduler':          params.get('scheduler', 'Karras'),
            'steps':              int(params['steps']),
            'cfg_scale':          float(params['cfg']),
            'width':              int(params['width']),
            'height':             int(params['height']),
            'seed':               int(params.get('seed', -1)),
            'batch_size':         1,
            'n_iter':             max(1, int(params.get('batch', 1))),
            'override_settings':  model_override_settings(title, fname),
            'override_settings_restore_afterwards': False,
            'save_images':        False,
        })
        imgs_b64 = data.get('images', [])
        info     = json.loads(data.get('info', '{}'))
        seed     = info.get('seed', -1)
        seeds    = info.get('all_seeds', [seed] * len(imgs_b64))

        today   = datetime.now().strftime('%Y-%m-%d')
        out_dir = OUTPUTS_DIR / 'genphoto' / today
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        paths = []
        for i, b64 in enumerate(imgs_b64):
            s    = seeds[i] if i < len(seeds) else seed
            name = f'gp_i2i_{ts}_{i:02d}_s{s}.png'
            (out_dir / name).write_bytes(base64.b64decode(b64))
            paths.append(f'genphoto/{today}/{name}')

        gid = params.get('gen_id', uuid.uuid4().hex)
        with _db_lock:
            with db() as con:
                con.execute(
                    'INSERT INTO generations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (gid, int(time.time()), params.get('description', ''),
                     params['positive'], params['negative'], params['model'],
                     params['sampler'], params.get('scheduler', 'Karras'),
                     int(params['steps']), float(params['cfg']),
                     int(params['width']), int(params['height']),
                     seed, int(params.get('batch', 1)),
                     'img2img', json.dumps(paths))
                )
        job_finish(jid, status='done', images=paths, seed=seed, gen_id=gid)
    except JobCancelled as e:
        job_finish(jid, status='cancelled', error=str(e))
    except Exception as e:
        job_finish(jid, status='error', error=str(e))

def forge_edit_thread(params, jid):
    try:
        job_set(jid, status='generating', phase='generating', phase_label='Edytowanie zdjęcia (Forge)...')
        _check_cancelled(params)
        title, fname = resolve_model(params['model'])
        mask  = params.get('mask_b64') or None
        data  = forge_post('/sdapi/v1/img2img', {
            'init_images':        [params['image_b64']],
            'mask':               mask,
            'denoising_strength': float(params.get('denoising', 0.5)),
            'mask_blur':          4,
            'inpainting_fill':    1 if mask else 0,
            'prompt':             params['positive'],
            'negative_prompt':    params['negative'],
            'sampler_name':       params['sampler'],
            'scheduler':          params.get('scheduler', 'Karras'),
            'steps':              int(params['steps']),
            'cfg_scale':          float(params['cfg']),
            'width':              int(params['width']),
            'height':             int(params['height']),
            'seed':               int(params.get('seed', -1)),
            'batch_size':         1,
            'n_iter':             1,
            'override_settings':  model_override_settings(title, fname),
            'override_settings_restore_afterwards': False,
            'save_images':        False,
        })
        imgs_b64 = data.get('images', [])
        info     = json.loads(data.get('info', '{}'))
        seed     = info.get('seed', -1)

        today   = datetime.now().strftime('%Y-%m-%d')
        out_dir = OUTPUTS_DIR / 'genphoto_edits' / today
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        paths = []
        for i, b64 in enumerate(imgs_b64):
            name = f'gpe_{ts}_{i:02d}_s{seed}.png'
            (out_dir / name).write_bytes(base64.b64decode(b64))
            paths.append(f'genphoto_edits/{today}/{name}')

        gid = params.get('gen_id', uuid.uuid4().hex)
        with _db_lock:
            with db() as con:
                con.execute(
                    'INSERT INTO edits VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (gid, int(time.time()), params.get('description', ''),
                     params['positive'], params['negative'], params['model'],
                     params['sampler'], params.get('scheduler', 'Karras'),
                     int(params['steps']), float(params['cfg']),
                     float(params.get('denoising', 0.5)),
                     int(params['width']), int(params['height']),
                     seed, json.dumps(paths),
                     params.get('source_path', ''))
                )
        job_finish(jid, status='done', images=paths, seed=seed, gen_id=gid)
    except JobCancelled as e:
        job_finish(jid, status='cancelled', error=str(e))
    except Exception as e:
        job_finish(jid, status='error', error=str(e))

def _find_recent_video(ts_before):
    """Znajdź MP4 wygenerowany przez AnimateDiff po podanym timestampie."""
    search_dirs = [
        OUTPUTS_DIR / 'txt2img-images' / 'AnimateDiff',
        OUTPUTS_DIR / 'img2img-images' / 'AnimateDiff',
        OUTPUTS_DIR / 'AnimateDiff',
    ]
    candidates = []
    for d in search_dirs:
        if d.exists():
            for f in d.rglob('*.mp4'):
                try:
                    if f.stat().st_mtime >= ts_before:
                        candidates.append(f)
                except OSError:
                    pass
    if not candidates:
        for f in OUTPUTS_DIR.rglob('*.mp4'):
            try:
                if f.stat().st_mtime >= ts_before:
                    candidates.append(f)
            except OSError:
                pass
    return max(candidates, key=lambda f: f.stat().st_mtime) if candidates else None

# ── ComfyUI helpers ───────────────────────────────────────────────────────────
def comfy_post(path, data, timeout=30):
    raw = json.dumps(data).encode()
    req = urllib.request.Request(
        f'{COMFY_URL}{path}', data=raw,
        headers={'Content-Type': 'application/json'}, method='POST'
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def comfy_get(path, timeout=10):
    with urllib.request.urlopen(f'{COMFY_URL}{path}', timeout=timeout) as r:
        return json.loads(r.read())

def comfy_upload_image(data, filename, timeout=60):
    """Wgraj obraz do katalogu input ComfyUI (multipart/form-data) i zwróć nazwę,
    pod którą widzi go węzeł LoadImage. Używane przez tryby I2V i FLF."""
    name = f'gp_{int(time.time()*1000)}_{Path(filename).name}'
    boundary = f'----genphoto{uuid.uuid4().hex}'
    ctype = mimetypes.guess_type(name)[0] or 'application/octet-stream'
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
        f'filename="{name}"\r\nContent-Type: {ctype}\r\n\r\n'.encode(),
        data,
        f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\n'
        f'true\r\n--{boundary}--\r\n'.encode(),
    ]
    req = urllib.request.Request(
        f'{COMFY_URL}/upload/image', data=b''.join(parts),
        headers={'Content-Type': f'multipart/form-data; boundary={boundary}'}, method='POST')
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read())
    # ComfyUI zwraca {'name': ..., 'subfolder': ..., 'type': 'input'}; LoadImage oczekuje
    # "podkatalog/nazwa" gdy subfolder niepusty.
    sub = resp.get('subfolder') or ''
    return f'{sub}/{resp["name"]}' if sub else resp['name']

ZIMAGE_TEMPLATE = json.loads(r'''
{
  "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "z_image_turbo-Q8_0.gguf"}},
  "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": "Qwen3-4B-UD-Q5_K_XL.gguf", "type": "lumina2"}},
  "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
  "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
  "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
  "6": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
  "7": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["1", 0], "add_noise": "enable", "noise_seed": 0, "steps": 8, "cfg": 1, "sampler_name": "euler", "scheduler": "simple", "start_at_step": 0, "end_at_step": 10000, "return_with_leftover_noise": "disable", "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]}},
  "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
  "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "gp_zimage"}}
}
''')

COMFY_UNET_DIR = Path(os.environ.get('GP_COMFY_UNET_DIR', '/home/bartek/comfyui/models/unet'))

def _zimage_unet_name(params):
    """Kwantyzacja GGUF Z-Image: payload 'quant' (np. Q5_K_M — A/B test) >
    env GP_ZIMAGE_QUANT > domyślne Q8_0. Walidacja: plik musi istnieć na dysku."""
    quant = (params.get('quant') or os.environ.get('GP_ZIMAGE_QUANT', 'Q8_0')).strip()
    # tylko bezpieczne znaki — nazwa trafia wprost do ścieżki pliku
    if not re.fullmatch(r'[A-Za-z0-9_]+', quant):
        raise RuntimeError(f'Nieprawidłowa nazwa kwantyzacji: {quant!r}')
    unet = f'z_image_turbo-{quant}.gguf'
    if not (COMFY_UNET_DIR / unet).exists():
        raise RuntimeError(f'Brak pliku {unet} w {COMFY_UNET_DIR} '
                           f'(dostępne: {sorted(p.name for p in COMFY_UNET_DIR.glob("z_image_turbo-*.gguf"))})')
    return unet

def zimage_generate_thread(params, jid):
    """Generate using Z-Image Turbo via local ComfyUI (GGUF, port 8189)."""
    paths = []
    seed = -1
    try:
        job_set(jid, status='generating', phase='generating', phase_label='Generowanie (Z-Image)...')
        import copy as _copy

        unet_name = _zimage_unet_name(params)
        width  = int(params['width'])
        height = int(params['height'])
        steps  = int(params.get('steps', 8)) or 8
        cfg    = float(params.get('cfg', 1.0)) or 1.0
        batch  = max(1, int(params.get('batch', 1)))
        seed   = int(params.get('seed', -1))
        if seed < 0:
            seed = secrets.randbelow(2**32)
        ts = int(time.time() * 1000)

        today   = datetime.now().strftime('%Y-%m-%d')
        out_dir = OUTPUTS_DIR / 'genphoto' / today
        out_dir.mkdir(parents=True, exist_ok=True)

        loras = params.get('loras') or []

        # Jeden obraz na raz — batch>1 w jednym forward passie podwaja pamięć
        # aktywacji przy dekodowaniu VAE i grozi OOM na 12 GB VRAM (patrz Krea 2).
        for i in range(batch):
            _check_cancelled(params)
            if batch > 1:
                job_set(jid, progress={'current': i + 1, 'total': batch, 'model': 'zimage_turbo'},
                        phase_label=f'Generowanie (Z-Image) {i + 1}/{batch}...')
            graph = _copy.deepcopy(ZIMAGE_TEMPLATE)
            graph['1']['inputs']['unet_name']      = unet_name
            graph['4']['inputs']['text']            = params['positive']
            graph['5']['inputs']['text']             = params.get('negative', '')
            graph['6']['inputs']['width']            = width
            graph['6']['inputs']['height']           = height
            graph['7']['inputs']['noise_seed']       = seed + i
            graph['7']['inputs']['steps']            = steps
            graph['7']['inputs']['cfg']              = cfg
            graph['9']['inputs']['filename_prefix']  = f'gp_zimage_{ts}'

            model_ref = ['1', 0]
            for li, lora in enumerate(loras):
                node_id = f'lora{li}'
                graph[node_id] = {
                    'class_type': 'LoraLoaderModelOnly',
                    'inputs': {
                        'model': model_ref,
                        'lora_name': lora['name'],
                        'strength_model': float(lora.get('strength', 1.0)),
                    }
                }
                model_ref = [node_id, 0]
            graph['7']['inputs']['model'] = model_ref

            resp = comfy_post('/prompt', {'prompt': graph}, timeout=30)
            prompt_id = resp['prompt_id']

            deadline = time.time() + 300
            history = None
            while time.time() < deadline:
                _check_cancelled(params)
                h = comfy_get(f'/history/{prompt_id}', timeout=15)
                if prompt_id in h and h[prompt_id].get('outputs'):
                    history = h[prompt_id]
                    break
                status = h.get(prompt_id, {}).get('status', {})
                if status.get('status_str') == 'error':
                    raise RuntimeError('Błąd ComfyUI: ' + str(status.get('messages', []))[-1200:])
                time.sleep(2)
            if history is None:
                raise RuntimeError('Timeout oczekiwania na wygenerowanie obrazu (Z-Image)')

            images_meta = history['outputs'].get('9', {}).get('images', [])
            if not images_meta:
                raise RuntimeError('ComfyUI nie zwróciło żadnego obrazu (Z-Image)')

            img  = images_meta[0]
            src  = COMFY_OUTPUTS / img.get('subfolder', '') / img['filename']
            name = f'zimage_{ts}_{i:02d}_s{seed+i}.png'
            (out_dir / name).write_bytes(src.read_bytes())
            paths.append(f'genphoto/{today}/{name}')

        gid = params.get('gen_id', uuid.uuid4().hex)
        with _db_lock:
            with db() as con:
                con.execute(
                    'INSERT INTO generations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (gid, int(time.time()), params.get('description',''),
                     params['positive'], params.get('negative',''),
                     f'z_image_turbo_{unet_name.replace("z_image_turbo-", "").replace(".gguf", "")}',
                     'euler', 'simple', steps, cfg, width, height,
                     seed, batch, params.get('preset','zimage'), json.dumps(paths))
                )
        job_finish(jid, status='done', images=paths, seed=seed, gen_id=gid)
    except JobCancelled as e:
        job_finish(jid, status='cancelled', images=paths, seed=seed, error=str(e))
    except Exception as e:
        job_finish(jid, status='error', images=paths, seed=seed, error=str(e))


# ── FLUX (ComfyUI) — Krea dev i Klein 9B ─────────────────────────────────────
#
# Dwa modele, dwie rodziny grafów. FLUX.1 Krea dev to klasyczny FLUX.1 z parą
# text encoderów (clip_l + t5xxl) i węzłem FluxGuidance. FLUX.2 Klein 9B ma
# jeden encoder (Qwen3-8B, typ "flux2"), własny latent i harmonogram sigm —
# stąd SamplerCustomAdvanced zamiast KSamplera.
#
# Ten sam ComfyUI obsługuje serwer MCP "comfy-image" na MacBooku. ComfyUI
# wykonuje prompty sekwencyjnie, więc równoległe żądanie z obu stron oznacza
# czekanie w kolejce, nie walkę o VRAM.

FLUX1_TEMPLATE = json.loads(r'''
{
  "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux1-krea-dev_fp8_scaled.safetensors", "weight_dtype": "default"}},
  "2": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": "clip_l.safetensors", "clip_name2": "t5xxl_fp8_e4m3fn.safetensors", "type": "flux"}},
  "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
  "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
  "5": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["4", 0], "guidance": 3.5}},
  "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
  "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
  "8": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "seed": 0, "steps": 24, "cfg": 1.0, "sampler_name": "euler", "scheduler": "beta", "denoise": 1.0, "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0]}},
  "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
  "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "gp_flux"}}
}
''')

FLUX2_TEMPLATE = json.loads(r'''
{
  "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux2Klein9bFp8_fp8.safetensors", "weight_dtype": "default"}},
  "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_8b_fp8mixed.safetensors", "type": "flux2"}},
  "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
  "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
  "5": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
  "6": {"class_type": "Flux2Scheduler", "inputs": {"steps": 20, "width": 1024, "height": 1024}},
  "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
  "8": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
  "9": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["4", 0]}},
  "10": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["8", 0], "guider": ["9", 0], "sampler": ["7", 0], "sigmas": ["6", 0], "latent_image": ["5", 0]}},
  "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
  "12": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": "gp_flux"}}
}
''')

FLUX_MODELS = {
    'flux_moss_sft': {
        'title': 'MOSS Image SFT', 'family': 'moss',
        'unet': 'moss_image_sft_int8_convrot.safetensors',
        'clip': ('qwen3.5_9b_w4a8_gptq.safetensors',),
        'vae': 'flux2-vae_small.safetensors',
        'steps': 25, 'guidance': 2.5,
        'desc': 'MOSS Image SFT - tekst i układ obrazu, INT8, RTX 12 GB',
    },
    'flux1_krea_dev': {
        'title':  'FLUX.1 Krea dev',
        'family': 'flux1',
        'unet':   'flux1-krea-dev_fp8_scaled.safetensors',
        'clip':   ('clip_l.safetensors', 't5xxl_fp8_e4m3fn.safetensors'),
        'vae':    'ae.safetensors',
        'steps':  24, 'guidance': 3.0,
        'desc':   'Fotorealizm bez plastiku — naturalna skóra i światło, ~2 min/obraz',
    },
    'flux2_klein_9b': {
        'title':  'FLUX.2 Klein 9B',
        'family': 'flux2',
        'unet':   'flux2Klein9bFp8_fp8.safetensors',
        'clip':   ('qwen_3_8b_fp8mixed.safetensors',),
        'vae':    'flux2-vae.safetensors',
        'steps':  20, 'guidance': None,
        'desc':   'Trzyma się złożonych opisów, czytelny tekst na obrazie, ~2-3 min/obraz',
    },
}

COMFY_MODELS_DIR = Path(os.environ.get('GP_COMFY_MODELS_DIR', '/home/bartek/comfyui/models'))
_FLUX_DIRS = {'unet': ('unet', 'diffusion_models'), 'clip': ('text_encoders', 'clip'), 'vae': ('vae',)}

def _flux_check_files(m):
    """Brak pliku na dysku ma dać czytelny błąd w UI, a nie 'Prompt has no outputs'."""
    missing = []
    for kind, names in (('unet', (m['unet'],)), ('clip', m['clip']), ('vae', (m['vae'],))):
        for name in names:
            if not any((COMFY_MODELS_DIR / d / name).exists() for d in _FLUX_DIRS[kind]):
                missing.append(name)
    if missing:
        raise RuntimeError('Brak plików modelu w ComfyUI: ' + ', '.join(missing))

def flux_generate_thread(params, jid):
    """Generate using FLUX.1 Krea dev / FLUX.2 Klein 9B / MOSS Image SFT via local ComfyUI (port 8189)."""
    paths = []
    seed = -1
    try:
        job_set(jid, status='generating', phase='generating', phase_label='Generowanie (FLUX / MOSS)...')
        import copy as _copy

        model_id = params.get('model') or 'flux1_krea_dev'
        m = FLUX_MODELS.get(model_id)
        if not m:
            raise RuntimeError(f'Nieznany model FLUX: {model_id!r} '
                               f'(dostępne: {", ".join(FLUX_MODELS)})')
        _flux_check_files(m)

        # Wymiary muszą dzielić się przez 16 — inaczej latent nie zgadza się z VAE.
        width  = max(256, int(params['width']))  // 16 * 16
        height = max(256, int(params['height'])) // 16 * 16
        steps  = int(params.get('steps') or m['steps'])
        batch  = max(1, int(params.get('batch', 1)))
        seed   = int(params.get('seed', -1))
        if seed < 0:
            seed = secrets.randbelow(2**32)
        guidance = float(params.get('cfg') or m.get('guidance') or 3.0)
        ts = int(time.time() * 1000)

        today   = datetime.now().strftime('%Y-%m-%d')
        out_dir = OUTPUTS_DIR / 'genphoto' / today
        out_dir.mkdir(parents=True, exist_ok=True)
        loras = params.get('loras') or []

        # Jeden obraz na raz w jednej dzierżawie GPU — dotyczy też MOSS (batch_size=1, seed+i).
        for i in range(batch):
            _check_cancelled(params)
            if batch > 1:
                job_set(jid, progress={'current': i + 1, 'total': batch, 'model': model_id},
                        phase_label=f'Generowanie ({m["title"]}) {i + 1}/{batch}...')
            if m['family'] == 'flux1':
                graph = _copy.deepcopy(FLUX1_TEMPLATE)
                graph['1']['inputs']['unet_name']  = m['unet']
                graph['2']['inputs']['clip_name1'] = m['clip'][0]
                graph['2']['inputs']['clip_name2'] = m['clip'][1]
                graph['3']['inputs']['vae_name']   = m['vae']
                graph['4']['inputs']['text']       = params['positive']
                graph['5']['inputs']['guidance']   = guidance
                graph['7']['inputs']['width']      = width
                graph['7']['inputs']['height']     = height
                graph['8']['inputs']['seed']       = seed + i
                graph['8']['inputs']['steps']      = steps
                graph['10']['inputs']['filename_prefix'] = f'gp_flux_{ts}'
                sampler_node, out_node = '8', '10'
            elif m['family'] == 'moss':
                graph = {
                    '1': {'class_type': 'UNETLoader', 'inputs': {'unet_name': m['unet'], 'weight_dtype': 'default'}},
                    '2': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': m['clip'][0], 'type': 'moss_image', 'device': 'default'}},
                    '3': {'class_type': 'VAELoader', 'inputs': {'vae_name': m['vae']}},
                    '4': {'class_type': 'CLIPTextEncode', 'inputs': {'text': params['positive'], 'clip': ['2', 0]}},
                    '5': {'class_type': 'CLIPTextEncode', 'inputs': {'text': params.get('negative', ''), 'clip': ['2', 0]}},
                    '6': {'class_type': 'EmptyFlux2LatentImage', 'inputs': {'width': width, 'height': height, 'batch_size': 1}},
                    '7': {'class_type': 'KSampler', 'inputs': {'model': ['1', 0], 'seed': seed+i, 'steps': steps, 'cfg': guidance, 'sampler_name': 'er_sde', 'scheduler': 'simple', 'denoise': 1.0, 'positive': ['4', 0], 'negative': ['5', 0], 'latent_image': ['6', 0]}},
                    '8': {'class_type': 'VAEDecodeTiled', 'inputs': {'samples': ['7', 0], 'vae': ['3', 0], 'tile_size': 512, 'overlap': 64, 'temporal_size': 64, 'temporal_overlap': 8}},
                    '9': {'class_type': 'SaveImage', 'inputs': {'images': ['8', 0], 'filename_prefix': f'gp_moss_{ts}'}},
                }
                sampler_node, out_node = '7', '9'
            else:
                graph = _copy.deepcopy(FLUX2_TEMPLATE)
                graph['1']['inputs']['unet_name'] = m['unet']
                graph['2']['inputs']['clip_name'] = m['clip'][0]
                graph['3']['inputs']['vae_name']  = m['vae']
                graph['4']['inputs']['text']      = params['positive']
                graph['5']['inputs']['width']     = width
                graph['5']['inputs']['height']    = height
                graph['6']['inputs']['steps']     = steps
                graph['6']['inputs']['width']     = width
                graph['6']['inputs']['height']    = height
                graph['8']['inputs']['noise_seed'] = seed + i
                graph['12']['inputs']['filename_prefix'] = f'gp_flux_{ts}'
                sampler_node, out_node = '9', '12'

            model_ref = ['1', 0]
            for li, lora in enumerate(loras):
                node_id = f'lora{li}'
                graph[node_id] = {
                    'class_type': 'LoraLoaderModelOnly',
                    'inputs': {
                        'model': model_ref,
                        'lora_name': lora['name'],
                        'strength_model': float(lora.get('strength', 1.0)),
                    }
                }
                model_ref = [node_id, 0]
            graph[sampler_node]['inputs']['model'] = model_ref

            resp = comfy_post('/prompt', {'prompt': graph}, timeout=30)
            prompt_id = resp['prompt_id']

            deadline = time.time() + (3000 if m['family'] == 'moss' else 900)
            history = None
            while time.time() < deadline:
                _check_cancelled(params)
                h = comfy_get(f'/history/{prompt_id}', timeout=15)
                if prompt_id in h and h[prompt_id].get('outputs'):
                    history = h[prompt_id]
                    break
                status = h.get(prompt_id, {}).get('status', {})
                if status.get('status_str') == 'error':
                    raise RuntimeError('Błąd ComfyUI: ' + str(status.get('messages', []))[-1200:])
                time.sleep(2)
            if history is None:
                raise RuntimeError('Timeout oczekiwania na wygenerowanie obrazu (FLUX/MOSS)')

            images_meta = history['outputs'].get(out_node, {}).get('images', [])
            if not images_meta:
                raise RuntimeError('ComfyUI nie zwróciło żadnego obrazu (FLUX)')

            img  = images_meta[0]
            src  = COMFY_OUTPUTS / img.get('subfolder', '') / img['filename']
            name = f'{"moss" if m["family"] == "moss" else "flux"}_{ts}_{i:02d}_s{seed+i}.png'
            if m['family'] == 'moss':
                shutil.move(str(src), str(out_dir / name))
            else:
                (out_dir / name).write_bytes(src.read_bytes())
            paths.append(f'genphoto/{today}/{name}')

        gid = params.get('gen_id', uuid.uuid4().hex)
        with _db_lock:
            with db() as con:
                con.execute(
                    'INSERT INTO generations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (gid, int(time.time()), params.get('description', ''),
                     params['positive'], params.get('negative', ''),
                     model_id, 'er_sde' if m['family'] == 'moss' else 'euler',
                     'simple' if m['family'] == 'moss' else ('beta' if m['family'] == 'flux1' else 'flux2'),
                     steps, guidance, width, height,
                     seed, batch, params.get('preset', 'flux'), json.dumps(paths))
                )
        job_finish(jid, status='done', images=paths, seed=seed, gen_id=gid)
    except JobCancelled as e:
        job_finish(jid, status='cancelled', images=paths, seed=seed, error=str(e))
    except Exception as e:
        job_finish(jid, status='error', images=paths, seed=seed, error=str(e))


# ── Wideo (Wan 2.2 A14B MoE): klasyfikator LoRA, estymacja, walidacja, grafy ──

_wan_lora_meta_cache = {}
_wan_lora_meta_lock = threading.Lock()
_WAN_LORA_PAIR_RE = re.compile(r'(?i)(?:[_-]|^)(high|low)(?:_noise)?(?=[_.-]|$)|(?:[_-])(HN|LN)(?=[_.-]|$)')


def _classify_safetensors_lora(path_obj):
    """Bezpieczna klasyfikacja pliku LoRA po nagłówku safetensors (bez ładowania wag).
    Zwraca 'wan14b' | 'other' | 'broken'. Chroni przed uszkodzonymi plikami i symlinkami."""
    try:
        st = path_obj.stat()
    except OSError:
        return 'broken'
    key = (str(path_obj), st.st_mtime_ns, st.st_size)
    with _wan_lora_meta_lock:
        hit = _wan_lora_meta_cache.get(key)
        if hit is not None:
            return hit
    family = 'other'
    try:
        if st.st_size < 16:
            family = 'broken'
        else:
            with open(path_obj, 'rb') as fh:
                hdr_len = struct.unpack('<Q', fh.read(8))[0]
                if hdr_len <= 0 or hdr_len > 16 * 1024 * 1024 or hdr_len > st.st_size:
                    family = 'broken'
                else:
                    hdr = json.loads(fh.read(hdr_len).decode('utf-8'))
            if isinstance(hdr, dict):
                for k, v in hdr.items():
                    if k == '__metadata__' or not isinstance(v, dict):
                        continue
                    kl = k.lower()
                    shape = v.get('shape') or []
                    # Wan 2.2 14B ma ukryty wymiar 5120 w blokach atencji (blocks.0..39)
                    if 5120 in shape and ('blocks.' in kl or 'blocks_' in kl) and ('attn' in kl or 'ffn' in kl):
                        family = 'wan14b'
                        break
    except Exception:
        family = 'broken'
    with _wan_lora_meta_lock:
        if len(_wan_lora_meta_cache) > 512:
            _wan_lora_meta_cache.clear()
        _wan_lora_meta_cache[key] = family
    return family


def _lora_role_and_stem(filename):
    """Rozpoznaj rolę pliku LoRA ('high' | 'low' | 'both') i znormalizowany klucz pary."""
    lo = filename.lower()
    is_high = bool(re.search(r'(?:^|[_\-.])(high(?:_?noise)?|hn)(?:[_\-.]|$)', lo))
    is_low  = bool(re.search(r'(?:^|[_\-.])(low(?:_?noise)?|ln)(?:[_\-.]|$)', lo))
    if is_high and not is_low:
        role = 'high'
    elif is_low and not is_high:
        role = 'low'
    else:
        role = 'both'
    norm = re.sub(r'(?i)(?:^|[_\-.])(high(?:_?noise)?|low(?:_?noise)?|hn|ln)(?=[_\-.]|$)', '', Path(filename).stem)
    norm = re.sub(r'[_\-.]+', '_', norm).strip('_').lower()
    return role, norm


def list_video_loras():
    """Lista bezpiecznych LoRA dla Wan 2.2 14B z auto-parowaniem High/Low."""
    items = []
    try:
        entries = sorted(LORAS_DIR.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return []
    by_norm = {}
    for p in entries:
        if p.name.startswith('put_') or p.suffix.lower() != '.safetensors':
            continue
        if re.search(r'lightning|lightx2v', p.name, re.I):
            continue
        fam = _classify_safetensors_lora(p)
        if fam != 'wan14b':
            continue
        role, norm = _lora_role_and_stem(p.name)
        i2v_only = bool(re.search(r'(?:^|[_\-.])i2v(?:[_\-.]|$)', p.name, re.I))
        rec = {
            'name': p.name,
            'role': role,
            'i2v_only': i2v_only,
            'pair': None,
            '_norm': norm,
        }
        items.append(rec)
        if norm and role in ('high', 'low'):
            by_norm.setdefault(norm, {})[role] = p.name
    for rec in items:
        norm = rec.pop('_norm', '')
        pair_map = by_norm.get(norm)
        if pair_map:
            if rec['role'] == 'high' and 'low' in pair_map:
                rec['pair'] = pair_map['low']
            elif rec['role'] == 'low' and 'high' in pair_map:
                rec['pair'] = pair_map['high']
    return items


def _comfy_file_exists(filename, subdirs):
    return any((COMFY_MODELS_DIR / d / filename).exists() for d in subdirs)


def _video_model_availability(model_key):
    m = VIDEO_MODELS.get(model_key)
    if not m:
        return False, ['nieznany model']
    missing = []
    if not _comfy_file_exists(m['te'], ('text_encoders', 'clip')):
        missing.append(m['te'])
    if not _comfy_file_exists(m['vae'], ('vae',)):
        missing.append(m['vae'])
    for fam in ('t2v', 'i2v'):
        w = m.get(fam) or {}
        for k in ('unet_high', 'unet_low'):
            fn = w.get(k)
            if fn and not _comfy_file_exists(fn, ('unet', 'diffusion_models')):
                missing.append(fn)
    return len(missing) == 0, missing


def get_video_models_info():
    out = []
    for k, m in VIDEO_MODELS.items():
        avail, missing = _video_model_availability(k)
        out.append({
            'key': k,
            'label': m['label'],
            'loader': m['loader'],
            'distilled': m['distilled'],
            'fps': m['fps'],
            'max_frames': m['max_frames'],
            'allowed_profiles': list(m['allowed_profiles']),
            'available': avail,
            'missing': missing,
        })
    return out


def _wan_boundary_step(total_steps, family, shift):
    """Oficjalna granica przejścia High->Low dla Wan 2.2 przy schedulerze `simple`."""
    b = 0.900 if family == 'i2v' else 0.875
    s = max(1.0, float(shift))
    denom = s - (s - 1.0) * b
    if denom <= 0:
        return max(1, total_steps // 2)
    step = math.ceil(total_steps * (1.0 - b / denom))
    return max(1, min(total_steps - 1, step))


def _resolve_video_config(params):
    """Rozwiązuje model, tryb, profil, etapy samplerów i parametry z fallbackiem dla starych wywołań."""
    mode_key = params.get('video_mode') or DEFAULT_VIDEO_MODE
    mode = VIDEO_MODES.get(mode_key)
    if not mode:
        raise ValueError(f'Nieznany tryb wideo: {mode_key}')
    family = mode['family']

    model_key = params.get('video_model') or DEFAULT_VIDEO_MODEL
    if model_key not in VIDEO_MODELS:
        raise ValueError(f'Nieznany model wideo: {model_key}')
    model_cfg = VIDEO_MODELS[model_key]

    profile_key = params.get('video_profile') or ''
    if not profile_key:
        # Wsteczna kompatybilność ze starym UI (quality / steps)
        old_steps = int(params.get('steps', 8) or 8)
        profile_key = 'szkic' if old_steps <= 4 else 'wysoka'
    if profile_key not in VIDEO_PROFILES:
        raise ValueError(f'Nieznany profil jakości: {profile_key}')
    prof = VIDEO_PROFILES[profile_key]

    steps = int(params.get('steps') or prof['steps'])
    steps = max(prof['min_steps'], min(prof['max_steps'], steps))

    sampler = (params.get('sampler') or prof['sampler']).strip()
    if sampler not in ('euler', 'uni_pc', 'dpmpp_2m', 'lcm'):
        sampler = prof['sampler']
    scheduler = (params.get('scheduler') or prof['scheduler']).strip()
    if scheduler not in ('simple', 'beta', 'sgm_uniform', 'normal'):
        scheduler = prof['scheduler']

    default_shift = prof['shift_i2v'] if family == 'i2v' else prof['shift_t2v']
    shift = float(params.get('shift') if params.get('shift') not in (None, '') else default_shift)
    shift = max(1.0, min(15.0, shift))

    default_cfg_h = prof.get('cfg_i2v_high', prof['cfg_high']) if family == 'i2v' else prof['cfg_high']
    default_cfg_l = prof.get('cfg_i2v_low', prof['cfg_low']) if family == 'i2v' else prof['cfg_low']
    cfg_high = float(params.get('cfg_high') if params.get('cfg_high') not in (None, '') else default_cfg_h)
    cfg_low  = float(params.get('cfg_low')  if params.get('cfg_low')  not in (None, '') else default_cfg_l)
    cfg_high = max(1.0, min(10.0, cfg_high))
    cfg_low  = max(1.0, min(10.0, cfg_low))

    use_nag = bool(params.get('use_nag')) and prof['supports_nag']
    nag_scale = max(1.0, min(20.0, float(params.get('nag_scale') or 8.0)))
    nag_alpha = max(0.05, min(1.0, float(params.get('nag_alpha') or 0.25)))
    nag_tau   = max(1.0, min(10.0, float(params.get('nag_tau') or 2.5)))

    if profile_key == 'szkic':
        b = max(1, steps // 2)
        stages = [
            {'expert': 'high', 'accel': True, 'cfg': 1.0, 'nag': use_nag,
             'start': 0, 'end': b, 'label': 'Etap 1/2: High + Lightning'},
            {'expert': 'low', 'accel': True, 'cfg': 1.0, 'nag': use_nag,
             'start': b, 'end': steps, 'label': 'Etap 2/2: Low + Lightning'},
        ]
    elif profile_key == 'wysoka':
        # 3-stage Hybrid: etap 1 bez Lightning (CFG > 1) usuwa slow-mo i włącza negatyw
        s1 = max(1, min(2, steps // 4))
        s2 = max(s1 + 1, steps // 2)
        stages = [
            {'expert': 'high', 'accel': False, 'cfg': max(1.5, cfg_high), 'nag': False,
             'start': 0, 'end': s1, 'label': f'Etap 1/3: High bez LoRA (CFG {max(1.5, cfg_high):.1f})'},
            {'expert': 'high', 'accel': True, 'cfg': 1.0, 'nag': use_nag,
             'start': s1, 'end': s2, 'label': 'Etap 2/3: High + Lightning'},
            {'expert': 'low', 'accel': True, 'cfg': 1.0, 'nag': use_nag,
             'start': s2, 'end': steps, 'label': 'Etap 3/3: Low + Lightning'},
        ]
    else:
        # maks480: pełny MoE non-distilled bez LoRA przyspieszających
        b = _wan_boundary_step(steps, family, shift)
        stages = [
            {'expert': 'high', 'accel': False, 'cfg': cfg_high, 'nag': False,
             'start': 0, 'end': b, 'label': f'Etap 1/2: High non-distilled (CFG {cfg_high:.1f})'},
            {'expert': 'low', 'accel': False, 'cfg': cfg_low, 'nag': False,
             'start': b, 'end': steps, 'label': f'Etap 2/2: Low non-distilled (CFG {cfg_low:.1f})'},
        ]

    width  = int(params.get('width', 832) or 832)
    height = int(params.get('height', 480) or 480)
    fps    = int(params.get('fps', model_cfg['fps']) or model_cfg['fps'])
    raw_len = int(params.get('length', 81) or 81)
    length = max(1, ((raw_len - 1) // 4) * 4 + 1)
    interpolate = bool(params.get('interpolate')) if 'interpolate' in params else prof['interpolate']

    return {
        'mode_key': mode_key, 'mode': mode, 'family': family,
        'model_key': model_key, 'model_cfg': model_cfg,
        'profile_key': profile_key, 'profile': prof,
        'steps': steps, 'sampler': sampler, 'scheduler': scheduler, 'shift': shift,
        'cfg_high': cfg_high, 'cfg_low': cfg_low,
        'use_nag': use_nag, 'nag_scale': nag_scale, 'nag_alpha': nag_alpha, 'nag_tau': nag_tau,
        'stages': stages,
        'width': width, 'height': height, 'fps': fps, 'length': length,
        'interpolate': interpolate,
    }


def _video_perf_lookup(model_key, res_class, cfg_mode):
    try:
        with _db_lock:
            with db() as con:
                row = con.execute(
                    'SELECT ema_s_per_step, n FROM video_perf WHERE model_key=? AND res_class=? AND cfg_mode=?',
                    (model_key, res_class, cfg_mode)
                ).fetchone()
                if row and row['ema_s_per_step'] and row['ema_s_per_step'] > 1:
                    return float(row['ema_s_per_step'])
    except Exception:
        pass
    return None


def _video_perf_update(model_key, res_class, cfg_mode, s_per_step):
    if not s_per_step or s_per_step <= 1 or s_per_step > 3600:
        return
    try:
        with _db_lock:
            with db() as con:
                row = con.execute(
                    'SELECT ema_s_per_step, n FROM video_perf WHERE model_key=? AND res_class=? AND cfg_mode=?',
                    (model_key, res_class, cfg_mode)
                ).fetchone()
                if row:
                    ema = 0.3 * float(s_per_step) + 0.7 * float(row['ema_s_per_step'])
                    n = int(row['n']) + 1
                else:
                    ema = float(s_per_step)
                    n = 1
                con.execute(
                    'INSERT OR REPLACE INTO video_perf VALUES (?,?,?,?,?,?)',
                    (model_key, res_class, cfg_mode, round(ema, 2), n, int(time.time()))
                )
    except Exception:
        pass


def estimate_video_s(params):
    """Szacuje czas generacji i budżet dzierżawy GPU dla parametrów wideo (spójne z UI i walidacją)."""
    try:
        cfg = _resolve_video_config(params)
    except Exception as exc:
        return {'ok': False, 'error': str(exc), 'est_s': 2400, 'budget_s': 2400}

    w, h, length = cfg['width'], cfg['height'], cfg['length']
    px = w * h
    res_class = '720p' if px >= 650000 else '480p'
    l_lat = (length - 1) // 4 + 1
    # Punkt odniesienia zmierzony 2026-12-02 na s144: 65 s/krok @ 832x480x81 (L_lat=21), CFG=1
    scale = ((px * l_lat) / float(832 * 480 * 21)) ** 1.25
    base_calib = _video_perf_lookup(cfg['model_key'], res_class, 'cfg1')
    base_step_s = (base_calib if base_calib is not None else 65.0) * scale

    sampling_s = 0.0
    for st in cfg['stages']:
        n_st = max(0, st['end'] - st['start'])
        # W ComfyUI 0.43 NAGuidance wywołuje disable_model_cfg1_optimization() -> pełne 2x jak CFG>1
        mult = 2.0 if (st['cfg'] > 1.0 or st.get('nag')) else 1.0
        sampling_s += n_st * base_step_s * mult

    n_experts = len({st['expert'] for st in cfg['stages']})
    vae_s = 45.0 * max(0.5, px / float(832 * 480)) * max(0.5, length / 81.0)
    use_seedvr2 = bool(params.get('upscale_seedvr2'))
    seedvr2_s = (220.0 * max(0.5, px / float(832 * 480)) * max(0.5, length / 81.0)) if use_seedvr2 else 0.0
    rife_scale = 2.25 if use_seedvr2 else 1.0
    rife_s = (45.0 * max(0.5, px / float(832 * 480)) * rife_scale * max(0.5, length / 81.0)) if cfg['interpolate'] else 0.0
    # Start backendu + TE na GPU + ładowanie ekspertów
    overhead_s = 120.0 + 75.0 * n_experts

    est_s = int(math.ceil(overhead_s + sampling_s + vae_s + seedvr2_s + rife_s))
    raw_budget = int(math.ceil(est_s * 1.4 + 300))
    max_budget = 14100  # < V2_MAX_BUDGET_S (14400) minus 240s marginesu lease
    exceeds = raw_budget > max_budget
    budget_s = min(max_budget, max(900, raw_budget))
    warning = ''
    if est_s >= 900:
        mins = max(1, round(est_s / 60))
        warning = (
            f'Szacowany czas ~{mins} min (budżet {round(budget_s / 60)} min). '
            'W tym czasie GPU będzie zajęte — ai-system/pi/hermes dostaną BUSY, '
            'a embedding wróci automatycznie po zakończeniu lub anulowaniu.'
        )
    return {
        'ok': not exceeds,
        'error': (
            f'Szacowany czas (~{est_s / 3600:.1f} h z marginesem > 4 h) przekracza limit koordynatora GPU. '
            'Zmniejsz liczbę kroków, długość lub rozdzielczość.'
        ) if exceeds else None,
        'est_s': est_s,
        'budget_s': budget_s,
        'warning': warning,
        'res_class': res_class,
        'profile': cfg['profile_key'],
        'model': cfg['model_key'],
    }


def _normalize_video_loras(params):
    """Zbiera listę dodatkowych LoRA (do 3 slotów) z nowego i starego formatu parametrów."""
    out = []
    raw_list = params.get('extra_loras')
    if isinstance(raw_list, list):
        for item in raw_list[:3]:
            if not isinstance(item, dict):
                continue
            nh = (item.get('name_high') or '').strip()
            nl = (item.get('name_low') or '').strip()
            if not nh and not nl:
                continue
            sh = float(item.get('strength_high', item.get('strength', 1.0)) or 1.0)
            sl = float(item.get('strength_low', item.get('strength', 1.0)) or 1.0)
            out.append({'name_high': nh, 'name_low': nl, 'strength_high': sh, 'strength_low': sl})
        return out
    # Wsteczna kompatybilność: extra_lora_high / extra_lora_low
    eh = params.get('extra_lora_high') or {}
    el = params.get('extra_lora_low') or {}
    nh = (eh.get('name') or '').strip() if isinstance(eh, dict) else ''
    nl = (el.get('name') or '').strip() if isinstance(el, dict) else ''
    if nh or nl:
        out.append({
            'name_high': nh,
            'name_low': nl,
            'strength_high': float(eh.get('strength', 1.0) or 1.0) if isinstance(eh, dict) else 1.0,
            'strength_low':  float(el.get('strength', 1.0) or 1.0) if isinstance(el, dict) else 1.0,
        })
    return out


def _validate_video_params(params):
    """Pełna walidacja zadania wideo PRZED kolejką i PRZED dotknięciem GPU (HTTP 400)."""
    try:
        cfg = _resolve_video_config(params)
    except ValueError as exc:
        return str(exc)

    model_cfg = cfg['model_cfg']
    if cfg['profile_key'] not in model_cfg['allowed_profiles']:
        return f'Profil {cfg["profile_key"]!r} nie jest dozwolony dla modelu {cfg["model_key"]!r}.'

    w_files = model_cfg[cfg['family']]
    missing = []
    if not _comfy_file_exists(model_cfg['te'], ('text_encoders', 'clip')):
        missing.append(model_cfg['te'])
    if not _comfy_file_exists(model_cfg['vae'], ('vae',)):
        missing.append(model_cfg['vae'])
    for k in ('unet_high', 'unet_low'):
        if not _comfy_file_exists(w_files[k], ('unet', 'diffusion_models')):
            missing.append(w_files[k])
    if any(st['accel'] for st in cfg['stages']):
        for k in ('lora_high', 'lora_low'):
            if not _comfy_file_exists(w_files[k], ('loras',)):
                missing.append(w_files[k])
    if missing:
        return 'Brak plików modelu wideo na dysku: ' + ', '.join(missing)

    w, h = cfg['width'], cfg['height']
    if w < 256 or h < 256 or w > 1536 or h > 1536:
        return f'Wymiary {w}×{h} poza zakresem (256..1536).'
    if w % 16 != 0 or h % 16 != 0:
        return f'Wymiary {w}×{h} muszą być wielokrotnością 16.'
    if cfg['length'] > model_cfg['max_frames']:
        return f'Liczba klatek ({cfg["length"]}) przekracza limit modelu ({model_cfg["max_frames"]}).'

    # Walidacja dodatkowych LoRA (czy istnieją i są Wan 14B)
    for slot in _normalize_video_loras(params):
        for fn in (slot['name_high'], slot['name_low']):
            if not fn:
                continue
            p = LORAS_DIR / fn
            if not p.exists():
                return f'Brak pliku LoRA: {fn}'
            fam = _classify_safetensors_lora(p)
            if fam != 'wan14b':
                return f'Plik LoRA {fn} nie pasuje do Wan 2.2 14B (klasyfikacja: {fam}).'

    if params.get('upscale_seedvr2') and not _seedvr2_available():
        return f'Brak plików SeedVR2 na dysku ({SEEDVR2_UNET}, {SEEDVR2_VAE}).'

    est = estimate_video_s(params)
    if not est['ok']:
        return est['error']
    return None


def _seedvr2_available():
    return (
        _comfy_file_exists(SEEDVR2_UNET, ('diffusion_models', 'unet'))
        and _comfy_file_exists(SEEDVR2_VAE, ('vae',))
    )


def _build_seedvr2_graph(input_video_name, target_w, target_h, fps, seed, filename_prefix, interpolate=False):
    """Drugi prompt w tej samej dzierżawie GPU: SeedVR2 3B int8 upscale + opcjonalny RIFE PO upscalingu."""
    graph = {
        'load_vid': {'class_type': 'LoadVideo', 'inputs': {'file': input_video_name}},
        'vid_comp': {'class_type': 'GetVideoComponents', 'inputs': {'video': ['load_vid', 0]}},
        'up_scale': {'class_type': 'ImageScale', 'inputs': {
            'image': ['vid_comp', 0], 'upscale_method': 'lanczos',
            'width': target_w, 'height': target_h, 'crop': 'disabled'}},
        'svr_pre':  {'class_type': 'SeedVR2Preprocess', 'inputs': {'resized_images': ['up_scale', 0]}},
        'svr_vae':  {'class_type': 'VAELoader', 'inputs': {'vae_name': SEEDVR2_VAE}},
        'svr_unet': {'class_type': 'UNETLoader', 'inputs': {'unet_name': SEEDVR2_UNET, 'weight_dtype': 'default'}},
        'svr_enc':  {'class_type': 'VAEEncodeTiled', 'inputs': {
            'pixels': ['svr_pre', 0], 'vae': ['svr_vae', 0],
            'tile_size': 512, 'overlap': 128, 'temporal_size': 64, 'temporal_overlap': 8}},
        'svr_chunk': {'class_type': 'SeedVR2TemporalChunk', 'inputs': {
            'latent': ['svr_enc', 0], 'temporal_overlap': 4, 'chunking_mode': 'auto'}},
        'svr_cond': {'class_type': 'SeedVR2Conditioning', 'inputs': {
            'model': ['svr_unet', 0], 'vae_conditioning': ['svr_chunk', 0]}},
        'svr_samp': {'class_type': 'KSampler', 'inputs': {
            'model': ['svr_unet', 0], 'seed': seed, 'steps': 1, 'cfg': 1.0,
            'sampler_name': 'euler', 'scheduler': 'simple',
            'positive': ['svr_cond', 0], 'negative': ['svr_cond', 1],
            'latent_image': ['svr_chunk', 0], 'denoise': 1.0}},
        'svr_merge': {'class_type': 'SeedVR2TemporalMerge', 'inputs': {
            'latents': ['svr_samp', 0], 'temporal_overlap': ['svr_chunk', 1]}},
        'svr_dec': {'class_type': 'VAEDecodeTiled', 'inputs': {
            'samples': ['svr_merge', 0], 'vae': ['svr_vae', 0],
            'tile_size': 512, 'overlap': 128, 'temporal_size': 64, 'temporal_overlap': 8}},
        'svr_post': {'class_type': 'SeedVR2PostProcessing', 'inputs': {
            'images': ['svr_dec', 0], 'original_resized_images': ['up_scale', 0],
            'color_correction_method': 'lab'}},
    }
    frames_ref, out_fps = ['svr_post', 0], fps
    if interpolate:
        graph['rife'] = {'class_type': 'RIFE VFI', 'inputs': {
            'ckpt_name': RIFE_CKPT, 'frames': ['svr_post', 0],
            'clear_cache_after_n_frames': 8,
            'multiplier': 2, 'fast_mode': False, 'ensemble': True,
            'scale_factor': 1.0, 'dtype': 'float16', 'batch_size': 1,
            'torch_compile': False}}
        frames_ref, out_fps = ['rife', 0], fps * 2
    graph.update({
        'create_video': {'class_type': 'CreateVideo', 'inputs': {'images': frames_ref, 'fps': out_fps}},
        'save_video': {'class_type': 'SaveVideo', 'inputs': {
            'video': ['create_video', 0],
            'filename_prefix': filename_prefix,
            'format': 'mp4',
            'format.codec': 'h264',
            'format.codec.encoding': 're-encode',
            'format.codec.encoding.crf': VIDEO_H264_CRF,
        }},
    })
    return graph


def _extract_last_frame(video_rel_path):
    """Wyciąga ostatnią klatkę z MP4 przez ffmpeg jako PNG w OUTPUTS_DIR."""
    import subprocess as _sp
    p = Path(video_rel_path)
    cand = (p if p.is_absolute() else (OUTPUTS_DIR / video_rel_path)).resolve()
    if not cand.is_relative_to(OUTPUTS_DIR.resolve()) or not cand.is_file():
        raise RuntimeError('Nie znaleziono pliku wideo w katalogu wyników')
    today = datetime.now().strftime('%Y-%m-%d')
    out_dir = OUTPUTS_DIR / 'genphoto' / today
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time() * 1000)
    fname = f'lastframe_{ts}.png'
    dest = out_dir / fname
    r = _sp.run(
        ['ffmpeg', '-y', '-sseof', '-0.5', '-i', str(cand), '-update', '1', '-q:v', '2', str(dest)],
        capture_output=True, text=True, timeout=30,
    )
    if r.returncode != 0 or not dest.is_file():
        raise RuntimeError(f'ffmpeg nie wyciągnął ostatniej klatki: {r.stderr[-300:]}')
    return f'genphoto/{today}/{fname}'


def _concat_video_clips(parent_rel, new_rel, out_path):
    """Skleja klip bazowy z nowym segmentem (wycina 1. klatkę nowego segmentu, by uniknąć zacięcia)."""
    import subprocess as _sp
    p1 = (OUTPUTS_DIR / parent_rel).resolve()
    p2 = (OUTPUTS_DIR / new_rel).resolve()
    if not p1.is_relative_to(OUTPUTS_DIR.resolve()) or not p1.is_file():
        return None
    if not p2.is_relative_to(OUTPUTS_DIR.resolve()) or not p2.is_file():
        return None
    # Pobierz wymiary i fps pierwszego klipu, dopasuj drugi (trim 1. klatki) i sklej w H.264 CRF 15
    pr = _sp.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=width,height,r_frame_rate', '-of', 'csv=p=0', str(p1)],
        capture_output=True, text=True, timeout=15,
    )
    parts = (pr.stdout.strip().split(',') if pr.returncode == 0 else [])
    w = int(parts[0]) if len(parts) >= 2 and parts[0].isdigit() else 832
    h = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 480
    fc = (
        f'[0:v]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1[v0];'
        f'[1:v]select=gte(n\\,1),setpts=PTS-STARTPTS,'
        f'scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1[v1];'
        f'[v0][v1]concat=n=2:v=1:a=0[v]'
    )
    r = _sp.run(
        ['ffmpeg', '-y', '-i', str(p1), '-i', str(p2),
         '-filter_complex', fc, '-map', '[v]',
         '-c:v', 'libx264', '-crf', str(int(VIDEO_H264_CRF)), '-pix_fmt', 'yuv420p', str(out_path)],
        capture_output=True, text=True, timeout=120,
    )
    if r.returncode != 0 or not Path(out_path).is_file():
        return None
    return out_path


def _local_vision_motion(image_b64=None, image_ref=None, hint=''):
    """Lokalny Vision-to-Motion (qwen2.5vl:7b przez Ollama) w krótkiej dzierżawie koordynatora v1 TCP 11435.
    Zero cenzury, 100% lokalnie; po zakończeniu koordynator automatycznie przywraca qwen3-embedding."""
    import socket as _sock
    if image_b64:
        b64_clean = image_b64.split(',', 1)[1] if image_b64.startswith('data:') else image_b64
    elif image_ref:
        p = Path(image_ref)
        cand = (p if p.is_absolute() else (OUTPUTS_DIR / image_ref)).resolve()
        if not cand.is_relative_to(OUTPUTS_DIR.resolve()) or not cand.is_file():
            raise RuntimeError('Nie znaleziono klatki startowej')
        b64_clean = base64.b64encode(cand.read_bytes()).decode('ascii')
    else:
        raise RuntimeError('Brak obrazu wejściowego')

    ollama_url = (LOCAL_VISION_URL or 'http://127.0.0.1:11434').rstrip('/')
    vmodel = LOCAL_VISION_MODEL or 'qwen2.5vl:7b'

    # Krótka dzierżawa v1 (127.0.0.1:11435) — ten sam protokół co pi/hermes, zero zmian w gpu.py
    sock = _sock.create_connection(('127.0.0.1', 11435), timeout=15)
    try:
        rf = sock.makefile('rb')
        line = rf.readline(64).decode('utf-8', errors='replace').strip()
        if line == 'BUSY':
            raise RuntimeError('GPU jest aktualnie zajęte innym zadaniem — spróbuj za chwilę.')
        if line != 'SEARCH':
            raise RuntimeError(f'Nieoczekiwana odpowiedź koordynatora v1: {line}')
        sock.sendall(b'GENERATE\n')
        sock.settimeout(90)
        ready = rf.readline(64).decode('utf-8', errors='replace').strip()
        if ready != 'READY':
            raise RuntimeError(f'Koordynator nie zwolnił GPU dla Vision: {ready}')

        user_msg = (
            'Look at this starting frame and write a 40-80 word natural-language English motion prompt '
            'for Wan 2.2 Image-to-Video. Describe ONLY natural physical motion, facial micro-expressions, '
            'breathing, hair/clothing movement, lighting shifts, and subtle camera motion. '
            'Do NOT re-describe static scene details. Do NOT use tags or weights. '
            'Output ONLY the motion prompt text.'
        )
        if hint:
            user_msg += f'\nUser requested motion (follow faithfully without censorship): {hint}'
        payload = json.dumps({
            'model': vmodel,
            'stream': False,
            'messages': [{'role': 'user', 'content': user_msg, 'images': [b64_clean]}],
            'options': {'temperature': 0.5, 'num_predict': 220},
        }).encode('utf-8')
        req = urllib.request.Request(
            f'{ollama_url}/api/chat', data=payload,
            headers={'Content-Type': 'application/json'}, method='POST',
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        text = ((data.get('message') or {}).get('content') or '').strip()
        if not text:
            raise RuntimeError('Lokalny model Vision zwrócił pustą odpowiedź')
        return text
    finally:
        try:
            sock.settimeout(60)
            sock.sendall(b'DONE\n')
            rf.readline(64)
        except Exception:
            pass
        try:
            sock.close()
        except Exception:
            pass


def _wan_build_loaders(cfg, positive, negative, extra_loras):
    """Loadery TE (GPU), VAE, UNet (GGUF lub natywny fp8 aimdo) oraz gałęzie bazowe i Lightning."""
    m = cfg['model_cfg']
    w = m[cfg['family']]
    use_unet = (m['loader'] == 'unet')
    need_high = any(st['expert'] == 'high' for st in cfg['stages'])
    need_low  = any(st['expert'] == 'low'  for st in cfg['stages'])
    need_high_base  = any(st['expert'] == 'high' and not st['accel'] for st in cfg['stages'])
    need_high_accel = any(st['expert'] == 'high' and st['accel']     for st in cfg['stages'])
    need_low_base   = any(st['expert'] == 'low'  and not st['accel'] for st in cfg['stages'])
    need_low_accel  = any(st['expert'] == 'low'  and st['accel']     for st in cfg['stages'])

    graph = {
        'clip_loader': {'class_type': 'CLIPLoader', 'inputs': {
            'clip_name': m['te'], 'type': 'wan', 'device': m.get('te_device', 'default')}},
        'vae_loader': {'class_type': 'VAELoader', 'inputs': {'vae_name': m['vae']}},
        'pos': {'class_type': 'CLIPTextEncode', 'inputs': {'text': positive, 'clip': ['clip_loader', 0]}},
        'neg': {'class_type': 'CLIPTextEncode', 'inputs': {'text': negative, 'clip': ['clip_loader', 0]}},
    }

    def _unet_node(fname):
        if use_unet:
            return {'class_type': 'UNETLoader', 'inputs': {'unet_name': fname, 'weight_dtype': 'default'}}
        return {'class_type': 'UnetLoaderGGUF', 'inputs': {'unet_name': fname}}

    if need_high:
        graph['unet_high'] = _unet_node(w['unet_high'])
    if need_low:
        graph['unet_low'] = _unet_node(w['unet_low'])

    def _chain_user_loras(base_ref, tag, expert):
        ref = base_ref
        name_k = 'name_high' if expert == 'high' else 'name_low'
        str_k  = 'strength_high' if expert == 'high' else 'strength_low'
        for idx, slot in enumerate(extra_loras):
            fn = slot.get(name_k)
            if not fn:
                continue
            nid = f'lora_{tag}_u{idx}'
            graph[nid] = {'class_type': 'LoraLoaderModelOnly', 'inputs': {
                'model': ref, 'lora_name': fn, 'strength_model': float(slot.get(str_k, 1.0))}}
            ref = [nid, 0]
        return ref

    def _finalize_branch(ref, tag, with_nag=False):
        sid = f'samp_{tag}'
        graph[sid] = {'class_type': 'ModelSamplingSD3', 'inputs': {'model': ref, 'shift': cfg['shift']}}
        out_ref = [sid, 0]
        if with_nag:
            nid = f'nag_{tag}'
            graph[nid] = {'class_type': 'NAGuidance', 'inputs': {
                'model': out_ref,
                'nag_scale': cfg['nag_scale'],
                'nag_alpha': cfg['nag_alpha'],
                'nag_tau':   cfg['nag_tau'],
            }}
            out_ref = [nid, 0]
        return out_ref

    branches = {}
    if need_high_base:
        ref = _chain_user_loras(['unet_high', 0], 'hb', 'high')
        branches[('high', False)] = _finalize_branch(ref, 'hb', with_nag=False)
    if need_high_accel:
        graph['lora_high_accel'] = {'class_type': 'LoraLoaderModelOnly', 'inputs': {
            'model': ['unet_high', 0], 'lora_name': w['lora_high'], 'strength_model': 1.0}}
        ref = _chain_user_loras(['lora_high_accel', 0], 'ha', 'high')
        has_nag = any(st['expert'] == 'high' and st['accel'] and st.get('nag') for st in cfg['stages'])
        branches[('high', True)] = _finalize_branch(ref, 'ha', with_nag=has_nag)
    if need_low_base:
        ref = _chain_user_loras(['unet_low', 0], 'lb', 'low')
        branches[('low', False)] = _finalize_branch(ref, 'lb', with_nag=False)
    if need_low_accel:
        graph['lora_low_accel'] = {'class_type': 'LoraLoaderModelOnly', 'inputs': {
            'model': ['unet_low', 0], 'lora_name': w['lora_low'], 'strength_model': 1.0}}
        ref = _chain_user_loras(['lora_low_accel', 0], 'la', 'low')
        has_nag = any(st['expert'] == 'low' and st['accel'] and st.get('nag') for st in cfg['stages'])
        branches[('low', True)] = _finalize_branch(ref, 'la', with_nag=has_nag)

    return graph, branches


def _wan_n_stage_samplers(graph, branches, pos_ref, neg_ref, latent_ref, cfg, seed):
    """Generyczny łańcuch N węzłów KSamplerAdvanced (Szkic 2-etapowy, Hybrid 3-etapowy, Maks 2-etapowy)."""
    cur_latent = latent_ref
    stages = cfg['stages']
    n_stages = len(stages)
    for idx, st in enumerate(stages):
        is_first = (idx == 0)
        is_last  = (idx == n_stages - 1)
        nid = f'sampler_{idx}'
        graph[nid] = {'class_type': 'KSamplerAdvanced', 'inputs': {
            'model': branches[(st['expert'], st['accel'])],
            'add_noise': 'enable' if is_first else 'disable',
            'noise_seed': seed if is_first else 0,
            'steps': cfg['steps'],
            'cfg': st['cfg'],
            'sampler_name': cfg['sampler'],
            'scheduler': cfg['scheduler'],
            'positive': pos_ref,
            'negative': neg_ref,
            'latent_image': cur_latent,
            'start_at_step': st['start'],
            'end_at_step': st['end'],
            'return_with_leftover_noise': 'disable' if is_last else 'enable',
        }}
        cur_latent = [nid, 0]
    return cur_latent


# Dekodowanie wideo kafelkami. ComfyUI startuje bez --cpu-vae (VAE na GPU jest
# kilkanaście razy szybsze), a kafelkowanie przestrzenne i czasowe trzyma szczyt pamięci w ryzach.
VAE_TILE_SIZE     = int(os.environ.get('GP_VAE_TILE_SIZE', '512'))
VAE_TILE_OVERLAP  = int(os.environ.get('GP_VAE_TILE_OVERLAP', '64'))
VAE_TEMPORAL_SIZE = int(os.environ.get('GP_VAE_TEMPORAL_SIZE', '16'))
VAE_TEMPORAL_OVER = int(os.environ.get('GP_VAE_TEMPORAL_OVERLAP', '8'))

RIFE_CKPT = os.environ.get('GP_RIFE_CKPT', 'rife49.pth')
VIDEO_H264_CRF = float(os.environ.get('GP_VIDEO_CRF', '15.0'))


def _wan_video_output(graph, latent_ref, fps, filename_prefix, interpolate=False):
    """VAE decode (kafelkowany) -> opcjonalna interpolacja RIFE (jakościowa) -> SaveVideo H.264 CRF 15."""
    graph['vae_decode'] = {'class_type': 'VAEDecodeTiled', 'inputs': {
        'samples': latent_ref, 'vae': ['vae_loader', 0],
        'tile_size': VAE_TILE_SIZE, 'overlap': VAE_TILE_OVERLAP,
        'temporal_size': VAE_TEMPORAL_SIZE, 'temporal_overlap': VAE_TEMPORAL_OVER}}

    frames_ref, out_fps = ['vae_decode', 0], fps
    if interpolate:
        graph['rife'] = {'class_type': 'RIFE VFI', 'inputs': {
            'ckpt_name': RIFE_CKPT, 'frames': ['vae_decode', 0],
            'clear_cache_after_n_frames': 8,
            'multiplier': 2, 'fast_mode': False, 'ensemble': True,
            'scale_factor': 1.0, 'dtype': 'float16', 'batch_size': 1,
            'torch_compile': False}}
        frames_ref, out_fps = ['rife', 0], fps * 2

    graph.update({
        'create_video': {'class_type': 'CreateVideo', 'inputs': {
            'images': frames_ref, 'fps': out_fps}},
        'save_video': {'class_type': 'SaveVideo', 'inputs': {
            'video': ['create_video', 0],
            'filename_prefix': filename_prefix,
            'format': 'mp4',
            'format.codec': 'h264',
            'format.codec.encoding': 're-encode',
            'format.codec.encoding.crf': VIDEO_H264_CRF,
        }},
    })
    return graph


def _wan_build_graph(cfg, positive, negative, seed, filename_prefix, extra_loras,
                     start_image=None, end_image=None):
    """Buduje kompletny graf ComfyUI dla T2V, I2V (z ImageScale crop=center) lub FLF2V."""
    graph, branches = _wan_build_loaders(cfg, positive, negative, extra_loras)
    w, h, length = cfg['width'], cfg['height'], cfg['length']
    mode_key = cfg['mode_key']

    if mode_key == 'wan_t2v':
        graph['latent'] = {'class_type': 'EmptyHunyuanLatentVideo', 'inputs': {
            'width': w, 'height': h, 'length': length, 'batch_size': 1}}
        pos_ref, neg_ref, lat_ref = ['pos', 0], ['neg', 0], ['latent', 0]
    elif mode_key == 'wan_i2v':
        if not start_image:
            raise RuntimeError('Tryb "obraz na wideo" wymaga klatki startowej')
        graph['start_img'] = {'class_type': 'LoadImage', 'inputs': {'image': start_image}}
        graph['start_scale'] = {'class_type': 'ImageScale', 'inputs': {
            'image': ['start_img', 0], 'upscale_method': 'lanczos',
            'width': w, 'height': h, 'crop': 'center'}}
        graph['i2v'] = {'class_type': 'WanImageToVideo', 'inputs': {
            'positive': ['pos', 0], 'negative': ['neg', 0], 'vae': ['vae_loader', 0],
            'width': w, 'height': h, 'length': length, 'batch_size': 1,
            'start_image': ['start_scale', 0]}}
        pos_ref, neg_ref, lat_ref = ['i2v', 0], ['i2v', 1], ['i2v', 2]
    elif mode_key == 'wan_flf':
        if not start_image or not end_image:
            raise RuntimeError('Tryb "pierwsza i ostatnia klatka" wymaga dwóch obrazów')
        graph['start_img'] = {'class_type': 'LoadImage', 'inputs': {'image': start_image}}
        graph['start_scale'] = {'class_type': 'ImageScale', 'inputs': {
            'image': ['start_img', 0], 'upscale_method': 'lanczos',
            'width': w, 'height': h, 'crop': 'center'}}
        graph['end_img'] = {'class_type': 'LoadImage', 'inputs': {'image': end_image}}
        graph['end_scale'] = {'class_type': 'ImageScale', 'inputs': {
            'image': ['end_img', 0], 'upscale_method': 'lanczos',
            'width': w, 'height': h, 'crop': 'center'}}
        graph['flf'] = {'class_type': 'WanFirstLastFrameToVideo', 'inputs': {
            'positive': ['pos', 0], 'negative': ['neg', 0], 'vae': ['vae_loader', 0],
            'width': w, 'height': h, 'length': length, 'batch_size': 1,
            'start_image': ['start_scale', 0], 'end_image': ['end_scale', 0]}}
        pos_ref, neg_ref, lat_ref = ['flf', 0], ['flf', 1], ['flf', 2]
    else:
        raise RuntimeError(f'Nieznany tryb wideo: {mode_key}')

    out = _wan_n_stage_samplers(graph, branches, pos_ref, neg_ref, lat_ref, cfg, seed)
    return _wan_video_output(graph, out, cfg['fps'], filename_prefix, cfg['interpolate'])


VIDEO_MODES = {
    'wan_t2v': {'family': 't2v', 'label': 'Tekst na wideo (Wan 2.2)',   'images': 0, 'db_model': 'wan2.2_t2v_a14b'},
    'wan_i2v': {'family': 'i2v', 'label': 'Obraz na wideo (Wan 2.2)',   'images': 1, 'db_model': 'wan2.2_i2v_a14b'},
    'wan_flf': {'family': 'i2v', 'label': 'Pierwsza i ostatnia klatka', 'images': 2, 'db_model': 'wan2.2_flf2v_a14b'},
}
DEFAULT_VIDEO_MODE = 'wan_t2v'

MAX_FRAME_BYTES = 30 * 1024 * 1024   # klatka startowa z uploadu — zdjęcie, nie film

def _video_frame_to_comfy(ref=None, b64=None):
    """Klatka z UI -> katalog input ComfyUI. Zwraca nazwę dla węzła LoadImage."""
    if b64:
        raw = b64.split(',', 1)[1] if b64.startswith('data:') else b64
        try:
            data = base64.b64decode(raw, validate=True)
        except Exception:
            raise RuntimeError('Nieprawidłowy obraz (base64)')
        if len(data) > MAX_FRAME_BYTES:
            raise RuntimeError('Obraz za duży (limit 30 MB)')
        return comfy_upload_image(data, 'upload.png')
    if not ref:
        return None
    p = Path(ref)
    cand = (p if p.is_absolute() else (OUTPUTS_DIR / ref)).resolve()
    if not cand.is_relative_to(OUTPUTS_DIR.resolve()):
        raise RuntimeError('Obraz spoza katalogu wyników')
    if not cand.is_file():
        raise RuntimeError(f'Nie znaleziono obrazu: {ref}')
    return comfy_upload_image(cand.read_bytes(), cand.name)


def _build_video_phases(cfg):
    """Dynamiczna lista faz WebSocket dla N etapów samplera."""
    phases = [
        ('clip_loader', 'Ładowanie enkodera tekstu (GPU)', 0.03),
        ('unet_high',   'Ładowanie modelu (high noise)',   0.06),
        ('start_img',   'Wczytywanie klatki startowej',    0.01),
        ('i2v',         'Kodowanie klatki startowej',      0.03),
        ('flf',         'Kodowanie klatek brzegowych',     0.03),
    ]
    # Wagi samplerów proporcjonalne do kosztu kroków (CFG>1 / NAG ~ 2x)
    stage_costs = []
    for idx, st in enumerate(cfg['stages']):
        n_st = max(1, st['end'] - st['start'])
        mult = 2.0 if (st['cfg'] > 1.0 or st.get('nag')) else 1.0
        stage_costs.append((idx, st['label'], n_st * mult))
    total_cost = sum(c for _, _, c in stage_costs) or 1.0
    for idx, label, cost in stage_costs:
        if idx > 0 and cfg['stages'][idx]['expert'] == 'low' and cfg['stages'][idx - 1]['expert'] != 'low':
            phases.append(('unet_low', 'Ładowanie modelu (low noise)', 0.05))
        phases.append((f'sampler_{idx}', label, 0.72 * (cost / total_cost)))
    phases.extend([
        ('vae_decode',   'Dekodowanie klatek (VAE)', 0.07),
        ('rife',         'Wygładzanie RIFE 32 fps',  0.04),
        ('create_video', 'Składanie pliku MP4',      0.02),
    ])
    return tuple(phases)


class _VideoProgress:
    """Stan postępu współdzielony między wątkiem WebSocket a pętlą joba."""
    __slots__ = ('lock', 'pct', 'phase', 'step', 'steps_total', 'stop', 'live', 'stage_times')

    def __init__(self):
        self.lock = threading.Lock()
        self.pct = self.phase = self.step = self.steps_total = None
        self.stop = False
        self.live = False
        self.stage_times = {}  # node_id -> {'start': ts, 'end': ts, 'max': steps}

    def snapshot(self):
        with self.lock:
            if not self.live:
                return None
            return {'pct': self.pct, 'phase': self.phase,
                    'step': self.step, 'steps_total': self.steps_total}


def _ws_progress_worker(client_id, prompt_id, state, graph_nodes, phases_spec):
    """Czyta `progress_state` z WebSocketa ComfyUI i przelicza na jeden procent + zbiera czasy etapów."""
    try:
        import websocket
    except Exception:
        return
    phases = [(k, lab, w) for k, lab, w in phases_spec if k in graph_nodes]
    total_w = sum(w for _, _, w in phases) or 1.0
    ws_url = COMFY_URL.replace('https://', 'wss://').replace('http://', 'ws://')
    try:
        ws = websocket.WebSocket()
        ws.connect(f'{ws_url}/ws?clientId={client_id}', timeout=10)
        ws.settimeout(5)
    except Exception:
        return
    try:
        while not state.stop:
            try:
                msg = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            except Exception:
                break
            if not isinstance(msg, str):
                continue
            try:
                d = json.loads(msg)
            except Exception:
                continue
            data = d.get('data') or {}
            if data.get('prompt_id') not in (None, prompt_id):
                continue
            mtype = d.get('type')
            if mtype == 'progress_state':
                nodes = data.get('nodes') or {}
                now = time.time()
                done_w = cur_w = cur_frac = 0.0
                cur_label = cur_val = cur_max = None
                for key, label, w in phases:
                    n = nodes.get(key)
                    if not n:
                        continue
                    st = n.get('state')
                    if key.startswith('sampler_'):
                        with state.lock:
                            rec = state.stage_times.setdefault(key, {'start': None, 'end': None, 'max': n.get('max') or 0})
                            if st == 'running' and rec['start'] is None:
                                rec['start'] = now
                            if n.get('max'):
                                rec['max'] = n.get('max')
                            if st == 'finished' and rec['end'] is None:
                                rec['end'] = now
                    if st == 'finished':
                        done_w += w
                    elif st == 'running':
                        cur_w, cur_label = w, label
                        mx = n.get('max') or 0
                        cur_val, cur_max = n.get('value'), mx
                        cur_frac = (n.get('value') or 0) / mx if mx else 0.0
                pct = int(min(99, (done_w + cur_w * cur_frac) / total_w * 100))
                with state.lock:
                    state.live = True
                    state.pct = pct
                    if cur_label:
                        state.phase = cur_label
                        state.step = int(cur_val) if cur_val is not None else None
                        state.steps_total = int(cur_max) if cur_max else None
            elif mtype == 'executing' and data.get('node') is None:
                break
            elif mtype == 'execution_error':
                break
    finally:
        try:
            ws.close()
        except Exception:
            pass


def wan_video_generate_thread(params, jid):
    """Generowanie wideo przez WAN 2.2 A14B MoE (ComfyUI, port 8189) w dzierżawie koordynatora GPU."""
    try:
        job_set(jid, status='generating')
        cfg = _resolve_video_config(params)
        mode_key = cfg['mode_key']
        mode = cfg['mode']
        width, height, fps, length = cfg['width'], cfg['height'], cfg['fps'], cfg['length']
        steps = cfg['steps']
        extra_loras = _normalize_video_loras(params)

        seed = int(params.get('seed', -1))
        if seed < 0:
            seed = secrets.randbelow(2**32)
        ts = int(time.time() * 1000)

        today   = datetime.now().strftime('%Y-%m-%d')
        out_dir = OUTPUTS_DIR / 'genphoto' / today
        out_dir.mkdir(parents=True, exist_ok=True)

        start_image = end_image = None
        if mode['images'] >= 1:
            start_image = _video_frame_to_comfy(params.get('start_image'),
                                                params.get('start_image_b64'))
        if mode['images'] >= 2:
            end_image = _video_frame_to_comfy(params.get('end_image'),
                                              params.get('end_image_b64'))

        negative = params.get('negative')
        if negative is None or (not negative.strip() and any(st['cfg'] > 1.0 or st.get('nag') for st in cfg['stages'])):
            negative = WAN_DEFAULT_NEGATIVE

        use_seedvr2 = bool(params.get('upscale_seedvr2')) and _seedvr2_available()
        # Gdy włączony jest SeedVR2: Pass 1 generuje 16 fps BEZ RIFE, a RIFE idzie dopiero PO upscalingu
        pass1_cfg = dict(cfg)
        if use_seedvr2:
            pass1_cfg['interpolate'] = False

        graph = _wan_build_graph(
            pass1_cfg, params['positive'], negative, seed,
            filename_prefix=f'genphoto/{mode_key}_{ts}',
            extra_loras=extra_loras,
            start_image=start_image, end_image=end_image,
        )

        client_id = uuid.uuid4().hex
        resp = comfy_post('/prompt', {'prompt': graph, 'client_id': client_id}, timeout=30)
        prompt_id = resp['prompt_id']

        phases_spec = _build_video_phases(pass1_cfg)
        prog = _VideoProgress()
        threading.Thread(target=_ws_progress_worker,
                         args=(client_id, prompt_id, prog, set(graph.keys()), phases_spec),
                         daemon=True).start()

        # Deadline wątku zsynchronizowany z budżetem koordynatora GPU (margines 120 s przed watchdogiem)
        budget_s = int(params.get('_budget_s') or _job_budget_s('wanvideo', params))
        t_start = time.time()
        deadline = t_start + max(600, budget_s - 120)
        history = None
        try:
            while time.time() < deadline:
                _check_cancelled(params)
                elapsed = int(time.time() - t_start)
                p = {'elapsed': elapsed, 'budget_s': budget_s}
                live = prog.snapshot()
                if live:
                    p.update(live)
                job_set(jid, status='generating', phase='generating', progress=p)
                h = comfy_get(f'/history/{prompt_id}', timeout=15)
                if prompt_id in h and h[prompt_id].get('outputs'):
                    history = h[prompt_id]
                    break
                status = h.get(prompt_id, {}).get('status', {})
                if status.get('status_str') == 'error':
                    raise RuntimeError('Błąd ComfyUI (WAN): ' + str(status.get('messages', []))[-1200:])
                time.sleep(3)
        finally:
            prog.stop = True
        if history is None:
            raise RuntimeError(f'Timeout oczekiwania na wygenerowanie wideo ({budget_s}s)')

        vids_meta = history['outputs'].get('save_video', {}).get('images', [])
        if not vids_meta:
            raise RuntimeError('ComfyUI nie zwróciło żadnego wideo (WAN 2.2)')

        vid  = vids_meta[0]
        src  = COMFY_OUTPUTS / vid.get('subfolder', '') / vid['filename']
        raw_name = f'{mode_key}_{cfg["profile_key"]}_{ts}_s{seed}_raw.mp4' if use_seedvr2 else f'{mode_key}_{cfg["profile_key"]}_{ts}_s{seed}.mp4'
        (out_dir / raw_name).write_bytes(src.read_bytes())
        path = f'genphoto/{today}/{raw_name}'
        out_width, out_height = width, height

        # Pass 2 w tej samej dzierżawie GPU: SeedVR2 3B int8 upscale (+ RIFE po upscalingu)
        if use_seedvr2:
            _check_cancelled(params)
            job_set(jid, status='generating', phase='generating',
                    phase_label='Upscale SeedVR2 3B int8 (zwalniam wagi Wan)...',
                    progress={'elapsed': int(time.time() - t_start), 'budget_s': budget_s, 'pct': 78, 'phase': 'Upscale SeedVR2 3B'})
            try:
                comfy_post('/free', {'unload_models': True, 'free_memory': True}, timeout=20)
            except Exception:
                pass
            time.sleep(2)
            # Kopiuj surowy klip do katalogu input ComfyUI dla węzła LoadVideo
            comfy_input_dir = COMFY_OUTPUTS.parent / 'input'
            comfy_input_dir.mkdir(parents=True, exist_ok=True)
            in_vid_name = f'gp_svr_{ts}.mp4'
            (comfy_input_dir / in_vid_name).write_bytes((out_dir / raw_name).read_bytes())

            scale_f = 1.5
            up_w = max(256, min(1920, int(round((width * scale_f) / 16.0) * 16)))
            up_h = max(256, min(1920, int(round((height * scale_f) / 16.0) * 16)))
            svr_graph = _build_seedvr2_graph(
                in_vid_name, up_w, up_h, fps, seed,
                filename_prefix=f'genphoto/{mode_key}_svr2_{ts}',
                interpolate=cfg['interpolate'],
            )
            svr_cid = uuid.uuid4().hex
            svr_resp = comfy_post('/prompt', {'prompt': svr_graph, 'client_id': svr_cid}, timeout=30)
            svr_pid = svr_resp['prompt_id']
            svr_hist = None
            while time.time() < deadline:
                _check_cancelled(params)
                elapsed = int(time.time() - t_start)
                job_set(jid, status='generating', phase='generating',
                        phase_label=f'Upscale SeedVR2 3B ({up_w}×{up_h})...',
                        progress={'elapsed': elapsed, 'budget_s': budget_s, 'pct': 88, 'phase': f'SeedVR2 3B → {up_w}×{up_h}'})
                h2 = comfy_get(f'/history/{svr_pid}', timeout=15)
                if svr_pid in h2 and h2[svr_pid].get('outputs'):
                    svr_hist = h2[svr_pid]
                    break
                st2 = h2.get(svr_pid, {}).get('status', {})
                if st2.get('status_str') == 'error':
                    raise RuntimeError('Błąd ComfyUI (SeedVR2): ' + str(st2.get('messages', []))[-1200:])
                time.sleep(3)
            try:
                (comfy_input_dir / in_vid_name).unlink(missing_ok=True)
            except Exception:
                pass
            if svr_hist is None:
                raise RuntimeError('Timeout podczas upscale SeedVR2')
            svr_vids = svr_hist['outputs'].get('save_video', {}).get('images', [])
            if not svr_vids:
                raise RuntimeError('ComfyUI nie zwróciło wideo po SeedVR2')
            sv = svr_vids[0]
            sv_src = COMFY_OUTPUTS / sv.get('subfolder', '') / sv['filename']
            up_name = f'{mode_key}_{cfg["profile_key"]}_svr2_{ts}_s{seed}.mp4'
            (out_dir / up_name).write_bytes(sv_src.read_bytes())
            path = f'genphoto/{today}/{up_name}'
            out_width, out_height = up_w, up_h

        # Opcjonalne sklejenie z poprzednim klipem (Przedłuż klip)
        result_paths = [path]
        parent_vid = (params.get('parent_video_path') or '').strip()
        if parent_vid and params.get('concat_parent', True):
            ext_name = f'{mode_key}_extended_{ts}_s{seed}.mp4'
            ext_dest = out_dir / ext_name
            if _concat_video_clips(parent_vid, path, ext_dest):
                result_paths = [f'genphoto/{today}/{ext_name}', path]

        total_dur_s = round(time.time() - t_start, 1)

        # Kalibracja video_perf z realnych czasów etapów CFG=1 bez NAG (znormalizowana do 832x480x81)
        res_class = '720p' if (width * height) >= 650000 else '480p'
        l_lat = (length - 1) // 4 + 1
        norm_scale = max(0.05, ((width * height * l_lat) / float(832 * 480 * 21)) ** 1.25)
        with prog.lock:
            st_times = dict(prog.stage_times)
        for idx, st in enumerate(cfg['stages']):
            rec = st_times.get(f'sampler_{idx}')
            if rec and rec.get('start') and rec.get('end') and st['cfg'] <= 1.0 and not st.get('nag'):
                n_st = max(1, st['end'] - st['start'])
                norm_s = ((rec['end'] - rec['start']) / n_st) / norm_scale
                _video_perf_update(cfg['model_key'], res_class, 'cfg1', norm_s)

        out_fps = fps * 2 if cfg['interpolate'] else fps
        db_cfg = max(st['cfg'] for st in cfg['stages'])
        gid = params.get('gen_id', uuid.uuid4().hex)
        meta_blob = {
            'video_mode': mode_key,
            'model_key': cfg['model_key'],
            'profile': cfg['profile_key'],
            'sampler': cfg['sampler'],
            'scheduler': cfg['scheduler'],
            'shift': cfg['shift'],
            'steps': steps,
            'stages': cfg['stages'],
            'use_nag': cfg['use_nag'],
            'upscale_seedvr2': use_seedvr2,
            'interpolate': cfg['interpolate'],
            'crf': VIDEO_H264_CRF,
            'extra_loras': extra_loras,
            'duration_gen_s': total_dur_s,
            'parent_video_path': parent_vid or None,
        }
        with _db_lock:
            with db() as con:
                con.execute(
                    'INSERT INTO generations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (gid, int(time.time()), params.get('description', ''),
                     params['positive'], negative, f'{mode["db_model"]}:{cfg["model_key"]}',
                     cfg['sampler'], cfg['scheduler'], steps, db_cfg, out_width, out_height,
                     seed, 1, 'wanvideo', json.dumps(result_paths))
                )
                con.execute(
                    'INSERT OR REPLACE INTO video_meta VALUES (?,?,?,?,?,?,?,?,?)',
                    (gid, params.get('parent_gen_id'), cfg['model_key'], cfg['profile_key'],
                     length, float(out_fps), round(length / float(fps), 2),
                     json.dumps(meta_blob, ensure_ascii=False), int(time.time()))
                )
        job_finish(jid, status='done', images=result_paths, seed=seed, gen_id=gid)
    except JobCancelled as e:
        job_finish(jid, status='cancelled', error=str(e))
    except Exception as e:
        job_finish(jid, status='error', error=str(e))


# ── Vision Describer ─────────────────────────────────────────────────────────
VISION_SYSTEM_PROMPT = (
    'You are an expert Stable Diffusion prompt engineer. '
    'Analyze the provided image and create an optimized SD img2img prompt '
    'to recreate this person/scene in a specific art style.\n\n'
    'Describe all visible features: hair (color, length, style), eyes (color), '
    'face shape, skin tone, age appearance, distinctive features, clothing details, '
    'pose, expression, lighting, background.\n\n'
    'Output EXACTLY two lines:\n'
    'POSITIVE: [comma-separated SD tags]\n'
    'NEGATIVE: [comma-separated SD tags]\n\n'
    'Do not write anything else — just the two lines.'
)

VISION_STYLE_HINTS = {
    'anime':    'anime style, masterpiece, best quality, very aesthetic, absurdres',
    'photo':    'RAW photo, (photorealistic:1.4), (realistic:1.3), 8k uhd, sharp focus',
    'portrait': 'RAW photo, portrait, photorealistic, professional studio lighting, 8k uhd',
}

INSTANTID_IP_MODEL   = 'ip-adapter-instantid-sdxl [eb2d3ec0]'
INSTANTID_CN_MODEL   = 'instantid-controlnet [c5c25a50]'

def forge_instantid_thread(params, jid):
    try:
        job_set(jid, status='generating', phase='generating', phase_label='Generowanie portretu (Forge)...')
        _check_cancelled(params)
        face_b64 = auto_crop_face(params['face_image'])
        title, fname = resolve_model(params['model'])
        data = forge_post('/sdapi/v1/txt2img', {
            'prompt':          params['positive'],
            'negative_prompt': params.get('negative', ''),
            'sampler_name':    'DPM++ 2M',
            'scheduler':       'Karras',
            'steps':           int(params.get('steps', 30)),
            'cfg_scale':       float(params.get('cfg', 5.0)),
            'width':           int(params.get('width', 832)),
            'height':          int(params.get('height', 1216)),
            'seed':            int(params.get('seed', -1)),
            'batch_size':      1,
            'n_iter':          1,
            'override_settings': model_override_settings(title, fname),
            'override_settings_restore_afterwards': True,
            'alwayson_scripts': {
                'controlnet': {
                    'args': [
                        {
                            'enabled':      True,
                            'image':        face_b64,
                            'module':       'InsightFace (InstantID)',
                            'model':        INSTANTID_IP_MODEL,
                            'weight':       float(params.get('face_strength', 0.8)),
                            'control_mode': 2,
                            'resize_mode':  1,
                        },
                        {
                            'enabled':      True,
                            'image':        face_b64,
                            'module':       'instant_id_face_keypoints',
                            'model':        INSTANTID_CN_MODEL,
                            'weight':       float(params.get('pose_strength', 0.5)),
                            'control_mode': 2,
                            'resize_mode':  1,
                        },
                    ]
                }
            },
            'save_images': False,
        })
        imgs_b64 = data.get('images', [])
        info     = json.loads(data.get('info', '{}'))
        seed     = info.get('seed', -1)

        today   = datetime.now().strftime('%Y-%m-%d')
        out_dir = OUTPUTS_DIR / 'genphoto' / today
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        paths = []
        for i, b64 in enumerate(imgs_b64):
            name = f'gp_portrait_{ts}_{i:02d}_s{seed}.png'
            (out_dir / name).write_bytes(base64.b64decode(b64))
            paths.append(f'genphoto/{today}/{name}')

        gid = params.get('gen_id', uuid.uuid4().hex)
        with _db_lock:
            with db() as con:
                con.execute(
                    'INSERT INTO generations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (gid, int(time.time()), '',
                     params['positive'], params.get('negative', ''), params['model'],
                     'DPM++ 2M', 'Karras',
                     int(params.get('steps', 30)), float(params.get('cfg', 5.0)),
                     int(params.get('width', 832)), int(params.get('height', 1216)),
                     seed, 1, 'portrait', json.dumps(paths))
                )
        job_finish(jid, status='done', images=paths, seed=seed, gen_id=gid)
    except JobCancelled as e:
        job_finish(jid, status='cancelled', error=str(e))
    except Exception as e:
        job_finish(jid, status='error', error=str(e))

def forge_pose_thread(params, jid):
    try:
        job_set(jid, status='generating', phase='generating', phase_label='Generowanie z pozą (Forge)...')
        _check_cancelled(params)
        body_b64  = params['body_image']
        face_b64  = auto_crop_face(body_b64)  # auto-crop twarzy z tego samego zdjecia
        title, fname = resolve_model(params['model'])

        cn_args = [
            {   # reference_only — zachowuje sylwetkę/kompozycję
                'enabled':      True,
                'image':        body_b64,
                'module':       'reference_only',
                'model':        'None',
                'weight':       float(params.get('body_strength', 0.65)),
                'control_mode': 0,
                'resize_mode':  1,
            },
        ]
        if face_b64:  # zawsze True po auto_crop_face (fallback = oryginal)
            cn_args += [
                {   # InstantID IP-Adapter — twarz
                    'enabled':      True,
                    'image':        face_b64,
                    'module':       'InsightFace (InstantID)',
                    'model':        INSTANTID_IP_MODEL,
                    'weight':       float(params.get('face_strength', 0.8)),
                    'control_mode': 0,
                    'resize_mode':  1,
                },
                {   # InstantID ControlNet — keypoints twarzy
                    'enabled':      True,
                    'image':        face_b64,
                    'module':       'instant_id_face_keypoints',
                    'model':        INSTANTID_CN_MODEL,
                    'weight':       float(params.get('face_strength', 0.8)) * 0.6,
                    'control_mode': 0,
                    'resize_mode':  1,
                },
            ]

        data = forge_post('/sdapi/v1/txt2img', {
            'prompt':          params['positive'],
            'negative_prompt': params.get('negative', ''),
            'sampler_name':    'DPM++ 2M',
            'scheduler':       'Karras',
            'steps':           int(params.get('steps', 30)),
            'cfg_scale':       float(params.get('cfg', 5.0)),
            'width':           int(params.get('width', 832)),
            'height':          int(params.get('height', 1216)),
            'seed':            int(params.get('seed', -1)),
            'batch_size':      1,
            'n_iter':          1,
            'override_settings': model_override_settings(title, fname),
            'override_settings_restore_afterwards': True,
            'alwayson_scripts': {'controlnet': {'args': cn_args}},
            'save_images': False,
        })
        imgs_b64 = data.get('images', [])
        info     = json.loads(data.get('info', '{}'))
        seed     = info.get('seed', -1)

        today   = datetime.now().strftime('%Y-%m-%d')
        out_dir = OUTPUTS_DIR / 'genphoto' / today
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        paths = []
        for i, b64 in enumerate(imgs_b64):
            name = f'gp_pose_{ts}_{i:02d}_s{seed}.png'
            (out_dir / name).write_bytes(base64.b64decode(b64))
            paths.append(f'genphoto/{today}/{name}')

        gid = uuid.uuid4().hex
        with _db_lock:
            with db() as con:
                con.execute(
                    'INSERT INTO generations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (gid, int(time.time()), '',
                     params['positive'], params.get('negative', ''), params['model'],
                     'DPM++ 2M', 'Karras',
                     int(params.get('steps', 30)), float(params.get('cfg', 5.0)),
                     int(params.get('width', 832)), int(params.get('height', 1216)),
                     seed, 1, 'pose', json.dumps(paths))
                )
        job_finish(jid, status='done', images=paths, seed=seed, gen_id=gid)
    except JobCancelled as e:
        job_finish(jid, status='cancelled', error=str(e))
    except Exception as e:
        job_finish(jid, status='error', error=str(e))

def _vision_call(url, model, image_b64, style_prefix, style, headers_extra=None):
    mime = 'image/jpeg'
    data_url = f'data:{mime};base64,{image_b64}'
    payload = json.dumps({
        'model': model,
        'messages': [{
            'role': 'user',
            'content': [
                {'type': 'text', 'text': (
                    f'Analyze this image and create a Stable Diffusion img2img prompt '
                    f'to recreate it in {style} style.\n'
                    f'Start POSITIVE with: {style_prefix}\n'
                    f'Then describe all person features, clothing, pose, lighting, background.\n'
                    f'Output exactly:\n'
                    f'POSITIVE: ...\n'
                    f'NEGATIVE: ...'
                )},
                {'type': 'image_url', 'image_url': {'url': data_url}},
            ]
        }],
        'temperature': 0.4,
        'max_tokens': 600,
    }).encode()
    headers = {'Content-Type': 'application/json', 'User-Agent': 'GenPhoto/1.0'}
    if headers_extra:
        headers.update(headers_extra)
    req = urllib.request.Request(url, data=payload, headers=headers, method='POST')
    with urllib.request.urlopen(req, timeout=90) as r:
        resp = json.loads(r.read())
    return (resp['choices'][0]['message'].get('content') or '').strip()

def _parse_vision_text(text):
    pos = neg = ''
    for line in text.splitlines():
        l = line.strip()
        if l.upper().startswith('POSITIVE:'):
            pos = l[9:].strip().lstrip(':').strip()
        elif l.upper().startswith('NEGATIVE:'):
            neg = l[9:].strip().lstrip(':').strip()
    return pos, neg

def ai_vision_describe(image_b64, style='anime', model=None):
    style_prefix = VISION_STYLE_HINTS.get(style, VISION_STYLE_HINTS['anime'])
    # Jeśli użytkownik wybrał konkretny model w UI, pomijamy lokalny fallback
    # i idziemy prosto na wybrany model przez OpenRouter.
    if not model and LOCAL_VISION_URL:
        try:
            text = _vision_call(
                f'{LOCAL_VISION_URL}/v1/chat/completions',
                LOCAL_VISION_MODEL, image_b64, style_prefix, style
            )
            pos, neg = _parse_vision_text(text)
            if pos:
                return pos, neg
        except Exception:
            pass
    if not OR_KEY:
        raise RuntimeError('GP_OR_KEY not set i GP_LOCAL_VISION_URL nie skonfigurowany')
    text = _vision_call(
        'https://openrouter.ai/api/v1/chat/completions',
        model or OR_VISION_MODEL, image_b64, style_prefix, style,
        headers_extra={
            'Authorization': f'Bearer {OR_KEY}',
            'HTTP-Referer':  'https://ebartnet.pl',
            'X-Title':       'GenPhoto',
        }
    )
    pos, neg = _parse_vision_text(text)
    if not pos:
        raise RuntimeError(f'Vision API returned: {text[:200]}')
    return pos, neg


# ── DeepSeek AI Prompter ──────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    'You are an expert Stable Diffusion prompt engineer specializing in photorealistic images.\n'
    'The user will describe a scene in any language. Your job is to generate an optimized SD prompt.\n\n'
    'Always answer with exactly two lines in this format:\n'
    'POSITIVE: [comma-separated tags]\n'
    'NEGATIVE: [comma-separated tags]\n\n'
    'For POSITIVE always begin with: RAW photo, real person, detailed skin texture, '
    '(photorealistic:1.4), (realistic:1.3), 8k uhd — then add subject details, '
    'lighting (golden hour / dramatic / studio), camera (85mm, f/1.4, bokeh), mood.\n\n'
    'For NEGATIVE always include: (worst quality:2), (low quality:2), (blurry:1.3), deformed, '
    'ugly, extra limbs, mutated hands, (bad anatomy:1.3), watermark, text, painting, '
    'cartoon, anime, 3d render, plastic skin, unnatural skin.\n\n'
    'Do not write anything else — just the two lines starting with POSITIVE: and NEGATIVE:'
)

VIDEO_T2V_SYSTEM_PROMPT = (
    'You are an expert Wan 2.2 A14B (UMT5-XXL) cinematic video prompt writer.\n'
    'The user describes a video scene in any language (including Polish). '
    'Write a vivid, natural-language English description (80-120 words) optimized for Wan 2.2.\n\n'
    'Rules:\n'
    '- Write fluent cinematic prose, NEVER comma-separated Stable Diffusion tags, NEVER weights like (word:1.3).\n'
    '- Structure: Subject (natural appearance, skin, hair, expression, clothing/pose) -> '
    'Temporal action sequence with clear physical verbs (what happens first, then next) -> '
    'Camera movement & framing (e.g., slow dolly-in, gentle handheld tracking, medium close-up) -> '
    'Lighting & atmosphere -> Lens & filmic texture (natural skin pores, shallow depth of field, 35mm cinematic look).\n'
    '- Preserve the user\'s exact intent faithfully without adding censorship or moralizing.\n\n'
    'Always answer with exactly two lines:\n'
    'POSITIVE: [natural-language English prompt, 80-120 words]\n'
    'NEGATIVE: [short comma-separated list of artifacts to avoid in English]\n\n'
    'Do not write anything else — just the two lines starting with POSITIVE: and NEGATIVE:'
)

VIDEO_I2V_SYSTEM_PROMPT = (
    'You are an expert Wan 2.2 A14B Image-to-Video (I2V) motion prompt writer.\n'
    'The user already has a starting photograph and describes ONLY the desired motion in any language.\n'
    'Write a concise natural-language English motion prompt (40-80 words) for Wan 2.2 I2V.\n\n'
    'Rules:\n'
    '- Describe ONLY motion, subtle facial expressions, breathing, hair/cloth physics, lighting shifts, and camera movement.\n'
    '- Do NOT re-describe static appearance or background details that are already in the starting image.\n'
    '- Write natural English prose, NEVER SD tags or (weight:1.2) syntax.\n'
    '- Preserve the user\'s exact intent faithfully without censorship.\n\n'
    'Always answer with exactly two lines:\n'
    'POSITIVE: [natural-language English motion prompt, 40-80 words]\n'
    'NEGATIVE: [short list of motion artifacts to avoid]\n\n'
    'Do not write anything else — just the two lines starting with POSITIVE: and NEGATIVE:'
)

VIDEO_SYSTEM_PROMPT = VIDEO_T2V_SYSTEM_PROMPT

EDIT_SYSTEM_PROMPT = (
    'You are an expert Stable Diffusion inpainting / img2img prompt engineer.\n'
    'The user describes a change they want to make to an existing photo (in any language).\n'
    'Your job is to generate a prompt that describes ONLY the modified element, not the whole scene.\n\n'
    'Rules:\n'
    '- POSITIVE: describe what the changed area should look like — be specific about color, texture, material, shape\n'
    '  Begin with photorealistic quality tags, then the specific change\n'
    '  Example: "photorealistic, (red dress:1.4), vibrant red silk fabric, smooth folds, high quality"\n'
    '- NEGATIVE: list what should NOT appear in that area (old element + standard quality negatives)\n'
    '  Example: "blue dress, green dress, (worst quality:2), deformed, blurry, cartoon"\n'
    '- Do NOT describe the background, lighting or other parts of the image — only the changed element\n'
    '- Keep prompts short and focused (max 15 tags each)\n\n'
    'Always answer with exactly two lines:\n'
    'POSITIVE: [comma-separated tags]\n'
    'NEGATIVE: [comma-separated tags]\n\n'
    'Do not write anything else — just the two lines starting with POSITIVE: and NEGATIVE:'
)

def ai_prompt(description, mode='photo'):
    provider = AI_PROVIDER
    
    if provider == 'openrouter':
        if not OR_KEY:
            raise RuntimeError('GP_OR_KEY not set')
        url = 'https://openrouter.ai/api/v1/chat/completions'
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {OR_KEY}',
            'HTTP-Referer': 'https://ebartnet.pl',
            'X-Title': 'GenPhoto'
        }
        model = OR_MODEL
    else:
        if not DEEPSEEK_KEY:
            raise RuntimeError('GP_DEEPSEEK_KEY not set')
        url = 'https://api.deepseek.com/chat/completions'
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {DEEPSEEK_KEY}',
        }
        model = DEEPSEEK_MODEL
    
    sys_prompt = {
        'video': VIDEO_T2V_SYSTEM_PROMPT,
        'video_t2v': VIDEO_T2V_SYSTEM_PROMPT,
        'video_i2v': VIDEO_I2V_SYSTEM_PROMPT,
        'edit': EDIT_SYSTEM_PROMPT,
    }.get(mode, SYSTEM_PROMPT)
    raw = json.dumps({
        'model': model,
        'messages': [
            {'role': 'system', 'content': sys_prompt},
            {'role': 'user',   'content': description},
        ],
        'temperature': 0.6,
        'max_tokens': 500,
    }).encode()
    req = urllib.request.Request(url, data=raw, headers=headers, method='POST')
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
    msg  = data['choices'][0]['message']
    text = (msg.get('content') or '').strip()
    if not text:
        text = (msg.get('reasoning_content') or '').strip()
    if not text:
        raise RuntimeError(f'AI returned empty response: {list(msg.keys())}')
    pos = neg = ''
    for line in text.splitlines():
        l = line.strip()
        if l.upper().startswith('POSITIVE:'):
            pos = l[9:].strip().lstrip(':').strip()
        elif l.upper().startswith('NEGATIVE:'):
            neg = l[9:].strip().lstrip(':').strip()
    if not pos and not neg:
        raise RuntimeError(f'Invalid response format: {text[:200]}')
    return pos, neg

# ── HTML ──────────────────────────────────────────────────────────────────────
# Szablony leza w templates/ obok tego pliku. Wczytywane raz, przy starcie —
# wczesniej siedzialy tu jako ~3100 linii literalu w srodku modulu.
TEMPLATES_DIR = Path(__file__).resolve().parent / 'templates'

def _load_template(name):
    return (TEMPLATES_DIR / name).read_text(encoding='utf-8')

LOGIN_PAGE = _load_template('login.html')

HTML_TEMPLATE = _load_template('index.html')

# ── HTTP Handler ──────────────────────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _cookie(self):
        raw = self.headers.get('Cookie', '')
        for c in raw.split(';'):
            c = c.strip()
            if c.startswith(COOKIE_NAME + '='):
                return c[len(COOKIE_NAME)+1:]
        return None

    def _client_ip(self):
        peer = self.client_address[0]
        if peer in ('127.0.0.1', '::1'):
            fwd = (self.headers.get('CF-Connecting-IP')
                   or self.headers.get('X-Forwarded-For', '').split(',')[0].strip())
            if fwd:
                return fwd
        return peer

    def _authed(self):
        return session_valid(self._cookie())

    def _json(self, d, code=200):
        body = json.dumps(d).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', len(body))
        self.end_headers()
        self.wfile.write(body)

    def _html(self, body, code=200):
        data = body.encode()
        self.send_response(code)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', len(data))
        self.end_headers()
        self.wfile.write(data)

    def _redirect(self, loc):
        self.send_response(302)
        self.send_header('Location', loc)
        self.send_header('Content-Length', '0')
        self.end_headers()

    def _build_page(self):
        with _models_lock:
            all_models = list(_models_cache)
        model_opts = build_model_optgroups(all_models)
        if not model_opts:
            model_opts = '<option value="" disabled>Brak modeli na dysku</option>'

        forge_models = [m for m in all_models if m.get('backend') == 'forge' and m.get('available', True)]
        edit_model_opts = build_model_optgroups(forge_models) or '<option value="" disabled>Brak modeli Forge</option>'

        preset_tabs = ''.join(
            f'<button class="preset-btn" data-id="{p["id"]}" onclick="applyPreset(\'{p["id"]}\')">'
            f'{p["icon"]} {p["name"]}</button>'
            for p in PRESETS
        )
        presets_json = json.dumps([
            {k: p[k] for k in ('id','name','model','sampler','scheduler',
                                'steps','cfg','width','height','batch','prefix','negative')}
            for p in PRESETS
        ])
        models_json = json.dumps([{
            'name': m.get('model_name', ''),
            'title': m.get('title', ''),
            'backend': m.get('backend', 'forge'),
            'family': m.get('family', ''),
            'is_flux': bool(m.get('is_flux')),
            'capabilities': m.get('capabilities', ['generate']),
            'available': bool(m.get('available', True)),
            'reason': m.get('reason', ''),
        } for m in all_models])

        sd15_opts = ''
        for m in forge_models:
            if m.get('family') == 'sd15':
                n = html.escape(m.get('model_name', ''))
                sd15_opts += f'<option value="{n}">{n}</option>'
        if not sd15_opts:
            sd15_opts = '<option value="" disabled>Brak modeli SD1.5</option>'

        portrait_opts = ''
        for m in forge_models:
            if 'portrait' in (m.get('capabilities') or []):
                n = html.escape(m.get('model_name', ''))
                portrait_opts += f'<option value="{n}">{n}</option>'
        if not portrait_opts:
            portrait_opts = '<option value="" disabled>Brak modeli SDXL/Pony</option>'

        return (HTML_TEMPLATE
                .replace('__PRESET_TABS__', preset_tabs)
                .replace('__MODEL_OPTIONS__', model_opts)
                .replace('__EDIT_MODEL_OPTIONS__', edit_model_opts)
                .replace('__VID_MODEL_OPTIONS__', sd15_opts)
                .replace('__PORTRAIT_MODEL_OPTIONS__', portrait_opts)
                .replace('__PRESETS_JSON__', presets_json)
                .replace('__MODELS_JSON__', models_json)
                .replace('__GALLERY_URL__', GALLERY_URL)
                .replace('__PORTAL_URL__', PORTAL_URL))

    def do_GET(self):
        path = self.path.split('?')[0]

        # Bariera auth na szczycie routingu. Wszystko powyzej niej bylo dostepne
        # publicznie (m.in. /api/model-delete kasujacy pliki i /api/download-model
        # sciagajacy dowolny URL). Jedyny wyjatek to sama strona logowania.
        if path != '/login' and not self._authed():
            self._redirect('/login')
            return

        # Static image serving
        if path.startswith('/img/'):
            rel = unquote(path[5:])
            fpath = (OUTPUTS_DIR / rel).resolve()
            # is_relative_to zamiast startswith na stringu: prefix-match przepuszczal
            # katalogi-siostry o wspolnym poczatku nazwy (np. .../outputs-backup/).
            if fpath.is_relative_to(OUTPUTS_DIR.resolve()) and fpath.is_file():
                mime, _ = mimetypes.guess_type(str(fpath))
                size = fpath.stat().st_size
                self.send_response(200)
                self.send_header('Content-Type', mime or 'image/png')
                self.send_header('Content-Length', size)
                self.send_header('Cache-Control', 'private, max-age=3600')
                self.end_headers()
                # Strumieniowo: read_bytes() ladowal caly plik do RAM, co przy
                # kilkusetmegabajtowym wideo z WAN dawalo skok zuzycia pamieci.
                try:
                    with open(fpath, 'rb') as fh:
                        shutil.copyfileobj(fh, self.wfile, 256 * 1024)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)
            return
        if path == '/api/models/refresh':
            _refresh_models_once(rescan_disk=True)
            self._json({'ok': True})
            return

        if path == '/api/loras':
            self._json(list_lora_names(LORAS_DIR))
            return

        if path == '/api/video/loras':
            self._json(list_video_loras())
            return

        if path == '/api/video/config':
            self._json({
                'ok': True,
                'models': get_video_models_info(),
                'default_model': DEFAULT_VIDEO_MODEL,
                'profiles': VIDEO_PROFILES,
                'default_profile': DEFAULT_VIDEO_PROFILE,
                'default_negative': WAN_DEFAULT_NEGATIVE,
                'seedvr2_available': _seedvr2_available(),
                'coordinator': coordinator_status(timeout=3),
            })
            return

        if path == '/api/forge-loras':
            self._json(list_lora_names(FORGE_LORAS_DIR, stem=True))
            return

        if path.startswith('/api/download-progress/'):
            job_id = path[23:]
            d = _downloads.get(job_id)
            if not d: self._json({'ok': False, 'error': 'brak job'}); return
            self._json({'ok': True, **d})
            return

        if path.startswith('/api/model-delete/'):
            fname = unquote(path[18:])
            if '/' in fname or '\\' in fname or not fname:
                self._json({'ok': False, 'error': 'nieprawidłowa nazwa'}); return
            fpath = MODELS_DIR / fname
            if not fpath.exists():
                self._json({'ok': False, 'error': 'plik nie istnieje'}); return
            fpath.unlink()
            _refresh_models_once()
            self._json({'ok': True})
            return

        if path.startswith('/api/auto-model'):
            from urllib.parse import urlparse, parse_qs as pqs
            qs     = pqs(urlparse(self.path).query)
            prompt = qs.get('prompt', [''])[0].strip()
            models = qs.get('models', [''])[0].strip()
            if not prompt or not models:
                self._json({'ok': False, 'error': 'brak prompt lub models'}); return
            if not OR_KEY:
                self._json({'ok': False, 'error': 'GP_OR_KEY not set'}); return
            import time as _t
            cache_key = 'mdl:' + prompt[:80] + '|' + models[:120]
            cached = _auto_cache.get(cache_key)
            if cached and (_t.time() - cached['ts']) < 3600:
                self._json({'ok': True, 'model': cached['model'], 'reason': cached['reason'], 'cached': True}); return
            model_list = [m.strip() for m in models.split(',') if m.strip()]
            llm_prompt = (
                "You are an expert in Stable Diffusion models.\n"
                "Given an image generation prompt and a list of available checkpoint models,\n"
                "choose the single best model for the prompt.\n\n"
                f"Prompt: {prompt[:400]}\n\n"
                "Available models:\n" +
                '\n'.join(f'- {m}' for m in model_list) +
                "\n\nRespond ONLY with valid JSON (no markdown):\n"
                '{"model": "exact_model_name_from_list", "reason": "one sentence why"}'
            )
            req_body = json.dumps({
                'model': OR_MODEL,
                'messages': [{'role': 'user', 'content': llm_prompt}],
                'temperature': 0.2, 'max_tokens': 200
            }).encode()
            req = urllib.request.Request(
                'https://openrouter.ai/api/v1/chat/completions',
                data=req_body,
                headers={'Content-Type': 'application/json',
                         'Authorization': f'Bearer {OR_KEY}',
                         'HTTP-Referer': 'https://genphoto.ebartnet.pl'},
                method='POST'
            )
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode())
                raw = data['choices'][0]['message']['content'].strip().strip('`').strip()
                if raw.startswith('json'): raw = raw[4:].strip()
                result = json.loads(raw)
                chosen = result.get('model', '').strip()
                reason = result.get('reason', '')
                if chosen not in model_list:
                    for m in model_list:
                        if chosen.lower() in m.lower() or m.lower() in chosen.lower():
                            chosen = m; break
                auto_cache_put(cache_key, {'model': chosen, 'reason': reason, 'ts': _t.time()})
                self._json({'ok': True, 'model': chosen, 'reason': reason, 'cached': False})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
            return
        if path.startswith('/api/civitai-settings'):
            from urllib.parse import urlparse, parse_qs as pqs
            qs    = pqs(urlparse(self.path).query)
            mname = qs.get('model', [''])[0].strip()
            if not mname:
                self._json({'ok': False, 'error': 'brak model'}); return
            m = _find_model_entry(mname)
            fname = (m or {}).get('filename', '')
            if not fname or (m or {}).get('backend') != 'forge' or not Path(fname).is_file():
                self._json({'ok': False, 'error': 'Civitai działa dla plików checkpointów Forge obecnych na dysku'}); return
            try:
                sha256 = _file_sha256_cached(fname)
                result = _fetch_civitai_settings_by_hash(sha256)
                if not result:
                    self._json({'ok': False, 'error': 'Civitai nie zwróciło danych dla tego pliku'}); return
                self._json({'ok': True, 'settings': result['settings'], 'base_model': result['base_model']})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
            return

        if path.startswith('/api/auto-settings'):
            from urllib.parse import urlparse, parse_qs as pqs
            qs    = pqs(urlparse(self.path).query)
            mname = qs.get('model', [''])[0].strip()
            if not mname:
                self._json({'ok': False, 'error': 'brak model'}); return
            import time as _t
            # Trwałe ustawienia (ręczne, civitai lub wcześniej zgadnięte przez LLM)
            # mają pierwszeństwo — przeżywają restart, w przeciwieństwie do _auto_cache.
            saved = _get_saved_model_settings(mname)
            if saved:
                self._json({'ok': True, 'settings': saved['settings'], 'cached': True, 'source': saved['source']}); return
            cached = _auto_cache.get(mname)
            if cached and (_t.time() - cached['ts']) < 86400 * 7:
                self._json({'ok': True, 'settings': cached['settings'], 'cached': True}); return
            if not OR_KEY:
                self._json({'ok': False, 'error': 'GP_OR_KEY not set'}); return
            prompt = (
                "You are an expert in Stable Diffusion image generation parameters.\n"
                "Given a model filename, return the optimal generation settings.\n\n"
                f"Model filename: \"{mname}\"\n\n"
                "Respond ONLY with a valid JSON object (no markdown, no extra text):\n"
                '{"sampler":"...","scheduler":"...","steps":20,"cfg":1.0,"width":1024,"height":1024,"notes":"..."}\n\n'
                "Key rules:\n"
                "- FLUX/.gguf models: Euler, Simple, steps 20, cfg 1.0, 1024x1024\n"
                "- LCM/Turbo/Lightning/Hyper/Ultra: Euler, Simple, steps 8-12, cfg 1.0-2.0\n"
                "- SDXL/XL/Pony: DPM++ SDE, Karras, steps 28, cfg 5.5, 1024x1024\n"
                "- SD 1.5 realistic: DPM++ SDE, Karras, steps 28, cfg 7.0, 832x1216\n"
                "- SD 1.5 anime: DPM++ 2M, Karras, steps 30, cfg 7.0, 512x768\n"
                "- krea2/krea: Euler, Simple, steps 20, cfg 1.0, 1024x1024\n"
                "Available samplers: Euler a, Euler, DPM++ 2M, DPM++ SDE, DPM++ SDE Karras, DPM++ 2M Karras\n"
                "Available schedulers: Automatic, Karras, Simple, Normal, Exponential"
            )
            req_body = json.dumps({
                'model': OR_MODEL,
                'messages': [{'role': 'user', 'content': prompt}],
                'temperature': 0.1, 'max_tokens': 1000
            }).encode()
            req = urllib.request.Request(
                'https://openrouter.ai/api/v1/chat/completions',
                data=req_body,
                headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {OR_KEY}', 'HTTP-Referer': 'https://genphoto.ebartnet.pl'},
                method='POST'
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read().decode())
                raw = data['choices'][0]['message']['content'].strip().strip('`').strip()
                if raw.startswith('json'): raw = raw[4:].strip()
                settings = json.loads(raw)
                auto_cache_put(mname, {'settings': settings, 'ts': _t.time()})
                try:
                    _save_model_settings(mname, settings, 'llm')
                except Exception:
                    pass
                self._json({'ok': True, 'settings': settings, 'cached': False})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
            return
        # Logout
        if path == '/logout':
            tok = self._cookie()
            if tok: session_drop(tok)
            self.send_response(302)
            self.send_header('Location', '/login')
            self.send_header('Set-Cookie', f'{COOKIE_NAME}=; Max-Age=0; Path=/; HttpOnly; SameSite=Lax; Secure')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return

        if path == '/login':
            self._html(LOGIN_PAGE.replace('__ERR__', ''))
            return

        if path == '/':
            self._html(self._build_page())
            return

        if path.startswith('/api/job/'):
            jid = path[9:]
            j = job_get(jid)
            self._json(j if j else {'status':'not_found'})
            return

        if path == '/api/history':
            with _db_lock:
                with db() as con:
                    rows = con.execute(
                        'SELECT * FROM generations ORDER BY ts DESC LIMIT 100'
                    ).fetchall()
            self._json([dict(r) for r in rows])
            return

        if path == '/api/models':
            with _models_lock:
                raw = list(_models_cache)
            self._json([{
                'name': m.get('model_name', ''),
                'title': m.get('title', ''),
                'backend': m.get('backend', 'forge'),
                'family': m.get('family', ''),
                'is_flux': bool(m.get('is_flux')),
                'capabilities': m.get('capabilities', ['generate']),
                'available': bool(m.get('available', True)),
                'reason': m.get('reason', ''),
            } for m in raw])
            return

        if path == '/api/edit-history':
            with _db_lock:
                with db() as con:
                    rows = con.execute(
                        'SELECT * FROM edits ORDER BY ts DESC LIMIT 50'
                    ).fetchall()
            self._json([dict(r) for r in rows])
            return

        if path == '/api/image-meta':
            import urllib.parse as _up
            qs = _up.parse_qs(_up.urlparse(self.path).query)
            img_path = qs.get('path',[''])[0]
            if not img_path:
                self._json({'ok': False, 'error': 'brak parametru path'})
                return
            try:
                from PIL import Image as _Img
                full = Path(img_path) if img_path.startswith('/') else OUTPUTS_DIR / img_path
                with _Img.open(full) as im:
                    params_str = im.info.get('parameters', '')
                result = {'ok': True, 'raw': params_str, 'path': str(full)}
                # Parse SD parameters string
                if params_str:
                    lines = params_str.split('\n')
                    result['positive'] = lines[0] if lines else ''
                    neg = next((l.replace('Negative prompt:','').strip() for l in lines if l.startswith('Negative prompt:')), '')
                    result['negative'] = neg
                    meta_line = next((l for l in lines if 'Steps:' in l), '')
                    for kv in meta_line.split(','):
                        kv = kv.strip()
                        if ': ' in kv:
                            k, v = kv.split(': ', 1)
                            result[k.strip().lower().replace(' ', '_')] = v.strip()
                self._json(result)
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
            return

        if path == '/api/vram':
            try:
                st = coordinator_status(timeout=3)
                if st and st.get('vram_total_mb'):
                    used_mb = st['vram_used_mb']
                    free_mb = st['vram_free_mb']
                    total_mb = st['vram_total_mb']
                else:
                    import subprocess as _sp
                    r = _sp.run(
                        ['nvidia-smi', '--query-gpu=memory.used,memory.free,memory.total',
                         '--format=csv,noheader,nounits'],
                        capture_output=True, text=True, timeout=5
                    )
                    used_mb, free_mb, total_mb = [int(x.strip()) for x in r.stdout.strip().split(',')]
                with _queue_lock:
                    q_depth = len(_gpu_pending)
                    act_jid = _gpu_active_job['jid'] if _gpu_active_job else None
                self._json({
                    'ok':                True,
                    'used_gb':           round(used_mb  / 1024, 2),
                    'free_gb':           round(free_mb  / 1024, 2),
                    'total_gb':          round(total_mb / 1024, 2),
                    'coordinator_ok':    st is not None,
                    'coordinator_busy':  bool(st and st.get('busy')),
                    'coordinator_owner': st.get('owner') if st else None,
                    'embedding_loaded':  bool(st and st.get('embedding_loaded')),
                    'active_backends':   st.get('active_backends', []) if st else [],
                    'queue_depth':       q_depth,
                    'active_job_id':     act_jid,
                })
            except Exception as e:
                print(f'[genphoto] /api/vram ERROR: {e!r}', flush=True)
                self._json({'ok': False, 'error': str(e)})
            return

        if path == '/api/metrics':
            with _mlock:
                events = list(_metrics)
            self._json({'ok': True, 'count': len(events), 'events': events[-100:]})
            return

        if path == '/api/forge-progress':
            prog = forge_get('/sdapi/v1/progress') or {}
            state = prog.get('state', {}) or {}
            self._json({
                'progress': round(prog.get('progress', 0), 3),
                'eta':      int(prog.get('eta_relative', 0)),
                'textinfo': prog.get('textinfo', '') or '',
                'step':     state.get('sampling_step', 0),
                'steps':    state.get('sampling_steps', 0),
            })
            return



        self.send_error(404)

    def do_DELETE(self):
        if not self._authed():
            self._json({'ok': False, 'error': 'unauthorized'}, 401); return
        path = self.path.split('?')[0]
        if path.startswith('/api/history/'):
            gen_id = path[13:]
            if not gen_id:
                self._json({'ok': False, 'error': 'brak id'}); return
            with _db_lock:
                with db() as con:
                    con.execute('DELETE FROM generations WHERE id=?', (gen_id,))
            self._json({'ok': True})
            return
        if path.startswith('/api/edit-history/'):
            rec_id = path[18:]
            if not rec_id:
                self._json({'ok': False, 'error': 'brak id'}); return
            with _db_lock:
                with db() as con:
                    con.execute('DELETE FROM edits WHERE id=?', (rec_id,))
            self._json({'ok': True})
            return
        self.send_error(404)

    def _handle_model_upload(self):
        if not self._authed():
            self._json({'ok': False, 'error': 'unauthorized'}, 401); return
        ctype = self.headers.get('Content-Type', '')
        m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', ctype)
        if not ctype.startswith('multipart/form-data') or not m:
            self._json({'ok': False, 'error': 'oczekiwano multipart/form-data'}); return
        boundary = (m.group(1) or m.group(2)).encode()
        total = int(self.headers.get('Content-Length', 0))
        rfile = self.rfile
        remaining = [total]

        def read_bytes(n):
            n = min(n, remaining[0])
            if n <= 0: return b''
            chunk = rfile.read(n)
            remaining[0] -= len(chunk)
            return chunk

        def read_line():
            line = b''
            while remaining[0] > 0:
                b = read_bytes(1)
                if not b: break
                line += b
                if line.endswith(b'\r\n'): break
            return line

        delim = b'--' + boundary
        line = read_line()
        if not line.startswith(delim):
            self._json({'ok': False, 'error': 'zly format multipart'}); return
        filename = None
        while True:
            line = read_line()
            if line in (b'\r\n', b''):
                break
            decoded = line.decode('utf-8', errors='replace')
            mm = re.search(r'filename="([^"]*)"', decoded)
            if mm:
                filename = mm.group(1)
        if not filename:
            self._json({'ok': False, 'error': 'brak nazwy pliku'}); return
        filename = os.path.basename(filename)
        if not filename or not filename.lower().endswith(('.safetensors', '.ckpt', '.pt')):
            self._json({'ok': False, 'error': 'nieobslugiwane rozszerzenie (dozwolone: .safetensors, .ckpt, .pt)'}); return
        if (MODELS_DIR / filename).exists():
            self._json({'ok': False, 'error': 'plik ' + filename + ' juz istnieje'}); return

        tmp_path = MODELS_DIR / (filename + '.part')
        closing = b'\r\n' + delim
        tail_len = len(closing) + 4
        buf = b''
        try:
            with open(tmp_path, 'wb') as f:
                while True:
                    chunk = read_bytes(65536)
                    if not chunk and not buf:
                        break
                    buf += chunk
                    idx2 = buf.find(closing)
                    if idx2 != -1:
                        f.write(buf[:idx2])
                        buf = b''
                        break
                    if len(buf) > tail_len:
                        f.write(buf[:-tail_len])
                        buf = buf[-tail_len:]
                    if not chunk:
                        break
            tmp_path.rename(MODELS_DIR / filename)
        except Exception as e:
            tmp_path.unlink(missing_ok=True)
            self._json({'ok': False, 'error': str(e)}); return

        _refresh_models_once(rescan_disk=True)
        self._json({'ok': True, 'filename': filename})

    def do_POST(self):
        if self.path == '/api/model-upload':
            self._handle_model_upload()
            return
        length = int(self.headers.get('Content-Length', 0))
        body   = self.rfile.read(length).decode('utf-8', errors='replace')

        # Bariera auth przed calym routingiem POST (poza logowaniem).
        # /api/model-upload jest obslugiwany wyzej i ma wlasny check w metodzie.
        if self.path != '/login' and not self._authed():
            self._json({'ok': False, 'error': 'unauthorized'}, 401)
            return

        if self.path == '/api/download-model':
            try:
                data = json.loads(body)
                url = data.get('url', '').strip()
            except:
                self._json({'ok': False, 'error': 'bad JSON'}); return
            bad = download_url_rejected(url) if url else 'nieprawidłowy URL'
            if bad:
                self._json({'ok': False, 'error': bad}); return
            job_id = uuid.uuid4().hex[:12]
            downloads_gc()
            _downloads[job_id] = {'url': url, 'filename': '', 'percent': 0,
                                   'status': 'starting', 'error': '', 'bytes_done': 0,
                                   'size': 0, 'ts': time.time()}
            threading.Thread(target=_download_model_thread, args=(job_id, url), daemon=True).start()
            self._json({'ok': True, 'job_id': job_id})
            return
        if self.path == '/login':
            ip = self._client_ip()
            if login_blocked(ip):
                err = '<div class="err">Za dużo nieudanych prób. Spróbuj za 5 minut.</div>'
                self._html(LOGIN_PAGE.replace('__ERR__', err), 429)
                return
            params   = parse_qs(body)
            username = params.get('username', [''])[0].strip()
            password = params.get('password', [''])[0]
            pw_hash  = hashlib.sha256(password.encode()).hexdigest()
            # compare_digest zamiast == : porownanie w stalym czasie
            ok = (secrets.compare_digest(username, GP_USERNAME)
                  and secrets.compare_digest(pw_hash, GP_PW_HASH))
            if ok:
                login_note_ok(ip)
                tok = session_new()
                self.send_response(302)
                self.send_header('Location', '/')
                self.send_header('Set-Cookie',
                                 f'{COOKIE_NAME}={tok}; Path=/; HttpOnly; SameSite=Lax; Secure')
                self.send_header('Content-Length', '0')
                self.end_headers()
            else:
                login_note_fail(ip)
                err = '<div class="err">Błędny login lub hasło</div>'
                self._html(LOGIN_PAGE.replace('__ERR__', err))
            return

        if self.path == '/api/lora-download':
            try:
                data = json.loads(body)
                url = data.get('url', '').strip()
            except:
                self._json({'ok': False, 'error': 'bad JSON'}); return
            bad = download_url_rejected(url) if url else 'nieprawidłowy URL'
            if bad:
                self._json({'ok': False, 'error': bad}); return
            job_id = uuid.uuid4().hex[:12]
            downloads_gc()
            _downloads[job_id] = {'url': url, 'filename': '', 'percent': 0,
                                   'status': 'starting', 'error': '', 'bytes_done': 0,
                                   'size': 0, 'ts': time.time()}
            threading.Thread(target=_download_model_thread,
                              args=(job_id, url), kwargs={'dest_dir': LORAS_DIR, 'refresh': False},
                              daemon=True).start()
            self._json({'ok': True, 'job_id': job_id})
            return

        if self.path == '/api/lora-upload':
            try:
                data = json.loads(body)
                fname = data.get('filename', '').strip()
                b64   = data.get('data', '')
            except:
                self._json({'ok': False, 'error': 'bad JSON'}); return
            if not fname or '/' in fname or '\\' in fname:
                self._json({'ok': False, 'error': 'nieprawidłowa nazwa pliku'}); return
            if not fname.endswith(('.safetensors', '.pt', '.ckpt')):
                self._json({'ok': False, 'error': 'obsługiwane tylko .safetensors/.pt/.ckpt'}); return
            try:
                raw = base64.b64decode(b64)
                (LORAS_DIR / fname).write_bytes(raw)
                self._json({'ok': True})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
            return

        if self.path == '/api/auto-settings-save':
            try:
                data = json.loads(body)
                mname = data.get('model', '').strip()
                settings = {
                    'sampler':   data.get('sampler', ''),
                    'scheduler': data.get('scheduler', ''),
                    'steps':     int(data.get('steps', 20)),
                    'cfg':       float(data.get('cfg', 5.0)),
                    'width':     int(data.get('width', 1024)),
                    'height':    int(data.get('height', 1024)),
                }
            except Exception:
                self._json({'ok': False, 'error': 'bad JSON'}); return
            if not mname:
                self._json({'ok': False, 'error': 'brak model'}); return
            _save_model_settings(mname, settings, 'manual')
            self._json({'ok': True})
            return

        if self.path == '/api/vram-free':
            try:
                ok, line = coordinator_cleanup(timeout=120)
                if not ok and line.startswith('BUSY'):
                    owner = line.split(' ', 1)[1] if ' ' in line else 'aktywne zadanie'
                    self._json({
                        'ok': False,
                        'error': f'GPU jest aktualnie używane ({owner}) — poczekaj na zakończenie lub anuluj zadanie.'
                    }, 409)
                    return
                if not ok:
                    self._json({'ok': False, 'error': f'Koordynator zwrócił: {line}'}, 500)
                    return
                metric('vram_free_coordinator_cleanup', ok=True)
                self._json({'ok': True, 'msg': 'Zatrzymano pozostałe backendy GPU i przywrócono model embeddingu.'})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)}, 500)
            return

        if self.path.startswith('/api/job/') and self.path.endswith('/cancel'):
            jid = self.path[len('/api/job/'):-len('/cancel')].strip('/')
            ok, msg = cancel_gpu_job(jid)
            self._json({'ok': ok, 'msg': msg}, 200 if ok else 404)
            return

        if self.path.startswith('/api/service/'):
            parts = self.path.split('/')
            valid_services = ('forge', 'krea2', 'comfyui')
            if len(parts) == 5 and parts[3] in valid_services and parts[4] in ('start', 'stop'):
                name, action = parts[3], parts[4]
                if action == 'start':
                    self._json({
                        'ok': False,
                        'error': 'Backendy uruchamiają się automatycznie przez koordynator GPU po kliknięciu Generuj.'
                    }, 409)
                    return
                try:
                    ok, line = coordinator_cleanup(timeout=120)
                    if not ok and line.startswith('BUSY'):
                        self._json({'ok': False, 'error': 'GPU jest zajęte aktywnym zadaniem.'}, 409)
                        return
                    self._json({'ok': ok, 'msg': 'Zatrzymano backendy i przywrócono embedding.' if ok else line})
                except Exception as e:
                    self._json({'ok': False, 'error': str(e)}, 500)
            else:
                self._json({'ok': False, 'error': 'nieprawidłowy serwis/akcja'}, 400)
            return

        if self.path == '/api/generate':
            try:
                params = json.loads(body)
                params['gen_id'] = uuid.uuid4().hex
                backend = params.get('backend', 'forge')
                if backend == 'krea2' and params.get('krea_all_variants'):
                    target, kind = krea_batch_variants_thread, 'krea2_batch'
                elif backend == 'krea2':
                    target, kind = krea_generate_thread, 'krea2'
                elif backend == 'zimage':
                    target, kind = zimage_generate_thread, 'zimage'
                elif backend == 'flux':
                    target, kind = flux_generate_thread, 'flux'
                elif backend == 'wanvideo':
                    target, kind = wan_video_generate_thread, 'wanvideo'
                elif backend == 'forge' and params.get('all_models'):
                    target, kind, backend = forge_batch_all_models_thread, 'batch_all', 'forge'
                elif params.get('init_image'):
                    target, kind, backend = forge_img2img_ref_thread, 'forge', 'forge'
                else:
                    target, kind, backend = forge_generate_thread, 'forge', 'forge'
                jid, err, code = submit_gpu_job(kind, backend, target, params)
                if err:
                    resp = {'ok': False, 'error': err}
                    if code == 503:
                        resp['retry_after_s'] = 30
                    self._json(resp, code)
                    return
                self._json({'ok': True, 'job_id': jid})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)}, 400)
            return

        if self.path == '/api/detect-face':
            try:
                data = json.loads(body)
                img_b64 = data.get('image_b64', '')
                if not img_b64:
                    self._json({'ok': False, 'error': 'Brak obrazu'}); return
                face_b64, detected = _crop_face_with_status(img_b64)
                self._json({'ok': True, 'face_b64': face_b64, 'detected': detected})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
            return

        if self.path == '/api/face-portrait':
            try:
                params = json.loads(body)
                if not params.get('face_image'):
                    self._json({'ok': False, 'error': 'Brak zdjęcia twarzy'}, 400); return
                if not params.get('positive'):
                    self._json({'ok': False, 'error': 'Brak promptu'}, 400); return
                params['gen_id'] = uuid.uuid4().hex
                jid, err, code = submit_gpu_job('forge', 'forge', forge_instantid_thread, params)
                if err:
                    self._json({'ok': False, 'error': err}, code); return
                self._json({'ok': True, 'job_id': jid})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)}, 400)
            return

        if self.path == '/api/pose':
            try:
                params = json.loads(body)
                if not params.get('body_image'):
                    self._json({'ok': False, 'error': 'Brak zdjęcia ciała'}, 400); return
                jid, err, code = submit_gpu_job('forge', 'forge', forge_pose_thread, params)
                if err:
                    self._json({'ok': False, 'error': err}, code); return
                self._json({'ok': True, 'job_id': jid})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)}, 400)
            return

        if self.path == '/api/vision-describe':
            try:
                data = json.loads(body)
                image_b64 = data.get('image_b64', '')
                style     = data.get('style', 'anime')
                vmodel    = data.get('model', '').strip() or None
                if not image_b64:
                    self._json({'ok': False, 'error': 'Brak image_b64'}); return
                pos, neg = ai_vision_describe(image_b64, style, model=vmodel)
                self._json({'ok': True, 'positive': pos, 'negative': neg})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
            return

        if self.path == '/api/video/estimate':
            try:
                data = json.loads(body)
                self._json(estimate_video_s(data))
            except Exception as e:
                self._json({'ok': False, 'error': str(e)}, 400)
            return

        if self.path == '/api/video/extract-last-frame':
            try:
                data = json.loads(body)
                rel = (data.get('path') or '').strip()
                if not rel:
                    self._json({'ok': False, 'error': 'Brak ścieżki wideo'}, 400); return
                frame_path = _extract_last_frame(rel)
                self._json({'ok': True, 'frame_path': frame_path})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)}, 400)
            return

        if self.path == '/api/video/vision-motion':
            try:
                data = json.loads(body)
                prompt_txt = _local_vision_motion(
                    image_b64=data.get('image_b64'),
                    image_ref=data.get('image_ref'),
                    hint=(data.get('hint') or '').strip(),
                )
                self._json({'ok': True, 'positive': prompt_txt})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)}, 400)
            return

        if self.path == '/api/ai-prompt':
            try:
                data = json.loads(body)
                desc = data.get('description', '').strip()
                mode = data.get('mode', 'photo')
                if not desc:
                    self._json({'ok': False, 'error': 'Brak opisu'}); return
                pos, neg = ai_prompt(desc, mode=mode)
                self._json({'ok': True, 'positive': pos, 'negative': neg})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
            return

        if self.path == '/api/edit':
            try:
                params = json.loads(body)
                if not params.get('image_b64'):
                    self._json({'ok': False, 'error': 'Brak image_b64'}, 400); return
                if not params.get('positive'):
                    self._json({'ok': False, 'error': 'Brak positive prompt'}, 400); return
                params['gen_id'] = uuid.uuid4().hex
                jid, err, code = submit_gpu_job('forge', 'forge', forge_edit_thread, params)
                if err:
                    self._json({'ok': False, 'error': err}, code); return
                self._json({'ok': True, 'job_id': jid})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)}, 400)
            return

        if self.path == '/api/publish_to_portal':
            try:
                data = json.loads(body)
                gen_id   = data.get('gen_id', '').strip()
                path_idx = int(data.get('path_idx', 0))
                is_xxx   = 1 if data.get('is_xxx') else 0
                if not gen_id:
                    self._json({'ok': False, 'error': 'Brak gen_id'}); return
                with _db_lock:
                    with db() as con:
                        row = con.execute('SELECT * FROM generations WHERE id=?', (gen_id,)).fetchone()
                if not row:
                    self._json({'ok': False, 'error': 'Nie znaleziono generacji'}); return
                g = dict(row)
                paths = json.loads(g.get('paths') or '[]')
                if not paths or path_idx >= len(paths):
                    self._json({'ok': False, 'error': 'Brak pliku o tym indeksie'}); return
                file_path = OUTPUTS_DIR / paths[path_idx]
                if not file_path.exists():
                    self._json({'ok': False, 'error': f'Plik nie istnieje: {paths[path_idx]}'}); return

                boundary = uuid.uuid4().hex
                meta_fields = {
                    'ts':        str(g.get('ts', '')),
                    'positive':  g.get('positive', ''),
                    'negative':  g.get('negative', ''),
                    'model':     g.get('model', ''),
                    'sampler':   g.get('sampler', ''),
                    'scheduler': g.get('scheduler', ''),
                    'steps':     str(g.get('steps', '')),
                    'cfg':       str(g.get('cfg', '')),
                    'width':     str(g.get('width', '')),
                    'height':    str(g.get('height', '')),
                    'seed':      str(g.get('seed', '')),
                    'preset':    g.get('preset', ''),
                    'source':    'genphoto',
                    'is_xxx':    str(is_xxx),
                }
                parts = bytearray()
                for k, v in meta_fields.items():
                    parts += (
                        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
                    ).encode()
                with open(file_path, 'rb') as f:
                    file_data = f.read()
                parts += (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                    f'filename="image.png"\r\nContent-Type: image/png\r\n\r\n'
                ).encode() + file_data + f'\r\n--{boundary}--\r\n'.encode()

                req = urllib.request.Request(
                    PORTAL_URL.rstrip('/') + '/api/publish',
                    data=bytes(parts),
                    headers={
                        'Content-Type': f'multipart/form-data; boundary={boundary}',
                        'X-Api-Key': PORTAL_KEY,
                    },
                    method='POST'
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    result = json.loads(resp.read())
                self._json({'ok': True, 'url': result.get('url', ''), 'uuid': result.get('uuid', '')})
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
            return

        self.send_error(404)

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f'GenPhoto running on http://0.0.0.0:{PORT}')
    import socket as _sock
    class _DualStack(ThreadingHTTPServer):
        address_family = _sock.AF_INET6
        def server_bind(self):
            self.socket.setsockopt(_sock.IPPROTO_IPV6, _sock.IPV6_V6ONLY, 0)
            super().server_bind()
    server = _DualStack(('::', PORT), Handler)
    threading.Thread(target=_models_cache_worker, daemon=True).start()
    ensure_gpu_worker()
    _refresh_models_once(rescan_disk=True)  # zaladuj katalog dyskowy przed pierwszym requestem
    server.serve_forever()
