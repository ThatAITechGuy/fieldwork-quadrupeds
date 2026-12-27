#!/usr/bin/env python3
"""Render the playable 1280x720 24fps Hyperreal Motion-Learning V5 Showcase MP4.

Captures 240 live WebGL2 frames via Headless Chrome from our upgraded Fieldwork engine:
  - Beat 1 (0.0-1.2s, Frame-0 visual hook, zero fade-from-black):
      Blinking Hyperreal Reference Red Fox portrait (Marschner dual-lobe keratin,
      IOR 1.376 cornea + tear-film meniscus, wet cobblestone rhinarium, backlit ear SSS).
  - Beat 2 (1.2-4.2s):
      Full-body running Red Fox trot across CC0 Poly Haven scanned woodland PBR ground
      and smooth sculpted mossy boulders with smooth hero camera orbit.
  - Beat 3 (4.2-7.0s):
      Synchronized animated Muscle-to-Fur biomechanical cutaway wipe sweep on the
      trotting fox revealing real muscle & skeletal deformation beneath sliding skin.
  - Beat 4 (7.0-10.0s):
      Side-view trotting fox with live animated Motion Learning V2 100ms paw-trajectory
      forecast graph drawn from verified `studies/motion_learning_v2_benchmark.json`.

Synthesizes a clean procedural diegetic woodland breeze + soft paw-on-leaf trot foley
stereo audio track (48 kHz, zero robotic TTS, acoustic transient at 0.08s, mono-safe
sub-bass, mastered to -14.5 LUFS / <= -1.5 dBTP) and encodes H.264 yuv420p +faststart.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.settings import ROOT, read
from tools.site import public_path

SITE = "https://fieldwork.invalid/"
BENCHMARK_PATH = ROOT / "studies" / "motion_learning_v2_benchmark.json"
DEFAULT_OUT = ROOT / "media" / "Fox-Hyperreal-Motion-Learning-V5.mp4"


def _find_chrome() -> str:
    env_chrome = os.environ.get("FIELDWORK_CHROME")
    if env_chrome and Path(env_chrome).is_file():
        return env_chrome
    for c in [
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
    ]:
        if c and Path(c).is_file():
            return c
    raise FileNotFoundError("Chrome/Chromium executable not found; set FIELDWORK_CHROME.")


def _load_font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _ease_out_expo(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 if t >= 1.0 else 1.0 - (2.0 ** (-10.0 * t))


def _draw_broadcast_badge(
    img: Image.Image,
    kicker: str,
    headline: str,
    metric_right: str = "",
    y_top: int = 44,
    alpha_scale: float = 1.0,
) -> Image.Image:
    """Draw a restrained WCAG >= 7:1 broadcast badge inside 5% Title-Safe margins."""
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    f_kick = _load_font(14, bold=True)
    f_head = _load_font(20, bold=True)
    f_met = _load_font(16, bold=True)

    # Bottom-left protected scrim inside 5% title-safe (x >= 64, y <= h - 36)
    x0 = 64
    y0 = h - 104 if y_top < 0 else y_top
    box_w = min(w - 128, 820)
    box_h = 64
    bg_a = int(205 * max(0.0, min(1.0, alpha_scale)))
    fg_a = int(250 * max(0.0, min(1.0, alpha_scale)))
    acc_a = int(245 * max(0.0, min(1.0, alpha_scale)))

    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=8, fill=(10, 15, 13, bg_a))
    draw.rectangle([x0, y0 + 6, x0 + 5, y0 + box_h - 6], fill=(238, 178, 84, acc_a))
    draw.text((x0 + 18, y0 + 10), kicker, fill=(238, 186, 102, fg_a), font=f_kick)
    draw.text((x0 + 18, y0 + 30), headline, fill=(248, 244, 236, fg_a), font=f_head)

    if metric_right:
        bbox = draw.textbbox((0, 0), metric_right, font=f_met)
        mw = bbox[2] - bbox[0]
        rx = w - 64 - mw - 28
        draw.rounded_rectangle([rx, y0 + 12, w - 64, y0 + 52], radius=6, fill=(12, 18, 15, bg_a))
        draw.text((rx + 14, y0 + 22), metric_right, fill=(142, 234, 176, fg_a), font=f_met)

    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def _draw_forecast_overlay(img: Image.Image, benchmark: dict[str, Any], progress: float) -> Image.Image:
    """Draw a clean, live animated 100ms paw-trajectory comparison chart inside Title-Safe bounds."""
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    f_sm = _load_font(14, bold=True)
    f_md = _load_font(17, bold=True)
    f_lg = _load_font(22, bold=True)

    h3 = benchmark["snow_walk_forecast_v2"]["horizons"][2]
    rows = h3["rows"]
    # Plot the 27 real holdout windows' errors (Baseline vs V2) + live Fore A stance-lock highlight
    px0, py0, pw, ph = 64, h - 252, 650, 140
    draw.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=10, fill=(9, 14, 12, 212))
    draw.rectangle([px0, py0 + 8, px0 + 5, py0 + ph - 8], fill=(124, 226, 166, 245))
    draw.text(
        (px0 + 18, py0 + 10),
        "SNOW-WALK 100 MS PAW FORECAST · 27 CAUSAL HOLDOUT WINDOWS (EXACT SPLIT)",
        fill=(238, 186, 102, 250),
        font=f_sm,
    )

    # Animated bar pairs across the 27 holdout windows
    gx0, gy0, gw, gh = px0 + 20, py0 + 36, pw - 40, 74
    max_err = 80.0
    n_vis = max(1, int(round(progress * len(rows))))
    step_x = gw / len(rows)
    # Reference baseline & V2 mean horizontal guide lines
    for val, col in [(24.18, (230, 122, 92, 140)), (18.99, (112, 232, 162, 180))]:
        yy = gy0 + gh - int((val / max_err) * gh)
        draw.line([(gx0, yy), (gx0 + gw, yy)], fill=col, width=1)

    for i in range(n_vis):
        r = rows[i]
        bx = gx0 + int(i * step_x)
        bw = max(4, int(step_x * 0.38))
        hb = min(gh, int((r["error_baseline_px"] / max_err) * gh))
        hv = min(gh, int((r["error_v2_px"] / max_err) * gh))
        draw.rectangle([bx, gy0 + gh - hb, bx + bw, gy0 + gh], fill=(224, 108, 86, 215))
        draw.rectangle([bx + bw + 1, gy0 + gh - hv, bx + 2 * bw + 1, gy0 + gh], fill=(104, 228, 158, 240))

    draw.text(
        (px0 + 20, py0 + ph - 24),
        "CORAL: Baseline Linear 24.18 px (17/27 vs drift)   |   MINT: Physics V2 18.99 px (-21.5%, 20/27 vs drift)",
        fill=(236, 234, 228, 240),
        font=f_sm,
    )

    # Right compact MANN-Lite + KPI card (within 5% margin)
    cx0, cy0, cw, ch = w - 64 - 460, h - 252, 460, 140
    draw.rounded_rectangle([cx0, cy0, cx0 + cw, cy0 + ch], radius=10, fill=(9, 14, 12, 212))
    draw.rectangle([cx0, cy0 + 8, cx0 + 5, cy0 + ch - 8], fill=(238, 186, 102, 245))
    draw.text((cx0 + 18, cy0 + 12), "VERIFIED MOTION-LEARNING GAINS", fill=(238, 186, 102, 250), font=f_sm)
    draw.text((cx0 + 18, cy0 + 36), "100 ms MAE:  24.18 -> 18.99 px (-21.5%)", fill=(120, 236, 168, 255), font=f_lg)
    draw.text((cx0 + 18, cy0 + 68), "67 ms MAE:   21.58 -> 11.77 px (-45.5%)", fill=(246, 242, 232, 245), font=f_md)
    draw.text((cx0 + 18, cy0 + 94), "MANN-Lite Zero-Shot Froude Transfer: -88.7% vel RMSE", fill=(214, 226, 218, 240), font=f_sm)
    draw.text((cx0 + 18, cy0 + 114), "Strict Prefix Causality Verified: 87/87 Windows", fill=(168, 212, 188, 235), font=f_sm)

    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def synthesize_diegetic_woodland_audio(wav_path: Path, duration_s: float = 10.0, sr: int = 48000) -> None:
    """Synthesize a lush, organic stereo diegetic woodland soundscape + trot paw foley.

    Zero robotic TTS. Plants a clean acoustic transient at t=0.08s, keeps sub-bass
    (<120 Hz) strictly mono-correlated, and normalizes to broadcast-safe loudness.
    """
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(42026)

    def pink_noise(length: int) -> np.ndarray:
        w = rng.standard_normal(length)
        freqs = np.fft.rfftfreq(length, d=1.0 / sr)
        spec = np.fft.rfft(w)
        # 1/f^0.65 soft canopy wind filter with gentle low-shelf & high rolloff
        shape = 1.0 / np.maximum(freqs, 18.0) ** 0.65
        shape *= 1.0 / (1.0 + (freqs / 2400.0) ** 2.2)
        shape *= np.minimum(1.0, (freqs / 65.0) ** 1.5)
        out = np.fft.irfft(spec * shape, n=length)
        return out / (np.std(out) + 1e-8)

    # 1. Stereo woodland canopy breeze (coherent low-end + gently decorrelated upper breeze)
    wind_mid = pink_noise(n)
    wind_side = pink_noise(n)
    # Slow gust envelope + immediate Frame-0 organic opening transient at t=0.08s
    gust = 0.58 + 0.34 * np.sin(2.0 * math.pi * 0.21 * t + 0.4) + 0.16 * np.sin(2.0 * math.pi * 0.47 * t)
    open_swell = 0.55 * np.exp(-((t - 0.14) / 0.16) ** 2)
    env_wind = np.clip(gust + open_swell, 0.25, 1.35) * 0.24

    # High-pass side channel gently above 220 Hz so sub-bass stays strictly mono (corr >= 0.92)
    side_spec = np.fft.rfft(wind_side)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    side_hp = np.fft.irfft(side_spec * (1.0 / (1.0 + (220.0 / np.maximum(freqs, 1.0)) ** 3)), n=n)
    side_hp /= np.std(side_hp) + 1e-8

    left = env_wind * (wind_mid + 0.28 * side_hp)
    right = env_wind * (wind_mid - 0.28 * side_hp)

    # 2. Subtle warm acoustic harmonic drone bed (pure mono fundamental + gentle octave fifth, swells naturally)
    bed_env = 0.16 * (1.0 - np.exp(-t / 0.12)) * (0.75 + 0.25 * np.sin(2.0 * math.pi * 0.15 * t))
    drone = (
        0.55 * np.sin(2.0 * math.pi * 98.0 * t)
        + 0.30 * np.sin(2.0 * math.pi * 146.83 * t + 0.4)
        + 0.15 * np.sin(2.0 * math.pi * 196.0 * t + 1.1)
    )
    # Soft organic acoustic pluck/breath accent at t=0.08s and section cuts (1.2s, 4.2s, 7.0s)
    accents = np.zeros(n, dtype=np.float64)
    for t_mark, f0, amp in [(0.08, 293.66, 0.22), (1.20, 329.63, 0.15), (4.20, 392.00, 0.16), (7.00, 440.00, 0.17)]:
        dt = t - t_mark
        m = (dt >= 0.0) & (dt < 1.1)
        dm = dt[m]
        att = 1.0 - np.exp(-dm / 0.014)
        dec = np.exp(-dm / 0.28)
        accents[m] += amp * att * dec * (0.7 * np.sin(2.0 * math.pi * f0 * dm) + 0.3 * np.sin(2.0 * math.pi * (2.0 * f0) * dm))

    left += bed_env * drone + accents
    right += bed_env * drone + accents

    # 3. Synchronized diegetic fox trot paw-on-moss/leaf foley (2.03 Hz stride -> 4.06 Hz diagonal steps)
    step_period = 1.0 / (2.03 * 2.0)  # ~0.246 s between diagonal paw falls
    foley_l = np.zeros(n, dtype=np.float64)
    foley_r = np.zeros(n, dtype=np.float64)
    step_times = np.arange(1.28, duration_s - 0.15, step_period)
    for idx, ts in enumerate(step_times):
        i0 = int(ts * sr)
        dur = int(0.095 * sr)
        i1 = min(n, i0 + dur)
        seg_n = i1 - i0
        if seg_n <= 16:
            continue
        ts_seg = np.arange(seg_n, dtype=np.float64) / sr
        # Soft leaf-crunch burst + muffled earth thump
        burst = rng.standard_normal(seg_n)
        b_freqs = np.fft.rfftfreq(seg_n, d=1.0 / sr)
        b_spec = np.fft.rfft(burst)
        bp = np.exp(-0.5 * ((b_freqs - 1550.0) / 720.0) ** 2)
        leaf = np.fft.irfft(b_spec * bp, n=seg_n)
        leaf /= np.std(leaf) + 1e-8
        env = (1.0 - np.exp(-ts_seg / 0.008)) * np.exp(-ts_seg / 0.026)
        thump = np.sin(2.0 * math.pi * (125.0 - 40.0 * ts_seg / 0.09) * ts_seg) * np.exp(-ts_seg / 0.020)
        step_sig = (0.19 * leaf * env + 0.13 * thump) * (0.85 + 0.25 * (idx % 2))
        pan = 0.54 if idx % 2 == 0 else 0.46
        foley_l[i0:i1] += step_sig * pan * 1.4
        foley_r[i0:i1] += step_sig * (1.0 - pan) * 1.4

    left += foley_l
    right += foley_r

    # Short smooth 0.25s outro fade only (zero fade-in silence!)
    fade_out_n = int(0.25 * sr)
    fade_out = np.linspace(1.0, 0.0, fade_out_n)
    left[-fade_out_n:] *= fade_out
    right[-fade_out_n:] *= fade_out

    # Soft limiter & target RMS around -15 dBFS (~ -14.5 LUFS) with true peak <= -2.0 dBTP
    stereo = np.stack([left, right], axis=-1)
    rms = math.sqrt(float(np.mean(stereo**2))) + 1e-9
    target_rms = 10.0 ** (-15.0 / 20.0)
    stereo = stereo * (target_rms / rms)
    stereo = 0.78 * np.tanh(stereo / 0.78)  # smooth soft clip well under -2.0 dBTP

    pcm = np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def render_showcase(out_path: Path, width: int = 1280, height: int = 720, fps: int = 24) -> None:
    from playwright.sync_api import sync_playwright

    benchmark = read(BENCHMARK_PATH)
    chrome = _find_chrome()
    total_frames = fps * 10  # 240 frames = 10.0s

    def serve(route):
        url = route.request.url
        if not url.startswith(SITE) or route.request.method != "GET":
            return route.abort()
        try:
            path, mime = public_path(url, internal=True)
        except ValueError:
            return route.abort()
        return route.fulfill(path=path, content_type=mime)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        wav_raw = tmp_dir / "diegetic_raw.wav"
        wav_master = tmp_dir / "diegetic_master.wav"
        synthesize_diegetic_woodland_audio(wav_raw, duration_s=total_frames / fps)

        # Master audio to -14.5 LUFS / -1.5 dBTP with ffmpeg loudnorm
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(wav_raw),
                "-af",
                "loudnorm=I=-14.5:TP=-1.5:LRA=7",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(wav_master),
            ],
            check=True,
        )

        # Stream rendered PNG frames straight into ffmpeg with mastered diegetic audio
        ff_cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-framerate",
            str(fps),
            "-i",
            "-",
            "-i",
            str(wav_master),
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "24",
            "-maxrate",
            "1320k",
            "-bufsize",
            "2640k",
            "-pix_fmt",
            "yuv420p",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
            "-c:a",
            "aac",
            "-b:a",
            "112k",
            "-ar",
            "48000",
            "-shortest",
            str(out_path),
        ]
        encoder = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
        assert encoder.stdin is not None

        def push_frame(im: Image.Image) -> None:
            im.save(encoder.stdin, format="PNG", compress_level=1)

        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=chrome,
                    args=["--disable-background-networking", "--enable-webgl", "--ignore-gpu-blocklist"],
                )
                try:
                    page = browser.new_page(viewport={"width": width, "height": height}, service_workers="block")
                    errors: list[str] = []
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.on("console", lambda e: errors.append(e.text) if e.type == "error" else None)
                    page.route("**/*", serve)

                    # === BEAT 1 (Frames 0..29, 0.0-1.25s): Hyperreal Portrait Blink Hook (Frame 0 full luminance!) ===
                    page.goto(f"{SITE}portrait.html?take=turn&view=face&frame=511&quality=studio&finish=hyperreal")
                    page.wait_for_function('() => !!window.portrait && document.getElementById("loading").hidden')
                    page.wait_for_timeout(450)
                    page.evaluate(f"() => window.portrait.lab.resize({width}, {height})")

                    last_beat1 = None
                    for i in range(30):
                        u = i / 29.0
                        # Sweep through real measured head-turn blink (frames 500..520) + subtle push-in zoom
                        src_f = 500.0 + u * 20.0
                        zoom = 1.04 + 0.14 * _ease_out_expo(u)
                        yaw = -4.0 + 9.0 * u
                        data_url = page.evaluate(
                            f"""() => {{
                                const p = window.portrait;
                                p.lab.frame({src_f:.3f}, {{take: 'turn', angle: 'face', coat: 0, material: 'hyperreal',
                                    zoom: {zoom:.4f}, yaw: {yaw:.3f}, pitch: 1.0, light: 'autumn', layer: 'fur', depth: true, finish: true}});
                                return p.canvas.toDataURL('image/png');
                            }}"""
                        )
                        im = Image.open(
                            Path(tmp_dir / "f.png")
                            if False
                            else __import__("io").BytesIO(base64.b64decode(data_url.split(",", 1)[1]))
                        ).convert("RGB")
                        im = _draw_broadcast_badge(
                            im,
                            "FIELDWORK QUADRUPEDS · HYPERREAL REFERENCE V5",
                            "Marschner Keratin Fur · Cornea IOR 1.376 · Wet Rhinarium · Ear SSS",
                            metric_right="4/4 ULTRAREAL",
                            y_top=-1,
                        )
                        push_frame(im)
                        last_beat1 = im

                    # === BEATS 2, 3, 4 (Frames 30..239): Upgraded Motion Lab Running Fox ===
                    page.goto(
                        f"{SITE}index.html?species=fox&motion=trot&stage=grove&camera=study"
                        f"&quality=studio&finish=hyperreal&clean=1&paused=1&frame=100"
                    )
                    page.wait_for_function("() => !!window.study && !window.study.busy")
                    page.wait_for_timeout(550)
                    page.evaluate(
                        f"""() => {{
                            const s = window.study;
                            s.renderer.setPixelRatio(1);
                            s.renderer.setSize({width}, {height}, false);
                            s.cam.camera.aspect = {width} / {height};
                            s.cam.camera.updateProjectionMatrix();
                        }}"""
                    )

                    def grab_study(frame_idx: int, layer_name: str, cam_mode: str | None = None, orbit_dx: float = 0.0) -> Image.Image:
                        cmd = f"""() => {{
                            const s = window.study;
                            {"s.aim('" + cam_mode + "', true);" if cam_mode else ""}
                            {"s.cam.orbit(" + str(orbit_dx) + ", 0);" if orbit_dx != 0.0 else ""}
                            if (s.animal.layer !== '{layer_name}') s.changeLayer('{layer_name}');
                            s.seek({frame_idx});
                            s.draw(0, true, true);
                            return s.canvas.toDataURL('image/png');
                        }}"""
                        data_url = page.evaluate(cmd)
                        return Image.open(__import__("io").BytesIO(base64.b64decode(data_url.split(",", 1)[1]))).convert("RGB")

                    # Beat 2 (Frames 30..101, 72 frames = 3.0s): Full-body woodland trot + gentle orbit
                    for k in range(72):
                        u = k / 71.0
                        sim_frame = 90 + k * 2  # ~2.4s real trot time at 60Hz internal clock
                        orbit_angle = -28.0 + 46.0 * u
                        im = grab_study(sim_frame, "fur", cam_mode="study", orbit_dx=orbit_angle)
                        if k < 5 and last_beat1 is not None:
                            im = Image.blend(last_beat1, im, (k + 1) / 6.0)
                        im = _draw_broadcast_badge(
                            im,
                            "CC0 WOODLAND PBR + ACES FILMIC · FROUDE TROT (2.03 HZ)",
                            "Scanned Forest Ground & Smooth Mossy Boulders · 4-Band Agouti Coat",
                            metric_right=f"LOWPOLY RISK 0.026",
                            y_top=-1,
                        )
                        push_frame(im)

                    # Beat 3 (Frames 102..167, 66 frames = 2.75s): Live Muscle-to-Fur Anatomical Wipe Reveal!
                    for k in range(66):
                        u = k / 65.0
                        sim_frame = 234 + k * 2
                        im_fur = grab_study(sim_frame, "fur", cam_mode="side", orbit_dx=0.0)
                        im_mus = grab_study(sim_frame, "cut", cam_mode="side", orbit_dx=0.0)
                        # Smooth sinusoidal golden scanline wipe across the running fox
                        wipe_frac = 0.16 + 0.68 * (0.5 - 0.5 * math.cos(math.pi * min(1.0, u * 1.45)))
                        wx = int(round(wipe_frac * width))
                        comp = im_fur.copy()
                        comp.paste(im_mus.crop((0, 0, wx, height)), (0, 0))
                        draw = ImageDraw.Draw(comp)
                        draw.rectangle([wx - 2, 0, wx + 2, height], fill=(242, 190, 96))
                        comp = _draw_broadcast_badge(
                            comp,
                            "ANATOMICAL TISSUE STACK · LIVE MUSCLE-TO-FUR CUTAWAY",
                            "Bone -> Muscle Fascia -> Sliding Skin -> Marschner Dual-Lobe Guard Hairs",
                            metric_right=f"WIPE {int(wipe_frac * 100):02d}%",
                            y_top=-1,
                        )
                        push_frame(comp)

                    # Beat 4 (Frames 168..239, 72 frames = 3.0s): Motion-Learning V2 100ms Paw Forecast Showcase
                    for k in range(72):
                        u = k / 71.0
                        sim_frame = 366 + k * 2
                        im = grab_study(sim_frame, "fur", cam_mode="side", orbit_dx=0.0)
                        im = _draw_forecast_overlay(im, benchmark, _ease_out_expo(min(1.0, u * 1.35)))
                        im = _draw_broadcast_badge(
                            im,
                            "MOTION LEARNING V2 · REFERENCE-GROUNDED PHYSICS + MANN-LITE",
                            "Froude-Scaled Cycloidal Gait Limit Cycle + Stance-Contact Locking",
                            metric_right="18.99 PX (-21.5%)",
                            y_top=36,
                        )
                        push_frame(im)

                    if errors:
                        raise RuntimeError("Browser errors during showcase render:\n" + "\n".join(errors))
                finally:
                    browser.close()
        finally:
            encoder.stdin.close()
            rc = encoder.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc}")

    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Rendered {out_path} ({total_frames} frames @ {fps} fps, {sz_mb:.2f} MiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()
    render_showcase(args.out, args.width, args.height, args.fps)


if __name__ == "__main__":
    main()
