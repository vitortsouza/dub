#!/usr/bin/env python3
"""Pipeline local de dublagem EN -> pt-BR.

Uso rapido:
    .venv/bin/python dub.py "C:\\Users\\user\\Downloads\\IASiP.S17E03.mp4"
    .venv/bin/python dub.py "C:\\Users\\user\\Downloads\\IASiP.S17E03.mp4" --clip 0-90
    .venv/bin/python dub.py --doctor
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import sys
import time
from pathlib import Path

_ACTIVE_LOGFILE: Path | None = None


def _nvidia_lib_dirs() -> list[str]:
    import site
    import sysconfig

    candidates = []
    try:
        candidates.extend(Path(p) for p in site.getsitepackages())
    except Exception:  # noqa: BLE001
        pass
    try:
        candidates.append(Path(sysconfig.get_paths()["purelib"]))
    except Exception:  # noqa: BLE001
        pass
    candidates.append(Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")

    dirs: list[str] = []
    seen: set[str] = set()
    for base in candidates:
        nv = base / "nvidia"
        if not nv.is_dir():
            continue
        for sub in sorted(nv.iterdir()):
            lib = sub / "lib"
            if lib.is_dir() and str(lib) not in seen:
                seen.add(str(lib))
                dirs.append(str(lib))
    return dirs


def _bootstrap_cuda_libs() -> None:
    """Re-executa com LD_LIBRARY_PATH apontando para cublas/cudnn do pip."""
    if os.environ.get("DUB_CUDA_BOOTSTRAPPED") == "1":
        return
    dirs = _nvidia_lib_dirs()
    if not dirs:
        return
    current = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = ":".join(dirs + ([current] if current else []))
    os.environ["DUB_NVIDIA_LIBS"] = ":".join(dirs)
    os.environ["DUB_CUDA_BOOTSTRAPPED"] = "1"
    os.execv(sys.executable, [sys.executable, os.path.abspath(sys.argv[0]), *sys.argv[1:]])


def _to_windows_path(path: str) -> str:
    m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", path)
    if m:
        return f"{m.group(1).upper()}:\\" + m.group(2).replace("/", "\\")
    return path


def build_parser() -> argparse.ArgumentParser:
    from dubkit import __version__
    from dubkit.config import (DEFAULT_BASE_RATE, DEFAULT_CONCURRENCY,
                               DEFAULT_FEMALE_VOICE, DEFAULT_GENDER_THRESHOLD,
                               DEFAULT_MODEL, DEFAULT_ORIG_ATTACK_MS,
                               DEFAULT_ORIG_GAP_VOLUME, DEFAULT_ORIG_RELEASE_MS,
                               DEFAULT_VOICE, env_int)

    p = argparse.ArgumentParser(
        description="Dublagem local gratuita (Whisper + Gemini/Google + edge-tts + Demucs).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("video", nargs="?", help="Video de entrada (aceita caminho do Windows).")
    p.add_argument("-o", "--output", help="MP4 de saida (default: ao lado do video, .pt-BR.mp4).")
    p.add_argument("--clip", help="Processa so um trecho: START-END (ex.: 0-90 ou 0:30-2:00).")
    p.add_argument("--srt", help="Usa uma legenda .srt existente em vez de transcrever; "
                                 "ajusta tempos atrasados/adiantados e traduz se estiver em ingles.")
    p.add_argument("--srt-lang", choices=("auto", "pt", "en"), default="auto",
                   help="Forca o idioma do SRT (auto = heuristica por texto).")
    p.add_argument("--model", default=os.environ.get("DUB_MODEL", DEFAULT_MODEL),
                   help="Modelo faster-whisper (large-v3-turbo, medium, small, etc.).")
    p.add_argument("--language", default="en", help="Idioma de origem (ou 'auto').")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                   help="Device do Whisper.")
    p.add_argument("--voice", default=os.environ.get("DUB_VOICE", DEFAULT_VOICE),
                   help="Voz edge-tts principal/masculina (ex.: pt-BR-AntonioNeural).")
    p.add_argument("--voice-mode", choices=("single", "gender"), default="single",
                   help="single = uma voz para tudo; gender = Francisca nas falas femininas e --voice nas masculinas.")
    p.add_argument("--female-voice", default=DEFAULT_FEMALE_VOICE,
                   help="Voz edge-tts feminina (usada com --voice-mode gender).")
    p.add_argument("--gender-threshold", type=float, default=DEFAULT_GENDER_THRESHOLD,
                   help="Limiar de F0 em Hz entre voz masculina e feminina.")
    p.add_argument("--base-rate", type=int,
                   default=env_int("DUB_BASE_RATE", DEFAULT_BASE_RATE),
                   help="Rate base do edge-tts em %% (ex.: 5 = +5%%).")
    p.add_argument("--concurrency", type=int,
                   default=env_int("DUB_CONCURRENCY", DEFAULT_CONCURRENCY),
                   help="Chamadas simultaneas ao edge-tts.")
    p.add_argument("--no-gemini", action="store_true", help="Ignora GEMINI_API_KEY e usa Google Translate.")
    p.add_argument("--allow-untranslated", action="store_true",
                   help="Permite sintetizar o texto original nas falas que ficarem sem traducao.")
    p.add_argument("--no-demucs", action="store_true",
                   help="Nao separa voz/trilha; usa o audio original baixo como fundo.")
    p.add_argument("--demucs-device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--orig-volume", type=float, default=None,
                   help="Volume do fundo (trilha/audio original) durante a dublagem (default 0.50).")
    p.add_argument("--orig-gap-volume", type=float, default=DEFAULT_ORIG_GAP_VOLUME,
                   help="Volume do fundo quando nao ha dublagem (pausas).")
    p.add_argument("--orig-attack-ms", type=float, default=DEFAULT_ORIG_ATTACK_MS,
                   help="Tempo de descida do fundo antes da fala (ms).")
    p.add_argument("--orig-release-ms", type=float, default=DEFAULT_ORIG_RELEASE_MS,
                   help="Tempo de retorno do fundo apos a fala (ms).")
    p.add_argument("--bg-volume", type=float, default=None,
                   help="Alias antigo de --orig-volume (se ambos forem passados, --orig-volume vence).")
    p.add_argument("--force-transcribe", action="store_true", help="Refaz a transcricao.")
    p.add_argument("--force-translate", action="store_true", help="Refaz a traducao.")
    p.add_argument("--force-tts", action="store_true", help="Refaz a sintese de voz.")
    p.add_argument("--translate-only", action="store_true",
                   help="Traduz e gera apenas a legenda .srt (sem TTS, mixagem ou video).")
    p.add_argument("--burn-subs", action="store_true", help="Queima as legendas no video (re-encode).")
    p.add_argument("--embed-subs", action="store_true", help="Embute a legenda como faixa no MP4.")
    p.add_argument("--dry-run", action="store_true",
                   help="Mostra o plano (formato, conversao, duracao, saida) sem processar.")
    p.add_argument("--batch", help="Arquivo texto com um video por linha (vazias e # ignoradas).")
    p.add_argument("--clean", action="store_true",
                   help="Remove as pastas de trabalho em cache do video informado.")
    p.add_argument("--prune", type=int, metavar="DIAS",
                   help="Remove pastas de cache de trabalho sem uso ha mais de DIAS dias.")
    p.add_argument("--doctor", action="store_true", help="Checa dependencias, GPU, chave e servicos.")
    p.add_argument("--list-voices", action="store_true", help="Lista vozes pt-BR do edge-tts.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _doctor() -> int:
    import importlib
    import shutil

    from dubkit.config import (gemini_api_key, gemini_model, gemini_models,
                               load_env)
    from dubkit.utils import run_cmd

    load_env()
    problems: list[str] = []
    print("== Checagem do ambiente ==")
    print("Python:", sys.version.split()[0], "|", sys.executable)
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            print(f"{tool}: AUSENTE")
            problems.append(f"{tool} ausente")
            continue
        proc = run_cmd([tool, "-version"])
        ok = proc.returncode == 0
        print(f"{tool}:", "OK" if ok else "AUSENTE")
        if not ok:
            problems.append(f"{tool} com falha")
    if shutil.which("ffmpeg"):
        proc = run_cmd(["ffmpeg", "-hide_banner", "-filters"])
        filters = proc.stdout or ""
        has_rb = "rubberband" in filters
        has_subs = "subtitles" in filters
        print("ffmpeg rubberband:", "OK" if has_rb else "AUSENTE")
        print("ffmpeg legendas (burn-in):", "OK" if has_subs else "AUSENTE")
        if not has_rb:
            problems.append("ffmpeg sem filtro rubberband")
        if not has_subs:
            problems.append("ffmpeg sem filtro subtitles (burn-in)")
        proc = run_cmd(["ffmpeg", "-hide_banner", "-encoders"])
        encoders = proc.stdout or ""
        print("ffmpeg libx264:", "OK" if "libx264" in encoders else "AUSENTE")
        print("ffmpeg h264_nvenc:", "OK" if "h264_nvenc" in encoders else "ausente (usa libx264)")
        if "libx264" not in encoders:
            problems.append("ffmpeg sem libx264")
    else:
        print("ffmpeg filtros/encoders: AUSENTE")
    critical_mods = {"faster_whisper", "edge_tts", "deep_translator", "numpy"}
    for mod in ("faster_whisper", "edge_tts", "deep_translator", "google.genai",
                "demucs", "torch", "numpy", "parselmouth"):
        try:
            importlib.import_module(mod)
            print(f"modulo {mod}: OK")
        except Exception as exc:  # noqa: BLE001
            print(f"modulo {mod}: FALHOU ({str(exc)[:120]})")
            if mod in critical_mods:
                problems.append(f"modulo {mod} ausente")
    try:
        import torch
        print("torch CUDA:", torch.cuda.is_available(),
              f"({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "")
    except Exception:  # noqa: BLE001
        pass
    key = gemini_api_key()
    extra = gemini_models()
    modelos_txt = gemini_model() + (f" (fallback: {', '.join(extra)})" if extra else " (sem GEMINI_MODELS)")
    print("GEMINI_API_KEY:", f"presente ({len(key)} chars, modelo {modelos_txt})" if key else "ausente (usara Google Translate)")
    if key:
        try:
            from dubkit.translate import GeminiClient
            client = GeminiClient(key, gemini_model(), print)
            print("Gemini modelos:", " -> ".join(client.candidate_models()))
            data = client.generate_json('Return ONLY JSON: {"lines":[{"id":1,"text":"ok"}]}', label="doctor")
            print("Gemini teste:", f"OK (usando {client.model})" if data.get("lines") else "resposta inesperada")
        except Exception as exc:  # noqa: BLE001
            print("Gemini teste: FALHOU (usara Google Translate) -", str(exc)[:200])
    try:
        from dubkit.tts import list_pt_voices
        list_pt_voices()
    except Exception as exc:  # noqa: BLE001
        print("edge-tts teste: FALHOU -", str(exc)[:200])
        problems.append("edge-tts sem conexao")
    env_file = Path(__file__).resolve().parent / ".env"
    print(".env:", "encontrado" if env_file.exists() else "ausente (copie .env.example para .env)")
    if not env_file.exists():
        problems.append(".env ausente")
    if problems:
        print("RESULTADO: FALHA - " + "; ".join(problems))
        return 1
    print("RESULTADO: OK")
    return 0


def _dry_run(args) -> int:
    from dubkit import media
    from dubkit.config import gemini_api_key, gemini_model, load_env
    from dubkit.utils import (PipelineError, ensure_tool, fmt_time, normalize_path,
                              parse_clip)

    load_env()
    for tool in ("ffmpeg", "ffprobe"):
        ensure_tool(tool)
    video = normalize_path(args.video).resolve()
    if not video.exists():
        raise PipelineError(f"Video nao encontrado: {video}")
    clip_range = parse_clip(args.clip) if args.clip else None
    info = media.probe_media(video)
    strategy = media.decide_strategy(info)
    total = info.duration
    if clip_range:
        total = max(0.0, min(info.duration, clip_range[1]) - clip_range[0])
    if clip_range:
        default_name = f"{video.stem}.pt-BR.sample-{clip_range[0]:g}-{clip_range[1]:g}.mp4"
    else:
        default_name = f"{video.stem}.pt-BR.mp4"
    out_mp4 = normalize_path(args.output).resolve() if args.output else video.with_name(default_name)
    conv = {"passthrough": "nao precisa (original compativel com MP4)",
            "remux": "remux rapido para MP4 (sem re-encode do video)",
            "transcode": "transcodificar para MP4/H.264 yuv420p (re-encode)",
            "reject": "ERRO: entrada sem stream de video"}
    traducao = "Google Translate" if (args.no_gemini or not gemini_api_key()) else f"Gemini ({gemini_model()})"
    print("== Plano (--dry-run): nada sera processado ==")
    print("Entrada:", video)
    print("Formato:", f"{info.format_name}/{info.video_codec} ({info.pix_fmt}), {fmt_time(info.duration)}")
    print("Conversao:", conv[strategy])
    print("Recorte:", f"{fmt_time(clip_range[0])} -> {fmt_time(clip_range[1])}" if clip_range else "video inteiro")
    print("Duracao a processar:", fmt_time(total))
    print("Saida:", out_mp4)
    print("Legenda:", "SRT fornecido" if args.srt else "transcricao Whisper")
    print("Traducao:", traducao)
    print("Voz:", f"{args.voice_mode} ({args.voice} / {args.female_voice})")
    print("Fundo: ", f"vol {args.orig_volume if args.orig_volume is not None else (args.bg_volume if args.bg_volume is not None else 0.5)}",
          f"pausas {args.orig_gap_volume}", "sem Demucs" if args.no_demucs else "com Demucs")
    if strategy == "reject":
        return 1
    if out_mp4.suffix.lower() != ".mp4" or out_mp4 == video:
        print("Aviso: saida invalida (-o precisa ser .mp4 e diferente da entrada).")
        return 1
    return 0


def _run_pipeline(args) -> int:
    from dubkit import audio, gender, media, transcribe, translate, tts
    from dubkit import srt as srt_mod
    from dubkit.config import (DEFAULT_ORIG_VOLUME, DEFAULT_VOICE, ROOT,
                               gemini_api_key, gemini_model, gemini_models,
                               load_env)
    from dubkit.translate import GeminiClient, condense_lines
    from dubkit.utils import (PipelineError, acquire_lock, ensure_tool,
                              ffprobe_duration, file_fingerprint, fmt_time,
                              load_json, log as log_fn, normalize_path,
                              parse_clip, save_json, work_slug)

    load_env()
    for tool in ("ffmpeg", "ffprobe"):
        ensure_tool(tool)

    video = normalize_path(args.video).resolve()
    if not video.exists():
        raise PipelineError(f"Video nao encontrado: {video}")
    srt_input = None
    if args.srt:
        srt_input = normalize_path(args.srt).resolve()
        if not srt_input.exists():
            raise PipelineError(f"SRT nao encontrado: {srt_input}")

    stem = video.stem
    slug = work_slug(video)
    clip_range = parse_clip(args.clip) if args.clip else None
    suffix = f"_clip_{int(clip_range[0])}_{int(clip_range[1])}" if clip_range else ""
    work_dir = ROOT / "work" / (slug + ("_srt" if srt_input else "") + suffix)
    work_dir.mkdir(parents=True, exist_ok=True)
    acquire_lock(work_dir)
    logfile = work_dir / "run.log"
    if logfile.exists():
        try:
            logfile.replace(work_dir / "run.prev.log")
        except OSError:
            pass
    global _ACTIVE_LOGFILE
    _ACTIVE_LOGFILE = logfile

    def log(msg: str) -> None:
        log_fn(msg, logfile)

    log(f"=== Dublagem: {video.name} ===")
    log(f"Inicio: {time.strftime('%Y-%m-%d %H:%M:%S')} | args: {' '.join(sys.argv[1:])}")
    log(f"Saida de trabalho: {work_dir}")
    started_mono = time.monotonic()

    # 1) Fonte (converte formatos incompatíveis com MP4 e depois recorta o teste)
    compatible = media.prepare_compatible_source(video, work_dir, log=log)
    if clip_range:
        source = audio.make_clip(compatible, clip_range[0], clip_range[1], work_dir / "source_clip.mp4", log=log)
    else:
        source = compatible
    total = ffprobe_duration(source)
    log(f"Duracao a processar: {fmt_time(total)} ({total:.2f}s)")

    if args.clip:
        default_name = f"{stem}.pt-BR.sample-{clip_range[0]:g}-{clip_range[1]:g}.mp4"
    else:
        default_name = f"{stem}.pt-BR.mp4"
    out_mp4 = normalize_path(args.output).resolve() if args.output else video.with_name(default_name)
    if out_mp4.suffix.lower() != ".mp4":
        raise PipelineError(f"a saida deve ser .mp4 (recebido: {out_mp4.name}); "
                            "use -o nome.mp4 ou omita para o padrao ao lado do video.")
    if out_mp4 == video.resolve():
        raise PipelineError("a saida nao pode ser o proprio video de entrada; escolha outro -o.")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    gemini_key = "" if args.no_gemini else gemini_api_key()
    g_model = gemini_model()
    g_fallbacks = gemini_models()
    use_gemini = bool(gemini_key)
    gemini_txt = (f"Gemini ({g_model}"
                  + (f"; fallbacks: {', '.join(g_fallbacks)}" if g_fallbacks else "")
                  + ")") if use_gemini else "Google Translate (sem chave Gemini)"
    log(f"Traducao: {gemini_txt}; "
        f"legendas: {'queimadas' if args.burn_subs else ('embutidas' if args.embed_subs else 'arquivo .srt')}")

    # 2) Audio original
    audio_wav = audio.extract_audio(source, work_dir / "audio_48k.wav", log=log)

    # 3) Falas: legenda SRT fornecida ou transcricao com Whisper
    lines_path = work_dir / "lines.json"
    lines = None if args.force_transcribe else load_json(lines_path)
    srt_lang = None
    video_fp = file_fingerprint(video)
    if srt_input:
        srt_meta_path = work_dir / "srt_source.json"
        srt_meta = {"srt": file_fingerprint(srt_input), "video": video_fp,
                    "clip": args.clip or "", "version": 2}
        old_meta = load_json(srt_meta_path)
        if args.force_transcribe or not lines or old_meta != srt_meta:
            if lines_path.exists() and old_meta != srt_meta:
                log("SRT: video ou legenda mudou (ou cache antigo); refazendo alinhamento...")
            if args.force_transcribe and lines_path.exists():
                log("SRT: --force-transcribe, refazendo alinhamento...")
            lines, srt_lang, _sync_info = srt_mod.prepare_lines(
                srt_input, video_path=video, total_clip=total, clip_range=clip_range,
                cache_path=ROOT / "work" / f".srt_sync_{slug}.json",
                srt_lang=None if args.srt_lang == "auto" else args.srt_lang, log=log,
            )
            save_json(lines_path, lines)
            save_json(srt_meta_path, srt_meta)
            log(f"SRT: {len(lines)} falas alinhadas salvas em {lines_path.name}.")
        else:
            srt_lang = args.srt_lang if args.srt_lang != "auto" else srt_mod.detect_language(lines)
            log(f"SRT: {len(lines)} falas carregadas do cache ({lines_path.name}; idioma {srt_lang}).")
    else:
        lines_meta_path = work_dir / "lines_meta.json"
        lines_meta = {"video": video_fp, "model": args.model, "language": args.language,
                      "device": args.device, "clip": args.clip or "", "version": 2}
        if lines and load_json(lines_meta_path) != lines_meta:
            log("Cache: video/modelo/idioma/configuracao mudaram; refazendo transcricao...")
            lines = None
        if lines:
            log(f"Transcricao: {len(lines)} falas carregadas do cache ({lines_path.name}).")
        else:
            if args.force_transcribe and lines_path.exists():
                log("Transcricao: --force-transcribe, refazendo...")
            lines = transcribe.transcribe(
                str(audio_wav), model_name=args.model, language=None if args.language == "auto" else args.language,
                device=args.device, log=log,
            )
            save_json(lines_path, lines)
            save_json(lines_meta_path, lines_meta)
            log(f"Transcricao: {len(lines)} falas salvas em {lines_path.name}.")

    if clip_range and lines and not srt_input:
        # Num recorte, a ultima fala costuma terminar depois do ponto de corte.
        kept = [ln for ln in lines if ln["start"] < total - 0.8]
        if len(kept) != len(lines):
            log(f"Recorte: {len(lines) - len(kept)} fala(s) parcial(is) no fim do trecho ignorada(s).")
            lines = kept
            save_json(lines_path, lines)

    # 3b) Voz por genero (pitch no stem vocal do Demucs) ou voz unica.
    # Roda antes da traducao para o Gemini receber a dica de genero do falante.
    bg_prepared = None
    if args.voice_mode == "gender":
        if args.no_demucs:
            log("Voz por genero: --no-demucs ativo; pitch sera medido no audio original (menos preciso).")
            stem_src = audio_wav
        else:
            bg_prepared = audio.separate_background(audio_wav, work_dir, device=args.demucs_device, log=log)
            vocals_path = bg_prepared.with_name("vocals.wav") if bg_prepared else None
            if vocals_path is not None and vocals_path.exists():
                stem_src = vocals_path
            else:
                stem_src = audio_wav
                if bg_prepared:
                    log("Aviso: stem vocals.wav ausente; pitch sera medido no audio original (menos preciso).")
                else:
                    log("Aviso: Demucs falhou; pitch sera medido no audio original (menos preciso).")
        log("Voz por genero: analisando pitch das falas no stem vocal...")
        gender.detect_genders(lines, stem_src, threshold=args.gender_threshold, log=log)
        # Log de pitch salvo para analise/calibragem do limiar.
        pitch_rows = [{"id": ln.get("id"), "start": ln.get("start"), "end": ln.get("end"),
                       "f0_median": ln.get("f0_median"), "gender": ln.get("gender")}
                      for ln in lines]
        save_json(work_dir / "pitch.json", pitch_rows)
        log(f"Pitch: {len(pitch_rows)} falas salvas em {work_dir / 'pitch.json'}.")
        for ln in lines:
            ln["voice"] = args.female_voice if ln.get("gender") == "female" else (args.voice or DEFAULT_VOICE)
        save_json(lines_path, lines)
        log(f"Voz por genero: femininas -> {args.female_voice}; masculinas -> {args.voice or DEFAULT_VOICE}.")
    else:
        for ln in lines:
            ln["voice"] = args.voice or DEFAULT_VOICE
            ln.pop("gender", None)
            ln.pop("f0_median", None)

    # 4) Traducao
    if args.force_translate:
        for ln in lines:
            ln["translated"] = ""
            ln.pop("text_fit", None)
            ln.pop("translation_source", None)
    if srt_lang == "pt":
        for ln in lines:
            ln["translated"] = ln.get("text") or ""
            ln["translation_source"] = "srt"
        log("Traducao: SRT em pt-BR; usando o texto da legenda sem traduzir.")
    else:
        translate.translate_lines(
            lines, gemini_key=gemini_key, model=g_model, gemini_enabled=use_gemini,
            source="en" if (args.language == "auto" or srt_input) else args.language,
            progress_cb=lambda: save_json(lines_path, lines), log=log,
            allow_untranslated=args.allow_untranslated,
        )
    save_json(lines_path, lines)

    if getattr(args, "translate_only", False):
        srt_path = out_mp4.with_suffix(".srt")
        audio.write_srt(lines, srt_path)
        log(f"Traducao concluida: {len(lines)} falas; legenda salva em {srt_path}.")
        elapsed = round(time.monotonic() - started_mono, 1)
        result = {
            "status": "ok", "input": str(video), "output": str(srt_path), "srt": str(srt_path),
            "source": str(source), "duration_s": round(total, 3), "source_duration_s": round(total, 3),
            "drift_s": 0.0, "lines": len(lines), "placed": 0,
            "cut": 0, "voice_mode": args.voice_mode, "elapsed_s": elapsed,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_json(work_dir / "result.json", result)
        log("=== Concluido ===")
        log(f"Legenda: {srt_path}  ({_to_windows_path(str(srt_path))})")
        return 0

    # 5) TTS com ajuste de duracao
    condense_cb = None
    if use_gemini and any(ln.get("translation_source") == "gemini" for ln in lines):
        client = GeminiClient(gemini_key, g_model, log)
        condense_cb = lambda payload: condense_lines(payload, client, log)  # noqa: E731
    elif use_gemini:
        log("Aviso: Gemini nao foi usado na traducao (chave invalida/cota?); encurtamento desativado.")

    tts.synthesize_timed(
        lines, total, voice=args.voice or DEFAULT_VOICE, base_rate=args.base_rate,
        tts_dir=work_dir / "tts", concurrency=args.concurrency, force=args.force_tts,
        condense_cb=condense_cb, log=log,
    )
    save_json(lines_path, lines)
    log("TTS: metadados salvos; montando trilha de voz...")

    # 6) Trilha de voz + trilha de fundo (Demucs) + mixagem
    voice_wav = work_dir / "dub_voice.wav"
    vstats = tts.render_voice_track(lines, total, voice_wav, log=log)
    log(f"Trilha de voz pronta: {vstats['placed']} falas posicionadas, {vstats['cut']} cortadas.")

    bg_wav = bg_prepared
    if bg_wav is None and not args.no_demucs:
        bg_wav = audio.separate_background(audio_wav, work_dir, device=args.demucs_device, log=log)
    if bg_wav:
        log("Fundo: trilha sem voz do Demucs (modo bed).")
    else:
        bg_wav = audio_wav
        if args.no_demucs:
            log("Demucs desativado (--no-demucs): usando o audio original como fundo.")
        else:
            log("Aviso: Demucs falhou; usando o audio original como fundo.")
    orig_volume = args.orig_volume
    if orig_volume is None:
        orig_volume = args.bg_volume if args.bg_volume is not None else DEFAULT_ORIG_VOLUME
    mix_wav = audio.mix_tracks(
        voice_wav, bg_wav, work_dir / "final_mix.wav",
        bg_volume=orig_volume, duck=True, lines=lines, gap_volume=args.orig_gap_volume,
        attack_ms=args.orig_attack_ms, release_ms=args.orig_release_ms,
        total_duration=total, log=log,
    )

    # 7) Legendas + mux
    srt_path = out_mp4.with_suffix(".srt")
    audio.write_srt(lines, srt_path)
    audio.mux_output(source, mix_wav, out_mp4, srt_path=srt_path,
                     embed_subs=args.embed_subs, burn_subs=args.burn_subs,
                     work_dir=work_dir, log=log)

    out_dur = ffprobe_duration(out_mp4)
    drift = out_dur - total
    log(f"Duracao final: {out_dur:.2f}s (origem {total:.2f}s, diferenca {drift:+.2f}s)")
    if abs(drift) > 0.5:
        log("Aviso: diferenca de duracao acima de 0.5s; confira o arquivo final.")
    elapsed = round(time.monotonic() - started_mono, 1)
    result = {
        "status": "ok", "input": str(video), "output": str(out_mp4), "srt": str(srt_path),
        "source": str(source), "duration_s": round(out_dur, 3), "source_duration_s": round(total, 3),
        "drift_s": round(drift, 3), "lines": len(lines), "placed": vstats["placed"],
        "cut": vstats["cut"], "voice_mode": args.voice_mode, "elapsed_s": elapsed,
        "output_bytes": out_mp4.stat().st_size if out_mp4.exists() else 0,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_json(work_dir / "result.json", result)
    log(f"Tempo total: {elapsed:.0f}s | resumo: {work_dir / 'result.json'}")
    log("=== Concluido ===")
    log(f"Video: {out_mp4}  ({_to_windows_path(str(out_mp4))})")
    log(f"Legenda: {srt_path}  ({_to_windows_path(str(srt_path))})")
    return 0


def _handle_shutdown(signum, frame):
    raise KeyboardInterrupt


def _work_root():
    from dubkit.config import ROOT
    return ROOT / "work"


def _clean(video_arg: str) -> int:
    import shutil

    from dubkit.utils import PipelineError, is_locked, normalize_path, work_slug

    root = _work_root()
    if not root.exists():
        print("Nada em cache (pasta work ausente).")
        return 0
    try:
        base = work_slug(normalize_path(video_arg))
    except OSError as exc:
        raise PipelineError(f"nao consegui resolver o caminho: {exc}") from exc
    targets = [d for d in root.iterdir()
               if d.is_dir() and not d.is_symlink()
               and (d.name == base or d.name.startswith(base + "_"))]
    if not targets:
        print(f"Nada em cache para {video_arg}.")
        return 0
    removed = skipped = 0
    for folder in targets:
        if is_locked(folder):
            print(f"Pulando {folder.name}: execucao em andamento.")
            skipped += 1
            continue
        shutil.rmtree(folder, ignore_errors=False)
        removed += 1
        print(f"Removido: {folder.name}")
    print(f"Cache limpo: {removed} pasta(s) removida(s)" + (f", {skipped} em uso" if skipped else "."))
    return 0


def _prune(days: int) -> int:
    import shutil

    from dubkit.utils import is_locked

    if days < 0:
        print("ERRO: --prune espera um numero de dias >= 0.", file=sys.stderr)
        return 1
    root = _work_root()
    if not root.exists():
        print("Nada para podar (pasta work ausente).")
        return 0
    cutoff = time.time() - days * 86400
    removed = kept = 0
    for item in root.iterdir():
        if item.is_symlink():
            continue
        if item.is_dir():
            if is_locked(item):
                kept += 1
                continue
            stamps = [item.stat().st_mtime]
            for name in ("run.log", "lines.json", "result.json"):
                f = item / name
                if f.exists():
                    stamps.append(f.stat().st_mtime)
            if max(stamps) < cutoff:
                shutil.rmtree(item)
                removed += 1
            else:
                kept += 1
        elif item.is_file() and item.name.startswith(".srt_sync_") and item.stat().st_mtime < cutoff:
            item.unlink()
            removed += 1
    print(f"Poda concluida: {removed} item(ns) removido(s), {kept} pasta(s) mantida(s).")
    return 0


def _run_batch(args) -> int:
    import copy

    from dubkit.utils import PipelineError, normalize_path

    batch_file = normalize_path(args.batch).resolve()
    if not batch_file.exists():
        print(f"ERRO: arquivo de lote nao encontrado: {batch_file}", file=sys.stderr)
        return 1
    entries = []
    for raw in batch_file.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip().strip('"').strip("'")
        if line and not line.startswith("#"):
            entries.append(line)
    if not entries:
        print(f"ERRO: nenhum video listado em {batch_file}", file=sys.stderr)
        return 1
    ok = 0
    failures: list[str] = []
    for idx, entry in enumerate(entries, 1):
        print(f"\n=== Lote {idx}/{len(entries)}: {entry} ===", flush=True)
        sub = copy.copy(args)
        sub.video = entry
        global _ACTIVE_LOGFILE
        _ACTIVE_LOGFILE = None
        try:
            rc = _run_pipeline(sub)
        except PipelineError as exc:
            rc = 1
            print(f"ERRO: {exc}", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 - continua os proximos videos do lote
            rc = 2
            print(f"ERRO inesperado: {exc}", file=sys.stderr)
        if rc == 0:
            ok += 1
        else:
            failures.append(entry)
    print(f"\n=== Lote concluido: {ok}/{len(entries)} ok, {len(failures)} com falha ===")
    for entry in failures:
        print(f"  FALHOU: {entry}")
    return 0 if not failures else 1


def _record_failure(status: str, message: str) -> None:
    if _ACTIVE_LOGFILE is None:
        return
    try:
        from dubkit.utils import save_json
        save_json(_ACTIVE_LOGFILE.parent / "result.json", {
            "status": status, "error": message, "args": sys.argv[1:],
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
    except Exception:  # noqa: BLE001
        pass


def main(argv: list[str] | None = None) -> int:
    _bootstrap_cuda_libs()
    for sig_name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_shutdown)
            except (OSError, ValueError):
                pass
    args = build_parser().parse_args(argv)

    if args.doctor:
        return _doctor()
    if args.list_voices:
        from dubkit.tts import list_pt_voices
        list_pt_voices()
        return 0
    if args.dry_run:
        from dubkit.utils import PipelineError
        if not args.video:
            build_parser().error("informe o video de entrada para --dry-run")
        try:
            return _dry_run(args)
        except PipelineError as exc:
            print(f"ERRO: {exc}", file=sys.stderr)
            return 1
    if args.prune is not None:
        return _prune(args.prune)
    if args.clean:
        if not args.video:
            build_parser().error("--clean precisa do video de entrada")
        return _clean(args.video)
    if args.batch:
        return _run_batch(args)
    if not args.video:
        build_parser().error("informe o video de entrada (ou use --doctor / --list-voices)")

    import traceback

    from dubkit.utils import PipelineError, log as log_fn
    try:
        return _run_pipeline(args)
    except PipelineError as exc:
        log_fn(f"ERRO: {exc}", _ACTIVE_LOGFILE)
        _record_failure("error", str(exc))
        print(f"ERRO: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        log_fn("Cancelado pelo usuario.", _ACTIVE_LOGFILE)
        _record_failure("cancelled", "cancelado pelo usuario")
        print("\nCancelado.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - registra qualquer falha inesperada no run.log
        detail = traceback.format_exc()
        log_fn(f"ERRO inesperado: {exc}\n{detail}", _ACTIVE_LOGFILE)
        _record_failure("error", f"{exc}")
        print(f"ERRO inesperado: {exc}", file=sys.stderr)
        if _ACTIVE_LOGFILE:
            print(f"Detalhes em: {_ACTIVE_LOGFILE}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
