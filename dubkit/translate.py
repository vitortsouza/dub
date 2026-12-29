"""Traducao EN -> pt-BR: Gemini (opcional, com contexto) e Google Translate (fallback)."""

from __future__ import annotations

import json
import re
import signal
import threading
import time
from typing import Callable

from .config import DEFAULT_FALLBACK_MODELS, gemini_models
from .types import Line
from .utils import PipelineError

BATCH_SIZE = 50
CONDENSE_BATCH = 30
# Modelos de fallback: GEMINI_MODELS no .env tem prioridade; este e o padrao.
FALLBACK_MODELS = DEFAULT_FALLBACK_MODELS
# Espaca as chamadas (~10 RPM) para nao estourar o limite gratuito do Gemini.
MIN_REQUEST_INTERVAL = 6.0

SYSTEM_RULES = """You are a professional audiovisual translator and dubbing adapter.
Translate the English dialogue of a TV comedy episode into natural, spoken Brazilian Portuguese (pt-BR).
Rules:
- Keep the humor, sarcasm, slang and tone; keep character names and proper nouns.
- Each line will be spoken in the same time slot as the original, so be concise: avoid unnecessary expansions.
- Some lines carry a speaker hint like [female] or [male] after the id; use it for Portuguese gender agreement (adjectives, participles).
- Translate EVERY numbered line exactly once. Never merge, split, omit, reorder, explain or censor lines.
- Use the context lines only as reference; do NOT include them in the output.
Return ONLY valid JSON in this exact shape: {"lines":[{"id": <int>, "text": "<translation>"}]}"""

CONDENSE_RULES = """You are a dubbing script editor for a Brazilian Portuguese dub of a TV comedy.
Each line below is already translated, but it is too long to be spoken in the available time.
Rewrite each line in Brazilian Portuguese to be shorter while keeping the same meaning, joke and tone.
Use natural spoken language, no explanations, no censorship. Keep it as close as possible to the character limit.
Return ONLY valid JSON: {"lines":[{"id": <int>, "text": "<shorter line>"}]}"""


def _extract_json(text: str) -> dict:
    raw = (text or "").strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(raw[start:end + 1])


def _alarm_handler(signum, frame):
    raise TimeoutError("tempo limite do Gemini")


def _generate_with_alarm(fn, seconds: float):
    """Interrompe uma chamada HTTP travada usando SIGALRM (so na main thread)."""
    if threading.current_thread() is not threading.main_thread():
        return fn()
    old = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, max(1.0, seconds))
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


class GeminiClient:
    def __init__(self, api_key: str, model: str, log: Callable[[str], None] = print,
                 fallback_models: list[str] | None = None):
        self.api_key = api_key
        self.model = model or FALLBACK_MODELS[0]
        self.fallback_models = list(gemini_models() if fallback_models is None else fallback_models)
        self.log = log
        self.disabled = not bool(api_key)
        self._client = None
        self._dead_models: set[str] = set()
        self._next_call = 0.0

    def _throttle(self, remaining: float) -> bool:
        now = time.monotonic()
        wait = self._next_call - now
        if wait > max(0.0, remaining - 2.0):
            return False
        if wait > 0:
            time.sleep(wait)
        self._next_call = time.monotonic() + MIN_REQUEST_INTERVAL
        return True

    @property
    def available(self) -> bool:
        return not self.disabled

    def _ensure(self):
        if self._client is None:
            from google import genai  # import tardio
            from google.genai import types
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(
                    timeout=45_000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )

    def candidate_models(self) -> list[str]:
        models: list[str] = []
        for name in (self.model, *self.fallback_models, *FALLBACK_MODELS):
            if name and name not in models and name not in self._dead_models:
                models.append(name)
        return models

    def generate_json(self, prompt: str, *, temperature: float = 0.35,
                      label: str = "gemini", overall_timeout: float = 150.0) -> dict:
        """Tenta o modelo atual e depois cada fallback; 404 aposenta o modelo,
        429/5xx/timeout passam rapido para o proximo."""
        if self.disabled:
            raise PipelineError("Gemini desabilitado")
        self._ensure()
        from google.genai import types

        deadline = time.monotonic() + overall_timeout
        last_error: Exception | None = None
        for round_no in range(1, 4):
            models = self.candidate_models()
            if not models:
                break
            for model in models:
                remaining = deadline - time.monotonic()
                if remaining <= 2.0 or not self._throttle(remaining):
                    break
                remaining = deadline - time.monotonic()
                started = time.monotonic()
                try:
                    config = types.GenerateContentConfig(
                        temperature=temperature,
                        response_mime_type="application/json",
                    )
                    resp = _generate_with_alarm(
                        lambda: self._client.models.generate_content(
                            model=model, contents=prompt, config=config),
                        min(remaining, 30.0),
                    )
                    text = getattr(resp, "text", None)
                    if not text:
                        raise PipelineError("resposta vazia do Gemini")
                    data = _extract_json(text)
                    if model != self.model:
                        self.log(f"Gemini: usando modelo alternativo '{model}'.")
                        self.model = model
                    elapsed = time.monotonic() - started
                    if elapsed > 8.0:
                        self.log(f"Gemini: {label} respondeu em {elapsed:.1f}s.")
                    return data
                except TimeoutError as exc:
                    last_error = exc
                    self.log(f"Gemini: tempo limite ({label}, {model}); tentando o proximo modelo...")
                    continue
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    msg = str(exc)
                    low = msg.lower()
                    if any(k in low for k in ("api_key_invalid", "api key", "401", "403",
                                              "unauthenticated", "permission_denied")):
                        self.disabled = True
                        self.log(f"Gemini: chave invalida/sem permissao; usando fallback. ({msg[:180]})")
                        raise PipelineError(msg) from exc
                    if "404" in low or "not_found" in low or "not found" in low:
                        self._dead_models.add(model)
                        self.log(f"Gemini: modelo '{model}' indisponivel (404); pulando.")
                        continue
                    if any(k in low for k in ("429", "resource_exhausted", "quota", "too many")):
                        self.log(f"Gemini: limite/429 ({label}, {model}); tentando o proximo modelo...")
                        continue
                    if any(k in low for k in ("503", "500", "504", "deadline", "unavailable", "timeout")):
                        self.log(f"Gemini: erro transitorio ({label}, {model}); tentando o proximo modelo...")
                        continue
                    self.log(f"Gemini: erro ({label}, {model}): {msg[:160]}; tentando o proximo modelo...")
                    continue
            if last_error is None or deadline - time.monotonic() <= 2.0:
                break
            # Todos os modelos falharam nesta rodada: pausa e tenta de novo.
            if round_no < 3:
                wait = 5 * round_no
                self.log(f"Gemini: nenhum modelo respondeu (rodada {round_no}); aguardando {wait}s...")
                time.sleep(wait)
        raise PipelineError(f"Gemini falhou ({label}): {str(last_error)[:300]}")


def _format_context(lines: list[dict], start: int, end: int) -> str:
    start, end = max(0, start), min(len(lines), end)
    out = []
    for ln in lines[start:end]:
        out.append(f"[{ln['index']}] EN: {ln['text']}")
    return "\n".join(out) if out else "(none)"


def _parse_translations(data: dict) -> dict[int, str]:
    result: dict[int, str] = {}
    items = data.get("lines") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return result
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        text = str(item.get("text") or "").strip()
        if text:
            result[idx] = text
    return result


def _gemini_translate_batch(gemini: GeminiClient, batch: list[dict],
                            context_before: str, context_after: str,
                            log: Callable[[str], None]) -> dict[int, str]:
    def hint(ln: dict) -> str:
        gender = ln.get("gender")
        return f" [{gender}]" if gender in ("female", "male") else ""

    lines_txt = "\n".join(f"[{ln['index']}]{hint(ln)} {ln['text']}" for ln in batch)
    prompt = (
        f"{SYSTEM_RULES}\n\n"
        f"CONTEXT BEFORE (reference only):\n{context_before}\n\n"
        f"LINES TO TRANSLATE:\n{lines_txt}\n\n"
        f"CONTEXT AFTER (reference only):\n{context_after}\n"
    )
    data = gemini.generate_json(prompt, label=f"translate {batch[0]['index']}-{batch[-1]['index']}")
    out = _parse_translations(data)
    missing = [ln for ln in batch if ln["index"] not in out]
    if missing and len(batch) > 4:
        mid = len(batch) // 2
        log(f"Gemini: resposta incompleta; dividindo lote ({len(missing)} faltando).")
        left = _gemini_translate_batch(gemini, batch[:mid], context_before,
                                       _format_context(batch[mid:mid + 2], 0, 2), log)
        right = _gemini_translate_batch(gemini, batch[mid:],
                                        _format_context(batch[max(0, mid - 2):mid], 0, 2),
                                        context_after, log)
        out.update(left)
        out.update(right)
    return out


def _google_translate_lines(lines: list[dict], source: str, target: str,
                            log: Callable[[str], None]) -> int:
    try:
        from deep_translator import GoogleTranslator
    except ImportError as exc:
        raise PipelineError("deep-translator nao instalado.") from exc

    translator = GoogleTranslator(source=source, target=target)
    done = 0
    failed = 0
    for ln in lines:
        if ln.get("translated"):
            continue
        last: Exception | None = None
        for attempt in range(1, 3):
            try:
                text = (translator.translate(ln["text"]) or "").strip()
                if text:
                    ln["translated"] = text
                    ln["translation_source"] = "google"
                    done += 1
                    last = None
                    break
            except Exception as exc:  # noqa: BLE001
                last = exc
                if "too many requests" in str(exc).lower():
                    log("Google Translate: limite de requisicoes atingido; abortando fallback.")
                    break
                time.sleep(1.5 * attempt)
        if last is not None:
            failed += 1
            log(f"Google Translate falhou na fala {ln['index']}: {str(last)[:160]}")
            if "too many requests" in str(last).lower():
                break
        time.sleep(0.35)
    if done:
        log(f"Google Translate: {done} falas traduzidas.")
    if failed:
        log(f"Aviso: {failed} falas ficaram sem traducao (mantidas em ingles).")
    return done


def translate_lines(lines: list[Line], *, gemini_key: str = "", model: str = "",
                    gemini_enabled: bool = True, source: str = "en",
                    progress_cb: Callable[[], None] | None = None,
                    allow_untranslated: bool = False,
                    log: Callable[[str], None] = print) -> None:
    """Preenche lines[i]['translated'] (in-place), mantendo traducao ja existente."""
    pending = [ln for ln in lines if not (ln.get("translated") or "").strip()]
    if not pending:
        log("Traducao: todas as falas ja estao traduzidas (cache).")
        return

    gemini: GeminiClient | None = None
    if gemini_enabled and gemini_key:
        gemini = GeminiClient(gemini_key, model, log)
        log(f"Traducao: {len(pending)} falas com Gemini ({gemini.model}, ~{MIN_REQUEST_INTERVAL:.0f}s entre lotes)...")
    else:
        log(f"Traducao: {len(pending)} falas com Google Translate (sem chave Gemini)...")

    position = {ln["index"]: pos for pos, ln in enumerate(lines)}

    def pos_of(idx: int) -> int:
        return position.get(idx, 0)

    def run_gemini(batch: list[dict]) -> dict[int, str]:
        first_pos = pos_of(batch[0]["index"])
        last_pos = pos_of(batch[-1]["index"])
        before = _format_context(lines, first_pos - 3, first_pos)
        after = _format_context(lines, last_pos + 1, last_pos + 3)
        return _gemini_translate_batch(gemini, batch, before, after, log)

    def apply(batch: list[dict], result: dict[int, str]) -> list[dict]:
        for ln in batch:
            text = result.get(ln["index"])
            if text:
                ln["translated"] = text
                ln["translation_source"] = "gemini"
        return [ln for ln in batch if not (ln.get("translated") or "").strip()]

    started = time.monotonic()

    def report_done() -> None:
        done = sum(1 for ln in lines if (ln.get("translated") or "").strip())
        elapsed = max(0.1, time.monotonic() - started)
        remaining = len(lines) - done
        eta = (elapsed / max(1, done)) * remaining if done else 0.0
        pct = 100.0 * done / max(1, len(lines))
        log(f"Traducao: {done}/{len(lines)} falas prontas ({pct:.0f}%; "
            f"restante ~{eta / 60:.1f} min).")

    failed: list[list[dict]] = []
    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start:start + BATCH_SIZE]
        if gemini is not None and gemini.available:
            try:
                result = run_gemini(batch)
            except Exception as exc:  # noqa: BLE001
                log(f"Gemini falhou no lote {batch[0]['index']}-{batch[-1]['index']}: {str(exc)[:160]}; sera repetido.")
                failed.append(batch)
                if progress_cb:
                    progress_cb()
                continue
            missing = apply(batch, result)
            if missing:
                failed.append(missing)
        else:
            _google_translate_lines(batch, source, "pt", log)
        if progress_cb:
            progress_cb()
        report_done()

    # Repete lotes que falharam, com pausa entre rodadas (sem cair no Google)
    for round_no in range(1, 3):
        if not failed or gemini is None or not gemini.available:
            break
        time.sleep(10 * round_no)
        log(f"Repetindo {len(failed)} lote(s) com falha ({round_no}/2)...")
        still: list[list[dict]] = []
        for batch in failed:
            try:
                result = run_gemini(batch)
            except Exception as exc:  # noqa: BLE001
                log(f"Gemini falhou de novo no lote {batch[0]['index']}-{batch[-1]['index']}: {str(exc)[:160]}")
                still.append(batch)
                continue
            missing = apply(batch, result)
            if missing:
                still.append(missing)
            if progress_cb:
                progress_cb()
            report_done()
        failed = still

    if failed:
        total_missing = sum(len(b) for b in failed)
        if gemini is not None and gemini.available:
            log(f"Gemini: {total_missing} falas sem traducao apos as repeticoes; "
                "tentando Google Translate nelas...")
        for batch in failed:
            _google_translate_lines(batch, source, "pt", log)
            if progress_cb:
                progress_cb()
        report_done()

    missing = [ln for ln in lines if not (ln.get("translated") or "").strip()]
    if missing:
        ids = ", ".join(str(ln.get("index")) for ln in missing[:10])
        more = "..." if len(missing) > 10 else ""
        if allow_untranslated:
            log(f"Aviso: {len(missing)} falas sem traducao (falas {ids}{more}); "
                "--allow-untranslated ativo, o texto original sera sintetizado.")
        else:
            raise PipelineError(
                f"{len(missing)} falas sem traducao (falas {ids}{more}). "
                "Verifique a chave Gemini/rede e rode de novo (o cache preserva o que ja foi "
                "traduzido) ou use --allow-untranslated.")


def condense_lines(lines: list[Line], gemini: GeminiClient,
                   log: Callable[[str], None] = print) -> int:
    """Encurta com Gemini falas que nao couberam no tempo.

    Cada item de `lines` deve ter index, translated, text e target_chars.
    Atualiza line['text_fit'] quando a versao encurtada for >=5% menor.
    Retorna quantas falas foram encurtadas.
    """
    if not lines or not gemini or not gemini.available:
        return 0
    changed = 0
    for start in range(0, len(lines), CONDENSE_BATCH):
        batch = lines[start:start + CONDENSE_BATCH]
        items = "\n".join(
            f"[{ln['index']}] (max {ln['target_chars']} chars) {ln['translated']}" for ln in batch
        )
        prompt = f"{CONDENSE_RULES}\n\nLINES TO SHORTEN:\n{items}\n"
        try:
            data = gemini.generate_json(prompt, temperature=0.4,
                                        label=f"condense {batch[0]['index']}")
            result = _parse_translations(data)
        except Exception as exc:  # noqa: BLE001
            log(f"Gemini: falha ao encurtar falas: {str(exc)[:180]}")
            continue
        for ln in batch:
            new_text = (result.get(ln["index"]) or "").strip()
            old_text = ln["translated"]
            if new_text and len(new_text) < len(old_text) * 0.95:
                ln["text_fit"] = new_text
                changed += 1
    if changed:
        log(f"Gemini: {changed} falas encurtadas para caber no tempo.")
    return changed
