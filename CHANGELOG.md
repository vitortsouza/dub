# Changelog

## [Nao lancado]

### Validacao 0.4.0 (testes de 60 s em 6 episodios, SRT externo)

- Videos em `C:\Users\vitor\Downloads\IASiP`: S17E03 e S17E04 (MP4) e
  S17E05-S17E08 (MKV 1080p, 5.1, remuxados automaticamente para MP4) com
  `--clip 0-60 --srt ... --voice-mode gender --gender-threshold 220
  --orig-volume 0.80`.
- Todos concluiram com `status=ok` em `result.json`: 60,02 s, drift 0,00 s,
  H.264 1080p (MKV) / 720p (MP4) + AAC estereo; 13-30 falas por trecho;
  SRT sync 86,7-92,3% (E08 ja alinhado, 88,3%); fundo 0.80/1.00 confirmado no
  log; tempos de 204-396 s por trecho.
- Saidas ao lado dos originais: `*.pt-BR.sample-0-60.mp4` e `.srt`.
- Bug encontrado nos MKVs: audio 5.6/5.1 fazia o encode AAC do recorte falhar;
  corrigido forcando `-ac 2` em remux/transcode/`make_clip`.

- Correcao em fontes com audio surround (5.1/7.1 de MKV/TS): remux/transcode e recorte forcam audio estereo (`-ac 2`) para o encoder AAC nao falhar.
- Qualidade e manutencao: esquema `Line` (`dubkit/types.py`) tipado nos modulos; decodificacao ffmpeg unificada em `utils.decode_pcm` (usada por `gender` e `tts`); mixagem ancora a duracao final na do video (`apad`+`atrim`); no modo `--voice-mode gender` a deteccao de pitch roda antes da traducao e o Gemini recebe dica `[female]`/`[male]` para concordancia de genero.
- Lote e manutencao do cache: `--batch arquivo.txt` processa varios videos em sequencia (retomando pelo cache e seguindo apos falha, com resumo final); `--clean VIDEO` remove as pastas de trabalho daquele video; `--prune DIAS` remove caches sem uso ha mais de N dias (respeitando locks ativos).
- Observabilidade e planejamento: `--dry-run` mostra formato, estrategia de conversao, duracao, saida e configuracao sem processar; traducao e TTS mostram porcentagem/ETA e tempo decorrido; `result.json` e gravado na pasta de trabalho (status, tempos, falas, cortes, argumentos; tambem em falha/cancelamento); `--doctor` retorna codigo != 0 e lista problemas quando falta algo critico.
- Ambiente e seguranca: dependencias divididas em nucleo (`requirements.txt` + `requirements.lock`) e GPU NVIDIA (`requirements-gpu.txt` + `requirements-gpu.lock`, ambos gerados com `uv pip compile`); `setup.sh` valida Python 3.10+, ffmpeg/ffprobe/`rubberband`/`libx264`, espaco em disco, instala GPU so quando `nvidia-smi` existe e aplica `chmod 600` no `.env`; `clean_env` remove chaves `GEMINI_*`/`GOOGLE_API_KEY` dos subprocessos.
- SRT e VAD mais tolerantes: `parse_srt` aceita UTF-8 (com/sem BOM) e cai para cp1252/latin-1; novo `--srt-lang auto|pt|en` forca o idioma da legenda; sync usa detector de energia por RMS quando o VAD Silero falha; modo gender confere `vocals.wav` antes de medir pitch.
- Execucao resiliente: timeouts configuraveis em `ffmpeg`/`ffprobe`/Demucs/conversao/edge-tts (`DUB_DEMUCS_TIMEOUT`, `DUB_TRANSCODE_TIMEOUT`, `DUB_MUX_TIMEOUT`, `DUB_TTS_TIMEOUT`), `SIGTERM`/`SIGHUP` tratados como cancelamento limpo com remocao de locks/temporarios, `run.log` reiniciado a cada execucao (anterior em `run.prev.log`) com cabecalho de data/argumentos e avisos de render sem prefixo DEBUG.
- Cache confiavel e trava de execucao: pasta de trabalho agora inclui hash do caminho do video (`work_slug`, evita colisao entre arquivos de mesmo nome); `lines.json`/`source_clip.mp4`/SRT sao validados por metadados de origem e parametros (video, SRT, modelo, idioma, device, clip); `.lock` por pasta de trabalho impede duas execucoes simultaneas (locks de processos mortos sao reciclados). Testes em `tests/test_cache.py`.
- Guard de traducao completa (`translate.py`, `--allow-untranslated`): falas que sobram depois das rodadas do Gemini vao para o Google Translate; se ainda faltar traducao o pipeline para com erro (lista de falas) em vez de sintetizar ingles com voz pt-BR. Testes em `tests/test_translate.py`.
- Correcoes de robustez: `parse_clip` e `DUB_BASE_RATE`/`DUB_CONCURRENCY` invalidos viram `PipelineError` (sem traceback); `main()` captura qualquer excecao e grava o traceback no `run.log`; saida `-o` precisa ser `.mp4` e nao pode ser o proprio video; temporarios `*.tmp.mp4`/`subs_*.srt` sao removidos em falha; `write_srt` sem buracos de numeracao e sem sobreposicao; `--doctor` tolera ffmpeg ausente. Testes em `tests/test_utils.py`.
- Conversao automatica de formatos (`dubkit/media.py`): `probe_media` + `prepare_compatible_source` detectam container/codec/pix_fmt e usam passthrough (MP4/MOV compativel), remux rapido (MKV/AVI/TS com video compativel) ou transcode para MP4 H.264 yuv420p (VP9/WMV/MPEG-2/10-bit; tenta `h264_nvenc` e cai para `libx264`), com cache `work/<slug>/source_compatible.mp4` + `source_compat.json` e validacao de duracao/stream. Entradas sem video sao rejeitadas com erro claro. `make_clip` e `--burn-subs` normalizam `yuv420p` e dimensoes pares; `--doctor` mostra libx264/nvenc e filtro de legendas.

## [0.3.0] - 2026-12-29

- Legenda SRT fornecida pelo usuario (`--srt arquivo.srt`): `dubkit/srt.py` le
  cues (remove tags de locutor/som, hifens e notas musicais), detecta se o texto
  esta em ingles ou pt-BR e usa o SRT no lugar da transcricao Whisper. SRT em
  pt-BR entra direto como traducao; SRT em ingles passa pela traducao
  Gemini/Google e pode ser encurtado nas falas longas.
- Sincronia automatica do SRT com o audio do video: VAD Silero (via
  faster-whisper) + correlacao cruzada por FFT estimam deslocamento e escala
  linear (`video = escala * srt + offset`), cobrindo legendas atrasadas/
  adiantadas e versoes com intro/creditos diferentes. O alinhamento usa o video
  completo mesmo em `--clip` e fica em cache em
  `work/.srt_sync_<slug>.json`; o resultado (escala, offset, score vs baseline)
  aparece no log. Para videos com menos de 180 s a escala fica fixa em 1.0.
- Volume padrao do fundo durante a dublagem alterado de 0.20 para 0.50
  (`DEFAULT_ORIG_VOLUME`); nas pausas continua 1.0.
- Deteccao de genero mais robusta: pitch estimado com Praat
  (`praat-parselmouth`, fallback YIN) e limiar default elevado de 165 Hz para
  190 Hz, depois 220 Hz (v0.3.1 em desenvolvimento), evitando classificar como
  femininas vozes masculinas nao graves. `--gender-threshold` continua ajustavel
  e `--doctor` verifica o parselmouth. O valor padrao foi ajustado para 220 Hz
  após testes em episodios variados: 165 Hz gerava muitos falsos positivos
  (masculinas virando femininas), 190 Hz ainda tinha alguns, enquanto 220 Hz
  oferece um bom equilíbrio (~55% femininas genuinas, few falsos positivos).
- Teste `--clip 0-60 --srt .../It's.Always.Sunny.in.Philadelphia.S17E03.en.srt
  --voice-mode gender`: SRT de 502 cues alinhado com escala 1.001 e offset
  -6.06 s; trecho em ingles traduzido e mixado com fundo 0.50; saida
  `IASiP.S17E03.pt-BR.srt-sample-0-60.mp4` + `.srt`.

### Validacao 0.3.0 (teste de 60 s com SRT externo)

- Comando: `--clip 0-60 --srt It's.Always.Sunny.in.Philadelphia.S17E03.en.srt
  --voice-mode gender -o ...\IASiP.S17E03.pt-BR.srt-sample-0-60.mp4`; duracao
  total ~2m07s (sync SRT 24s, traducao 8s, Demucs 33s, TTS 42s, mix/mux 12s).
- `SRT sync`: video = 1.00100*srt - 6.06s, aderencia 87.1% (sem ajuste 81.0%);
  26 falas no trecho 0-60; idioma detectado ingles.
- Genero (Praat, limiar 190 Hz): 12 femininas (F0 mediana 237 Hz) e 14
  masculinas (F0 mediana 134 Hz); TTS 26 falas (14 Antonio, 12 Francisca),
  10 encurtadas pelo Gemini, 2 com rate maior, 14 rubberband (media 1.18x),
  0 cortes.
- Mixagem bed com fundo 0.50 durante dublagem e 1.00 nas pausas; saida
  `IASiP.S17E03.pt-BR.srt-sample-0-60.mp4` (5,7 MB, 60,018 s, h264 720x404
  copiado, AAC 48k estereo, media -18.6 dB, pico -1.4 dB) + `.srt` com 26
  falas; video completo anterior `IASiP.S17E03.pt-BR.mp4` nao foi alterado.

## [0.2.0] - 2026-12-29

- Mixagem com envelope explicito (`audio._build_gain_envelope`): fundo em
  `--orig-volume` (default 0.20) durante a dublagem e `--orig-gap-volume`
  (default 1.0) nas pausas, com ataque/release (150/350 ms) e pausas < 280 ms
  fundidas. Modo bed (Demucs `no_vocals`) continua padrao; `--no-demucs` ou
  falha do Demucs usa o audio original completo com o mesmo envelope. O antigo
  `--bg-volume` vira alias de `--orig-volume`.
- Voz por genero (`--voice-mode gender`, opcional; default `single`):
  `dubkit/gender.py` mede F0 por YIN no stem vocal do Demucs e escolhe
  `pt-BR-FranciscaNeural` para falas femininas e `--voice` (Antonio) para as
  masculinas, com limiar `--gender-threshold` (default 165 Hz) e heranca do
  vizinho em falas sem pitch confiavel. Demucs roda antes do TTS nesse modo e e
  reaproveitado na mixagem; traducao ainda nao recebe dica de genero.
- Fallback de modelos Gemini configuravel via `GEMINI_MODELS` (lista separada
  por virgula/espaco): ordem = `GEMINI_MODEL`, `GEMINI_MODELS`, default. 404
  aposenta o modelo na execucao; 429/5xx/timeout passam na hora para o proximo;
  se todos falharem, 3 rodadas com pausa. `--doctor` mostra a ordem e o modelo
  usado. `.env.example` e `.env` atualizados com o exemplo
  `gemini-4-hydrogen,gemma-4-26b-a4b-it,gemini-3.5-flash-lite,gemini-flash-lite-latest`.
- `SKILL.md` (raiz e `~/.config/opencode/skills/dub/`) com o passo a passo para
  outro agente de IA dublar videos indicados pelo usuario.
- Validado em `--clip 0-60 --voice-mode gender` do `IASiP.S17E03.mp4`:
  35 falas, 17 femininas (Francisca) / 18 masculinas (Antonio), 15 encurtadas,
  5 com rate maior, 18 rubberband, 0 cortes; Demucs bed + envelope 0.20/1.0;
  saida `IASiP.S17E03.pt-BR.sample-0-60.mp4` (60,018 s, audio AAC 48k estereo,
  media -18.3 dB, pico -1.5 dB) e `.srt` com 35 falas.

## [0.1.0] - 2026-12-28

- Pipeline inicial em `C:\Scripts\dub`: faster-whisper `large-v3-turbo` (word
  timestamps + VAD, segmentacao em frases, fusao de falas com janela < 0,5 s),
  traducao Gemini com fallback Google Translate, edge-tts com ajuste em cascata
  (encurtar via Gemini > 1.38x, rate nativo ate +50% > 1.30x, rubberband ate
  1.35x / 1.65x em falas curtas), Demucs `htdemucs` para separar voz/trilha,
  mixagem com sidechain ducking + loudnorm, SRT e mux sem re-encode de video.
- CLI `dub.py` com `--clip` para teste, `--doctor`, `--list-voices`, cache por
  etapa em `work/`.
- `.env.example`, `requirements.txt` (fixa `av>=16,<17` por causa do
  `metadata_errors` removido no PyAV 17+), `.gitignore`, `README.md`,
  `setup.sh` (venv em `~/.venvs/dub`, work em `~/.cache/dub-work`).
- Validado em `--clip 0-90` do `IASiP.S17E03.mp4`: 53 falas, 0 cortes,
  duracao final igual a origem, Demucs em CUDA.

## [0.1.1] - 2026-12-28

- `utils.clean_env()`: remove as libs CUDA (bootstrap) do `LD_LIBRARY_PATH` de
  subprocessos; cada `ffmpeg` caiu de ~5,4 s para ~0,2 s de startup (era a
  causa das pausas de minutos em medicao/render/mixagem).
- Gemini: `MIN_REQUEST_INTERVAL=6s` (~10 RPM, evita 429/503 em rajada); apenas
  `gemini-3.5-flash-lite` em `FALLBACK_MODELS` (os demais davam 404/504 e
  desperdicavam ~40 s por lote); 3 tentativas por lote, backoff maior para
  429/5xx; lotes com falha sao repetidos em 2 rodadas; Google Translate so e
  usado sem Gemini e aborta rapido se o IP estiver rate-limited.
- Traducao persistida em `lines.json` apos cada lote (`progress_cb`), entao
  interrupcoes nao perdem traducao ja feita; log de "sintese base concluida"
  e marcos de render no `dub.py`.
- `--clip 0-90` completo em 54 s com cache (antes 7m02s).

### Validacao no episodio completo

- `IASiP.S17E03.mp4` (21m38s, 571 falas): traducao Gemini em 2m10s (lote
  201-250 repetido apos 503), TTS base ~20 min, 160 falas encurtadas pelo
  Gemini, 74 com rate maior, 265 rubberband (media 1.20x), 2 cortadas com fade
  no total; Demucs CUDA em 2m45s; total ~35 min.
- Saida: `C:\Users\vitor\Downloads\IASiP.S17E03.pt-BR.mp4` (112 MB, video
  h264 copiado, audio AAC 48k estereo 192k, duracao 1298,005s identica) e
  `.srt` com 571 falas; loudness medio -19,8 dB, pico -1,1 dB.
