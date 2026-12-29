---
name: dub-videos
description: Dubla videos EN->pt-BR localmente no projeto C:\Scripts\dub (WSL) usando faster-whisper ou SRT fornecido (com alinhamento automatico de tempo e traducao) + Gemini/Google Translate + edge-tts + Demucs, com conversao automatica de formatos (MP4/MKV/WebM/AVI/TS), voz masculina/feminina por pitch (Praat), cache validado, lock, --dry-run, --batch e --clean/--prune. Use quando o usuario indicar um video para dublar, gerar legenda pt-BR, usar um .srt existente, testar um trecho ou ajustar volumes do fundo.
---

# Dublar videos (projeto C:\Scripts\dub)

Pipeline local e gratuito. No WSL o projeto fica em `/mnt/c/Scripts/dub`.
Sempre rode a partir dessa pasta usando `.venv/bin/python` (symlink para
`/home/vitor/.venvs/dub`). Saida padrao: ao lado do video de entrada.
O projeto e um repositorio git (commits frequentes; nao faca push sem pedir).

## Preparacao

```bash
cd /mnt/c/Scripts/dub
.venv/bin/python dub.py --doctor
```

- O `--doctor` confere ffmpeg/ffprobe, `rubberband`, filtro de legendas
  (`subtitles`), `libx264`/`h264_nvenc`, CUDA, modelos, edge-tts e a chave
  Gemini (mostra apenas se existe e o tamanho, nunca o valor). Retorna codigo
  0 se tudo critico esta OK e 1 com a lista de problemas.
- **Nunca** leia, imprima ou exponha `.env` (use apenas `grep -oE '^[A-Z_]+=' .env`
  se precisar conferir nomes de variaveis). A chave fica em `GEMINI_API_KEY`.
- Se o venv/ambiente faltar, rode `bash setup.sh` (cria `~/.venvs/dub`, cache
  `~/.cache/dub-work`, symlink `work/`, `.env` com `chmod 600`, valida
  Python/ffmpeg/espaco, usa `requirements.lock` ou `requirements-gpu.lock`).
- Testes: `.venv/bin/python -m unittest discover -s tests`.
- Antes de alterar o projeto em si, faca um commit ou branch (ou backup
  compactado fora dele) para poder voltar atras.

## Fluxo recomendado

1. Confirme o caminho do video (aceita `C:\Users\...\video.mp4` ou
   `/mnt/c/...`; MP4, MKV, WebM, AVI, MOV, TS sao aceitos e convertidos
   automaticamente para MP4 compativel). Se precisar, rode
   `dub.py VIDEO --dry-run` para ver formato detectado, conversao, duracao e
   saida sem processar.
2. Para video novo ou mudanca de voz, faca **primeiro um trecho de teste**
   (60-90 s) e so depois o episodio inteiro. Para legenda existente, use
   `--srt` com o SRT correspondente; force o idioma com `--srt-lang pt|en` se
   a deteccao automatica parecer errada:

```bash
# teste padrao (uma voz)
.venv/bin/python dub.py "C:\Users\vitor\Downloads\VIDEO.mp4" --clip 0-60

# teste com voz masculina/feminina por pitch e fundo em 80% durante a fala
.venv/bin/python dub.py "C:\Users\vitor\Downloads\VIDEO.mp4" --clip 0-60 \
  --srt "C:\Users\vitor\Downloads\LEGENDA.srt" \
  --voice-mode gender --gender-threshold 230 --orig-volume 0.80

# teste com ajuste de fundo (default: 50% durante fala, 100% nas pausas)
.venv/bin/python dub.py "C:\Users\vitor\Downloads\VIDEO.mp4" --clip 0-60 \
  --orig-volume 0.50 --orig-gap-volume 1.0

# MKV/WebM/AVI/TS: a conversao (remux ou transcode para MP4/H.264) e automatica
.venv/bin/python dub.py "C:\Users\vitor\Downloads\EPISODIO.mkv" --clip 0-60 \
  --srt "C:\Users\vitor\Downloads\EPISODIO.en.srt" --voice-mode gender \
  --gender-threshold 230 --orig-volume 0.80
```

3. Depois de validar o trecho, rode o video inteiro (em background se demorar,
   redirecionando para um log em `/tmp` e acompanhando):

```bash
.venv/bin/python dub.py "C:\Users\vitor\Downloads\VIDEO.mp4" \
  > /tmp/dub_VIDEO.log 2>&1
```

Saidas: `C:\Users\...\VIDEO.pt-BR.mp4` + `.srt`; recortes viram
`VIDEO.pt-BR.sample-START-END.mp4` + `.srt`. Use `-o` para outro destino (precisa
terminar em `.mp4` e nao pode ser o arquivo de entrada). Tempos de referencia
(21 min, GTX 1650): ~35 min no total (transcricao 4 min, traducao 2 min, TTS
~20 min, Demucs ~3 min, mix/mux ~3 min). Um trecho de 60 s com SRT externo
leva ~2-4 min. O cache em `work/` (symlink para `~/.cache/dub-work`) retoma de
onde parou; `--force-*` refaz a etapa. Nao apague o cache sem necessidade.

## Opcoes uteis

- `--dry-run`: mostra plano (formato, estrategia passthrough/remux/transcode,
  duracao, saida, traducao, voz, fundo) sem processar.
- `--clip START-END`: testa so um trecho (ex.: `0-60`, `1:30-3:00`).
- `--srt ARQUIVO.srt`: usa uma legenda existente em vez de transcrever com
  Whisper. O pipeline le UTF-8 ou cp1252/latin-1, limpa tags de locutor/som,
  detecta o idioma (EN ou PT; force com `--srt-lang pt|en`), alinha o tempo ao
  audio do video por VAD + correlacao (escala e offset, para SRT
  atrasado/adiantado ou versoes com intro/creditos diferentes) e traduz se
  estiver em ingles; se ja estiver em pt-BR, usa o texto direto. O alinhamento
  roda contra o video completo mesmo com `--clip` e usa detector de energia por
  RMS se o VAD falhar. Fica em cache em `work/.srt_sync_<slug>.json`; confira a
  linha `SRT sync:` no log (escala, offset, score). Reexecutar sem mudar SRT,
  video ou parametros reaproveita `lines.json`.
- `--voice-mode gender`: voz feminina `pt-BR-FranciscaNeural` nas falas com
  pitch >= `--gender-threshold` (default 230 Hz; pitch via Praat com fallback
  YIN) e `--voice` (default `pt-BR-AntonioNeural`) nas demais. A deteccao roda
  antes da traducao e o Gemini recebe a dica `[female]`/`[male]` para
  concordancia de genero. Ajuste para ~200-230 Hz se houver muitas vozes
  masculinas classificadas como femininas; diminua para ~180 Hz se houver
  muitas femininas classificadas como masculinas.
- `--voice`, `--female-voice`: vozes edge-tts (so existem essas duas em pt-BR).
- `--orig-volume` e `--orig-gap-volume`: volume do fundo durante a dublagem
  (default 0.50) e nas pausas (default 1.0); `--orig-attack-ms` (150) e
  `--orig-release-ms` (350) controlam a suavidade. `--bg-volume` e alias antigo
  de `--orig-volume`. O fundo padrao (`bed`) e a trilha sem voz do Demucs;
  com `--no-demucs` (ou falha do Demucs) usa o audio original completo.
- `--no-gemini`: usa so Google Translate (frase a frase, sem encurtar falas).
- `--allow-untranslated`: permite sintetizar o texto original nas falas que
  ficarem sem traducao (default: o pipeline para com erro e lista as falas).
- `--base-rate N` (default 8), `--concurrency N` (default 4; 5+ aumenta erros
  do edge-tts), `--model` (Whisper, default `large-v3-turbo`).
- `--burn-subs` (queima legenda, re-encoda video) ou `--embed-subs` (faixa
  mov_text, copia video). Default: apenas `.srt` ao lado.
- `--force-transcribe`, `--force-translate`, `--force-tts`: refaz a etapa.
- `--list-voices`: lista vozes pt-BR do edge-tts.
- `--batch ARQUIVO`: um video por linha (vazias e `#` ignoradas), processa em
  sequencia, retoma pelo cache e segue apos falha; retorna 1 se algum falhar.
- `--clean VIDEO`: remove `work/<slug_hash>*` daquele video (pula se em uso).
- `--prune DIAS`: remove pastas de `work/` sem uso ha mais de N dias (respeita
  locks ativos).

## Fallback de modelos Gemini

Configure no `.env` (sem imprimir segredos):

```dotenv
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_MODELS=gemini-4-hydrogen,gemma-4-26b-a4b-it,gemini-3.5-flash-lite,gemini-flash-lite-latest
```

A ordem tentada e `GEMINI_MODEL`, depois `GEMINI_MODELS` (separado por
virgula/espaco), depois o default. 404 marca o modelo como indisponivel na
execucao; 429/5xx/timeout passam na hora para o proximo; se todos falharem, ha
ate 3 rodadas com pausa. Chamadas sao espacadas em ~6 s (~10 RPM). Falas que
sobrarem vao para o Google Translate; se ainda faltar, o pipeline aborta
listando as falas. Para inspecionar a ordem e testar sem dublar:
`.venv/bin/python dub.py --doctor`.

## Verificacao ao final

- O log deve terminar em `=== Concluido ===` sem `ERRO`; retries do edge-tts
  sao normais. O resumo fica em `work/<slug>_<hash>/result.json` (status,
  duracao, drift, falas, cortes, tempo total).
- Confira duracao/streams e legenda:

```bash
ffprobe -v error -show_entries format=duration:stream=codec_name,width,height,sample_rate,channels -of compact SAIDA.mp4
grep -c ' --> ' SAIDA.srt
ffmpeg -hide_banner -nostats -i SAIDA.mp4 -af volumedetect -f null - 2>&1 | grep -E 'mean_volume|max_volume'
tail -n 20 work/<slug>_<hash>/run.log
```

- Em `--voice-mode gender`, `work/<slug>_<hash>[_clip_...]/lines.json` tem
  `gender`, `f0_median` e `voice` por fala; o log mostra quantas ficaram
  femininas/masculinas. Se a classificacao parecer errada, ajuste
  `--gender-threshold` (default 230 Hz) ou caia para `--voice-mode single`.
- Com `--srt`, confira no log `SRT sync: ...` e se o trabalho foi salvo em
  `work/<slug>_<hash>_srt...`; o `.srt` de saida e gerado em pt-BR ao lado do
  MP4 (nao sobrescreve o SRT original).
- Informe ao usuario os caminhos de saida (MP4 e SRT), duracao, contagem de
  falas, vozes usadas e qualquer aviso do log.

## Problemas comuns

- **Gemini falhando**: veja `--doctor`; sem chave ou com falha total, a execucao
  cai para Google Translate (sujeito a bloqueio 429). Traducoes ja feitas ficam
  em cache; falas sem traducao apos tudo param o pipeline com erro.
- **Formato nao-MP4**: o log mostra `Formato: ... -> remuxando/convertendo`;
  nada a fazer. Entrada sem stream de video (ex.: mp3) e rejeitada com erro.
- **Sem memoria CUDA**: Whisper cai para CPU; Demucs tenta `cuda` e depois
  `cpu`. Use `--demucs-device cpu` se necessario.
- **Demucs lento/travado**: 60 s levam ~45 s em CUDA; ha timeout configuravel
  (`DUB_DEMUCS_TIMEOUT`, default 7200 s). Sem Demucs, `--no-demucs` funciona
  (fundo = original).
- **edge-tts 403/NoAudioReceived**: ha retry com backoff e timeout por chamada
  (`DUB_TTS_TIMEOUT`, default 90 s); se persistir, tente mais tarde (bloqueio
  temporario de IP).
- **SRT com duracao diferente do video (intro/creditos)**: o alinhamento
  automatico estima escala + offset; se o log mostrar score baixo ou o SRT
  tiver cortes no meio do episodio, avise o usuario e peca um SRT sincronizado
  ou ajuste manualmente os tempos.
- **Voz atrasada ou fala cortada**: o pipeline ancora cada fala no inicio
  original e nunca empilha; veja no log `cortadas` e `risco de corte`. Ajuste
  `--base-rate` ou confira se o Gemini esta ativo.
- **Execucao interrompida**: `SIGTERM`/`SIGHUP`/Ctrl+C cancelam de forma limpa
  (removem lock e temporarios); reexecute o mesmo comando para retomar pelo
  cache. Se a pasta estiver travada por lock de processo morto, o lock e
  reciclado sozinho; `--clean VIDEO` apaga o cache do video.
- **Nunca** rode comandos que leiam `.env` inteiro ou imprimam chaves; nao
  envie `.env` em backups para lugares publicos.
