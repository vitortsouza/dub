---
name: dub-videos
description: Dubla videos EN->pt-BR localmente no projeto C:\Scripts\dub (WSL) usando faster-whisper ou SRT fornecido (com alinhamento automatico de tempo e traducao) + Gemini/Google Translate + edge-tts + Demucs, com mixagem alinhada e opcao de voz masculina/feminina por pitch (Praat). Use quando o usuario indicar um video para dublar, gerar legenda pt-BR, usar um .srt existente, testar um trecho ou ajustar volumes do fundo.
---

# Dublar videos (projeto C:\Scripts\dub)

Pipeline local e gratuito. No WSL o projeto fica em `/mnt/c/Scripts/dub`.
Sempre rode a partir dessa pasta usando `.venv/bin/python` (symlink para
`/home/vitor/.venvs/dub`). Saida padrao: ao lado do video de entrada.

## Preparacao

```bash
cd /mnt/c/Scripts/dub
.venv/bin/python dub.py --doctor
```

- O `--doctor` confere ffmpeg/ffprobe, CUDA, modelos, edge-tts e a chave Gemini
  (mostra apenas se existe e o tamanho, nunca o valor). Ele tambem testa o
  Gemini e mostra a ordem de modelos.
- **Nunca** leia, imprima ou exponha `.env` (use apenas `grep -oE '^[A-Z_]+=' .env`
  se precisar conferir nomes de variaveis). A chave fica em `GEMINI_API_KEY`.
- Se o venv/ambiente faltar, rode `bash setup.sh` (cria `~/.venvs/dub`, cache
  `~/.cache/dub-work`, symlink `work/` e `.env` a partir de `.env.example`).
- Antes de alterar o projeto em si: faca backup compactado fora dele
  (`tar --exclude='.venv' --exclude='work' --exclude='__pycache__' ...`) porque
  nao e repositorio git.

## Fluxo recomendado

1. Confirme o caminho do video (aceita `C:\Users\...\video.mp4` ou
   `/mnt/c/...`). Descubra a duracao com `ffprobe` se precisar dimensionar o
   tempo.
2. Para video novo ou mudanca de voz, faca **primeiro um trecho de teste**
   (60-90 s) e so depois o episodio inteiro:

```bash
# teste padrao (uma voz)
.venv/bin/python dub.py "C:\Users\vitor\Downloads\VIDEO.mp4" --clip 0-60

# teste com voz masculina/feminina por pitch (Antonio/Francisca)
.venv/bin/python dub.py "C:\Users\vitor\Downloads\VIDEO.mp4" --clip 0-60 --voice-mode gender

# usar um SRT existente (em ingles ou pt-BR); tempo e idioma sao detectados
.venv/bin/python dub.py "C:\Users\vitor\Downloads\VIDEO.mp4" --clip 0-60 \
  --srt "C:\Users\vitor\Downloads\LEGENDA.srt"

# teste com ajuste de fundo (default: 50% durante fala, 100% nas pausas)
.venv/bin/python dub.py "C:\Users\vitor\Downloads\VIDEO.mp4" --clip 0-60 \
  --orig-volume 0.50 --orig-gap-volume 1.0
```

3. Depois de validar o trecho, rode o video inteiro (em background se demorar,
   redirecionando para um log em `/tmp` e acompanhando):

```bash
.venv/bin/python dub.py "C:\Users\vitor\Downloads\VIDEO.mp4" \
  > /tmp/dub_VIDEO.log 2>&1
```

Saidas: `C:\Users\...\VIDEO.pt-BR.mp4` + `.srt`; recortes viram
`VIDEO.pt-BR.sample-START-END.mp4` + `.srt`. Use `-o` para outro destino.
Tempos de referencia (21 min, GTX 1650): ~35 min no total (transcricao 4 min,
traducao 2 min, TTS ~20 min, Demucs ~3 min, mix/mux ~3 min). O cache em
`work/` (symlink para `~/.cache/dub-work`) retoma de onde parou; `--force-*`
refaz a etapa. Nao apague o cache sem necessidade.

## Opcoes uteis

- `--clip START-END`: testa so um trecho (ex.: `0-60`, `1:30-3:00`).
- `--srt ARQUIVO.srt`: usa uma legenda existente em vez de transcrever com
  Whisper. O pipeline limpa tags de locutor/som, detecta o idioma (EN ou PT),
  alinha o tempo ao audio do video por VAD + correlacao (escala e offset, para
  SRT atrasado/adiantado ou versoes com intro/creditos diferentes) e traduz se
  estiver em ingles; se ja estiver em pt-BR, usa o texto direto. O alinhamento
  roda contra o video completo mesmo com `--clip` e fica em cache em
  `work/.srt_sync_<slug>.json`; confira a linha `SRT sync:` no log (escala,
  offset, score). Reexecutar sem mudar o SRT/video reaproveita `lines.json` no
  work `work/<slug>_srt[_clip_...]`. Ofereca `--srt` quando o usuario tiver
  uma legenda baixada (ex.: `.en.srt` ou `.pt-BR.srt`).
- `--voice-mode gender`: voz feminina `pt-BR-FranciscaNeural` nas falas com
  pitch >= `--gender-threshold` (default 220 Hz; pitch via Praat com fallback
  YIN) e `--voice` (default `pt-BR-AntonioNeural`) nas demais. Ajuste para
  ~200–220 Hz se houver muitas vozes masculinas classificadas como femininas;
  diminua para ~180 Hz se houver muitas femininas classificadas como masculinas.
  A traducao ainda nao tem concordancia de genero.
- `--voice`, `--female-voice`: vozes edge-tts (so existem essas duas em pt-BR).
- `--orig-volume` e `--orig-gap-volume`: volume do fundo durante a dublagem
  (default 0.50) e nas pausas (default 1.0); `--orig-attack-ms` (150) e
  `--orig-release-ms` (350) controlam a suavidade. `--bg-volume` e alias antigo
  de `--orig-volume`. O fundo padrao (`bed`) e a trilha sem voz do Demucs;
  com `--no-demucs` (ou falha do Demucs) usa o audio original completo.
- `--no-gemini`: usa so Google Translate (frase a frase, sem encurtar falas).
- `--base-rate N` (default 8), `--concurrency N` (default 4; 5+ aumenta erros
  do edge-tts), `--model` (Whisper, default `large-v3-turbo`).
- `--burn-subs` (queima legenda, re-encoda video) ou `--embed-subs` (faixa
  mov_text, copia video). Default: apenas `.srt` ao lado.
- `--force-transcribe`, `--force-translate`, `--force-tts`: refaz a etapa.
- `--list-voices`: lista vozes pt-BR do edge-tts.

## Fallback de modelos Gemini

Configure no `.env` (sem imprimir segredos):

```dotenv
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_MODELS=gemini-4-hydrogen,gemma-4-26b-a4b-it,gemini-3.5-flash-lite,gemini-flash-lite-latest
```

A ordem tentada e `GEMINI_MODEL`, depois `GEMINI_MODELS` (separado por
virgula/espaco), depois o default. 404 marca o modelo como indisponivel na
execucao; 429/5xx/timeout passam na hora para o proximo; se todos falharem, ha
ate 3 rodadas com pausa. Chamadas sao espacadas em ~6 s (~10 RPM). Para
inspecionar a ordem e testar sem dublar: `.venv/bin/python dub.py --doctor`.

## Verificacao ao final

- O log deve terminar em `=== Concluido ===` sem `ERRO`; retries do edge-tts
  sao normais.
- Confira duracao/streams e legenda:

```bash
ffprobe -v error -show_entries format=duration:stream=codec_name,width,height,sample_rate,channels -of compact SAIDA.mp4
grep -c ' --> ' SAIDA.srt
ffmpeg -hide_banner -nostats -i SAIDA.mp4 -af volumedetect -f null - 2>&1 | grep -E 'mean_volume|max_volume'
tail -n 20 work/<slug>/run.log
```

- Em `--voice-mode gender`, `work/<slug>_clip_.../lines.json` (ou
  `work/<slug>/lines.json`) tem `gender`, `f0_median` e `voice` por fala;
  o log mostra quantas ficaram femininas/masculinas. Se a classificacao
  parecer errada, ajuste `--gender-threshold` (default 220 Hz) ou caia para
  `--voice-mode single`.
- Com `--srt`, confira no log `SRT sync: escala=... offset=...s score=...` e se
  o trabalho foi salvo em `work/<slug>_srt...`; o `.srt` de saida e gerado em
  pt-BR ao lado do MP4 (nao sobrescreve o SRT original).
- Informe ao usuario os caminhos de saida (MP4 e SRT), duracao, contagem de
  falas, vozes usadas e qualquer aviso do log.

## Problemas comuns

- **Gemini falhando**: veja `--doctor`; sem chave ou com falha total, a execucao
  cai para Google Translate (sujeito a bloqueio 429) — nesse caso a traducao
  pode ficar literal e sem encurtamento. Traducoes ja feitas ficam em cache.
- **Sem memoria CUDA**: Whisper cai para CPU; Demucs tenta `cuda` e depois
  `cpu`. Use `--demucs-device cpu` se necessario.
- **Demucs lento/travado**: 60 s levam ~45 s em CUDA; o audio original fica
  intacto. Sem Demucs, `--no-demucs` funciona (fundo = original).
- **edge-tts 403/NoAudioReceived**: ha retry com backoff; se persistir, tente
  mais tarde (bloqueio temporario de IP).
- **SRT com duracao diferente do video (intro/creditos)**: o alinhamento
  automatico estima escala + offset; se o log mostrar score baixo ou o SRT
  tiver cortes no meio do episodio, avise o usuario e peca um SRT sincronizado
  ou ajuste manualmente os tempos.
- **Voz atrasada ou fala cortada**: o pipeline ancora cada fala no inicio
  original e nunca empilha; veja no log `cortadas` e `risco de corte`. Ajuste
  `--base-rate` ou confira se o Gemini esta ativo.
- **Nunca** rode comandos que leiam `.env` inteiro ou imprimam chaves; nao
  envie `.env` em backups para lugares publicos.
