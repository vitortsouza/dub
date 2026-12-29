# dub — Dublagem local gratuita (EN -> pt-BR)

Pipeline proprio para dublar videos localmente sem pagar API: aceita MP4, MKV,
WebM, AVI, MOV, TS e outros formatos (converte/remuxa automaticamente para MP4
compativel), transcricao com faster-whisper ou legenda `.srt` fornecida pelo
usuario (com alinhamento automatico de tempo e traducao se estiver em ingles),
traducao com Gemini (opcional, gratuito, com fallback de modelos e Google
Translate) ou Google Translate, voz neural do edge-tts (uma voz ou
masculina/feminina por pitch), separacao de voz/trilha com Demucs e mixagem
alinhada ao tempo original com volume dinamico do fundo. Tem cache validado,
lock de execucao, timeouts, `--dry-run`, `--batch`, `--clean`/`--prune`,
`result.json` por execucao e testes unitarios em `tests/`.
Agentes de IA devem seguir o `SKILL.md` deste projeto.

## Requisitos

- WSL (Ubuntu) com Python 3.10+ (recomendado 3.12), `ffmpeg` e `ffprobe` com
  filtro `rubberband`; `libx264` para conversao de formatos e `subtitles`
  (libass) para `--burn-subs`.
- ~5 GB livres no disco do Linux (`~/.venvs`) e ~3 GB em `~/.cache` para modelos/work.
  Videos convertidos/remuxados podem ocupar o tamanho do arquivo original em cache.
- GPU NVIDIA opcional (testado em GTX 1650 4 GB); se faltar memoria, cai para CPU.
- Internet para edge-tts (voz), Gemini/Google Translate e download dos modelos.
  Textos/legendas sao enviados a esses servicos externos; use `--no-gemini` para
  nao enviar texto ao Gemini (o Google Translate continua sendo usado).

## Instalacao

```bash
cd /mnt/c/Scripts/dub
bash setup.sh
# edite .env e cole sua GEMINI_API_KEY (gratuita em https://aistudio.google.com/apikey)
.venv/bin/python dub.py --doctor
```

O `setup.sh` valida Python 3.10+, `ffmpeg`/`ffprobe`, `rubberband`, `libx264`
e espaco livre, cria o venv em `~/.venvs/dub` (ext4, rapido; copiar torch/CUDA
para `/mnt/c` e muito lento), aponta o symlink `.venv` para ele, instala as
versoes travadas de `requirements.lock` (nucleo) ou `requirements-gpu.lock`
(quando `nvidia-smi` existe; force com `DUB_INSTALL_GPU=1`), cria o cache
`work/` em `~/.cache/dub-work` (symlink), copia `.env.example` para `.env` se
ainda nao existir e aplica `chmod 600` nele.

Sem `GEMINI_API_KEY` o pipeline funciona, mas usa Google Translate frase a frase
e nao tenta encurtar falas longas. Com a chave, a traducao fica contextual e o
Gemini reescreve falas que nao cabem no tempo. O default e o modelo gratuito
`gemini-3.5-flash-lite` (veja `GEMINI_MODEL` no `.env`). Para fallback entre
varios modelos, defina `GEMINI_MODELS=modelo1,modelo2,...` no `.env`: o
`GEMINI_MODEL` e sempre tentado primeiro; modelos com 404 sao pulados e, em
429/5xx/timeout, o proximo da lista e tentado na hora. Exemplo:
`GEMINI_MODELS=gemini-4-hydrogen,gemma-4-26b-a4b-it,gemini-3.5-flash-lite,gemini-flash-lite-latest`.

## Uso

```bash
# checagem de ambiente (ffmpeg, GPU, chave, edge-tts, vozes pt-BR)
# retorna codigo 0 se tudo critico esta OK e 1 listando os problemas
.venv/bin/python dub.py --doctor

# ver o plano (formato detectado, conversao, duracao, saida) sem processar
.venv/bin/python dub.py "C:\\Users\\vitor\\Downloads\\EP.mkv" --clip 0-90 --dry-run

# teste rapido em 90 s (valide voz, traducao e sincronia antes do episodio)
.venv/bin/python dub.py "C:\Users\vitor\Downloads\IASiP.S17E03.mp4" --clip 0-90

# teste com voz masculina/feminina por pitch (Antonio/Francisca)
.venv/bin/python dub.py "C:\Users\vitor\Downloads\IASiP.S17E03.mp4" --clip 0-60 --voice-mode gender

# usar um SRT existente (em ingles ou pt-BR); o tempo e ajustado sozinho
.venv/bin/python dub.py "C:\Users\vitor\Downloads\IASiP.S17E03.mp4" --clip 0-60 \
  --srt "C:\Users\vitor\Downloads\It's.Always.Sunny.in.Philadelphia.S17E03.en.srt" \
  --voice-mode gender -o "C:\Users\vitor\Downloads\IASiP.S17E03.pt-BR.srt-sample-0-60.mp4"

# episodio completo
.venv/bin/python dub.py "C:\Users\vitor\Downloads\IASiP.S17E03.mp4"
# saida padrao: C:\Users\vitor\Downloads\IASiP.S17E03.pt-BR.mp4 + .srt
# saida do teste: C:\Users\vitor\Downloads\IASiP.S17E03.pt-BR.sample-0-90.mp4 + .srt

# MKV/WebM/AVI/TS com SRT externo: formato e convertido/remuxado sozinho
.venv/bin/python dub.py "C:\Users\vitor\Downloads\EP05.mkv" --clip 0-60 \
  --srt "C:\Users\vitor\Downloads\EP05.en.srt" --voice-mode gender \
  --gender-threshold 230 --orig-volume 0.80

# forcar idioma do SRT (auto|pt|en) quando a heuristica errar
.venv/bin/python dub.py EP.mp4 --srt EP.srt --srt-lang pt

# processar varios videos em sequencia (um caminho por linha, # ignora)
.venv/bin/python dub.py --batch lista.txt --voice-mode gender --orig-volume 0.80

# manutencao do cache
.venv/bin/python dub.py --clean "C:\Users\vitor\Downloads\EP.mp4"
.venv/bin/python dub.py --prune 14   # apaga work/ sem uso ha mais de 14 dias

# mesmo teste com fundo em 50% durante a dublagem e 100% nas pausas (default; ajuste livre)
.venv/bin/python dub.py "C:\Users\vitor\Downloads\IASiP.S17E03.mp4" --clip 0-60 --orig-volume 0.5 --orig-gap-volume 1.0

# saida explicita
.venv/bin/python dub.py "C:\Users\vitor\Downloads\IASiP.S17E03.mp4" -o "C:\Users\vitor\Downloads\IASiP.S17E03.pt-BR.mp4"

# depois de adicionar a chave Gemini (refaz a traducao; o TTS das falas alteradas e refeito sozinho)
.venv/bin/python dub.py "C:\Users\vitor\Downloads\IASiP.S17E03.mp4" --clip 0-90 --force-translate
```

Aceita caminhos do Windows (`C:\...`) ou do WSL (`/mnt/c/...`).

## Como funciona

0. **Formato** — `dubkit/media.py` inspeciona o arquivo com `ffprobe`:
   - MP4/MOV com video H.264/HEVC/MPEG-4/AV1 em `yuv420p`/`yuvj420p`:
     usa o original (passthrough);
   - container incompativel com codec compativel (ex.: MKV H.264, AVI MPEG-4):
     `remux` rapido para `work/<slug>/source_compatible.mp4` sem re-encode do video;
   - codec/pix_fmt incompativel (VP9, WMV, MPEG-2, 10-bit): `transcode` para
     MP4 H.264 `yuv420p` (tenta `h264_nvenc` e cai para `libx264`), audio AAC;
   - entrada sem video: erro claro.
   O resultado fica em cache validado por caminho/tamanho/mtime. O recorte de
   teste (`--clip`) e `--burn-subs` normalizam `yuv420p` e dimensoes pares.
   A saida (`-o` ou padrao) precisa ser `.mp4` e diferente do arquivo de entrada.
1. **Falas** — por padrao, transcricao com `faster-whisper` (default
   `large-v3-turbo`) com timestamps por palavra e VAD; as palavras sao agrupadas
   em frases de ate ~9 s (quebra em pontuacao, pausas e virgulas). Com `--srt`,
   a transcricao e substituida pelo SRT indicado: `dubkit/srt.py` limpa tags
   (`[locutor]`, `[som]`, hifens, notas musicais), junta cues muito proximas,
   detecta o idioma (heuristica EN/PT) e alinha o tempo ao audio do video com
   VAD Silero + correlacao cruzada, estimando escala e offset lineares
   (`video = escala * srt + offset`) — funciona para SRT atrasado/adiantado e
   para versoes com intro/creditos diferentes. O alinhamento e feito contra o
   video completo mesmo com `--clip` e fica em cache em
   `work/.srt_sync_<slug>.json`; o log mostra escala, offset e score.
2. **Traducao** — lotes de 50 falas com contexto vizinho via Gemini,
   espacados em ~6 s para respeitar o limite gratuito (~10 req/min). Lotes que
   falham sao repetidos (2 rodadas) e o progresso e salvo a cada lote em
   `lines.json` com porcentagem e ETA no log; falas que ainda ficarem sem
   traducao vao para o Google Translate e, se persistirem, o pipeline para com
   erro listando as falas (use `--allow-untranslated` para sintetizar o texto
   original). A lista de modelos e `GEMINI_MODEL` seguido de `GEMINI_MODELS`
   (fallback); 404 aposenta o modelo, 429/5xx/timeout passa para o proximo e,
   se todos falharem na rodada, tenta de novo com pausa. Se o SRT fornido
   estiver em pt-BR (ou `--srt-lang pt`), esta etapa e pulada; se estiver em
   ingles, o texto do SRT e traduzido normalmente. No modo `--voice-mode
   gender` a deteccao de pitch roda antes da traducao e o Gemini recebe a
   dica `[female]`/`[male]` para concordancia de genero.
3. **Voz** — `edge-tts` (vozes neurais pt-BR: `pt-BR-AntonioNeural` e
   `pt-BR-FranciscaNeural`) com sintese concorrente, retry e cache por
   (texto, voz, rate). Falas que comecam < 0,5 s depois da anterior sao fundidas
   na transcricao. Com `--voice-mode gender`, o pitch (F0 via Praat
   `parselmouth`, com fallback YIN) de cada fala e medido no stem vocal do
   Demucs (44,1 kHz -> 16 kHz mono): F0 mediana >= `--gender-threshold`
   (default 230 Hz, pois vozes masculinas nao graves passam de 165 Hz) usa
   Francisca; o resto usa a voz principal (Antonio). Falas sem pitch confiavel
   herdam o genero do vizinho. A traducao ainda nao recebe dica de genero
   (concordancia pode sair no masculino). Cada fala e medida contra a janela
   ate a proxima fala e ajustada em cascata:
   - rate base +8% em todas;
   - se estourar > 1.38x, Gemini reescreve a fala mais curta (1 nova sintese);
   - se ainda estourar > 1.30x, re-sintetiza com rate nativo maior (ate +50%);
   - residual via `rubberband` ate 1.35x (1.65x para falas de ate 1 s);
   - so corta com fade se ainda sobrar (raro).
   Cada fala e ancorada no **inicio original**, nunca empilhada; o log final
   mostra quantas foram encurtadas/aceleradas/cortadas e a maior relacao
   duracao/janela.
4. **Trilha e mixagem** — `Demucs` (`htdemucs --two-stems vocals`) remove a voz
   original e mantem musica/risadas (modo `bed`, padrao). Um envelope explicito
   gerado pelos tempos reais das falas dubladas mantem o fundo em
   `--orig-volume` (default 0.50) durante a dublagem e sobe para
   `--orig-gap-volume` (default 1.0) nas pausas, com ataque/release (default
   150/350 ms) e pausas < 280 ms fundidas para nao bombear. Sem Demucs (ou se
   ele falhar), o audio original completo vira o fundo com o mesmo envelope.
   `loudnorm` (-16 LUFS) no final, com a duracao ancorada na do video
   (`apad` + `atrim`) para nao haver drift.
5. **Saida** — legenda `.srt` (pt-BR) ao lado do MP4; video copiado sem
   re-encode (`-c:v copy`), audio AAC 192 kbps. Opcoes `--embed-subs` ou
   `--burn-subs`. O resumo da execucao vai para `work/<slug>/result.json`
   (status, duracao, drift, falas, cortes, tempo total; tambem gravado em
   falha/cancelamento).

Tudo e retomavel: `work/<slug>_<hash8>/` (symlink para `~/.cache/dub-work`)
guarda `lines.json`, `lines_meta.json`/`srt_source.json`/`source_compat.json`
(validacao de cache por origem e parametros), `source_compatible.mp4`, clipes
`tts/*.mp3`, trilha separada, WAVs intermediarios, `run.log` (anterior em
`run.prev.log`) e `result.json`. Um `.lock` por pasta impede duas execucoes
simultaneas no mesmo video. Use `--force-*` para refazer etapas,
`--clean VIDEO` para apagar o cache daquele video ou `--prune DIAS` para podar
pastas antigas. O `.srt` e o `.mp4` finais sao gravados ao lado do video
original.

## Flags principais

| Flag | Efeito |
| --- | --- |
| `--clip START-END` | Processa so o trecho (ex.: `0-90`, `0:30-2:00`). |
| `--srt ARQUIVO.srt` | Usa um SRT existente em vez de transcrever; alinha tempo automaticamente e traduz se estiver em ingles. |
| `--srt-lang auto\|pt\|en` | Forca o idioma do SRT (default `auto`: heuristica por texto). |
| `-o/--output` | MP4 de saida. |
| `--voice` | Voz edge-tts principal/masculina (default `pt-BR-AntonioNeural`). |
| `--voice-mode single\|gender` | `single` (default) usa uma voz; `gender` usa Francisca nas falas femininas. |
| `--female-voice` | Voz feminina (default `pt-BR-FranciscaNeural`). |
| `--gender-threshold HZ` | Limiar de F0 entre masculino/feminino (default 230 Hz). |
| `--list-voices` | Lista vozes pt-BR disponiveis. |
| `--model` | Modelo Whisper (default `large-v3-turbo`; ex.: `medium`, `small`). |
| `--device auto\|cuda\|cpu` | Device do Whisper. |
| `--base-rate N` | Rate base do edge-tts em % (default 8). |
| `--concurrency N` | Chamadas simultaneas ao edge-tts (default 4; 5+ aumenta erros 1006). |
| `--no-gemini` | Ignora a chave e usa so Google Translate. |
| `--allow-untranslated` | Permite sintetizar o texto original nas falas que ficarem sem traducao (default: aborta com erro). |
| `--no-demucs` | Nao separa trilha; usa o audio original completo como fundo (com o envelope). |
| `--demucs-device auto\|cuda\|cpu` | Device do Demucs. |
| `--orig-volume V` | Volume do fundo durante a dublagem (default 0.50). |
| `--orig-gap-volume V` | Volume do fundo nas pausas (default 1.0). |
| `--orig-attack-ms` / `--orig-release-ms` | Tempo de descida/subida do fundo (default 150/350 ms). |
| `--bg-volume` | Alias antigo de `--orig-volume` (se ambos forem passados, `--orig-volume` vence). |
| `--burn-subs` / `--embed-subs` | Queima / embute a legenda no MP4. |
| `--force-transcribe` / `--force-translate` / `--force-tts` | Refaz a etapa. |
| `--dry-run` | Mostra plano (formato, conversao, duracao, saida) sem processar. |
| `--batch ARQUIVO` | Processa varios videos (um por linha) em sequencia, retomando pelo cache. |
| `--clean VIDEO` | Remove as pastas de cache de trabalho daquele video. |
| `--prune DIAS` | Remove pastas de cache sem uso ha mais de N dias (respeita locks). |
| `--doctor` | Diagnostico do ambiente; codigo 0 se critico OK, 1 listando problemas. |

Variaveis aceitas no `.env`: `GEMINI_API_KEY`, `GEMINI_MODEL` (default
`gemini-3.5-flash-lite`), `GEMINI_MODELS` (lista de fallback separada por
virgula/espaco), `DUB_MODEL`, `DUB_VOICE`, `DUB_BASE_RATE`, `DUB_CONCURRENCY`,
`DUB_TRANSCODE_TIMEOUT`, `DUB_DEMUCS_TIMEOUT`, `DUB_MUX_TIMEOUT`,
`DUB_TTS_TIMEOUT` (todos em segundos) e `DUB_INSTALL_GPU=1` (usado pelo
`setup.sh`).

Vozes pt-BR disponiveis hoje no edge-tts: `pt-BR-AntonioNeural` (masculina,
default) e `pt-BR-FranciscaNeural` (feminina). Confirme com `--list-voices`.

## Solucao de problemas

- **`edge-tts` com 403 / NoAudioReceived**: ha retry com backoff; se a Microsoft
  bloquear o IP temporariamente, tente de novo mais tarde ou outra rede.
- **Formato nao-MP4 (MKV/WebM/AVI/TS)**: o pipeline detecta e remuxa/converte
  sozinho; o log mostra `Formato: ... -> remuxando/convertendo`. Para conferir
  antes use `--dry-run`. Se a conversao for longa, o cache fica em
  `work/<slug>_<hash>/source_compatible.mp4` e e reutilizado.
- **`--doctor` retorna 1**: leia a linha `RESULTADO: FALHA` com a lista
  (ffmpeg/ffprobe, `rubberband`, `libx264`, `subtitles`, modulos, edge-tts).
- **Erro de lock**: outra execucao esta usando o mesmo video (PID no `.lock`);
  aguarde ou use `--clean`/remova o `.lock` se o processo tiver morrido.
- **Cache nao reaproveitado**: o cache e invalidado quando video, SRT, modelo,
  idioma, device ou `--clip` mudam; o log explica o motivo (`Cache: ... mudaram`).
- **Falha de traducao**: falas sem traducao depois do Gemini vao para o Google;
  se ainda faltar alguma o pipeline para com a lista de falas (rode de novo para
  tentar so elas ou use `--allow-untranslated`).
- **CUDA sem memoria**: o Whisper cai sozinho para CPU int8; o Demucs tenta
  `cuda` e depois `cpu`. Feche jogos/apps usando a GPU ou use `--demucs-device cpu`.
- **Traducao sem Gemini**: veja `--doctor`; chave invalida cai para Google
  automaticamente (sujeito a bloqueio temporario por IP). Depois de corrigir a
  chave, rode de novo: apenas as falas sem traducao sao refeitas (ou use
  `--force-translate`).
- **Lentidao em subprocessos**: o bootstrap CUDA poe libs NVIDIA no
  `LD_LIBRARY_PATH`; `utils.clean_env()` remove isso dos subprocessos
  (ffmpeg/ffprobe/demucs) — sem isso cada `ffmpeg` levava ~5 s para iniciar.
- **Risadas ou fundo baixo demais**: ajuste `--orig-volume` (durante a fala,
  default 0.50) e `--orig-gap-volume` (pausas, default 1.0); ex.:
  `--orig-volume 0.35 --orig-gap-volume 0.9`.
  O Demucs pode levar parte das risadas para o stem de voz; compare com
  `--no-demucs` (fundo = audio original completo, voz em ingles audivel).
- **Fallback de modelos Gemini**: edite `.env` com
  `GEMINI_MODELS=modelo1,modelo2,...` (ou passe `GEMINI_MODELS` no ambiente).
  `--doctor` mostra a ordem completa e qual modelo respondeu. Se um modelo der
  404 ele fica marcado como indisponivel na execucao; 429/5xx/timeout tentam o
  proximo; se todos falharem, ha novas rodadas com pausa.
- **Voz feminina trocada**: o `--voice-mode gender` depende de pitch; veja no
  log a contagem de femininas/masculinas e os `f0_median` em `lines.json`.
  O default agora e 230 Hz (vozes masculinas nao graves podem passar de 165 Hz).
  Se ainda houver vozes masculinas virando femininas, suba `--gender-threshold`
  (ex.: 200) ou use `--voice-mode single`.
- **SRT desalinhado ou com duracao diferente do video**: o pipeline estima
  escala e offset automaticamente contra o audio do video; confira no log
  `SRT sync:` (escala, offset, score vs baseline). Para versoes com cortes
  diferentes no meio (nao so intro/creditos), a escala linear pode nao bastar.
- **SRT em pt-BR**: e usado como traducao final, sem chamar Gemini/Google; em
  ingles, e traduzido como as falas transcritas.
- **Sincronia**: o teste `--clip 0-90` mostra no log quantas falas foram
  aceleradas/encurtadas/cortadas; se houver muitas falas com corte, aumente
  `--base-rate` (ex.: 8) ou verifique se o Gemini esta ativo.

## Limitacoes

- `--voice-mode gender` usa pitch (nao diarizacao): pode errar em criancas,
  sussurros, gritos ou vozes sobrepostas; so ha duas vozes pt-BR no edge-tts.
- A dica de genero (`[female]`/`[male]`) so chega ao Gemini no modo gender e
  depende do pitch; no Google Translate a concordancia ainda pode sair no
  masculino.
- O encurtamento de falas longas e a traducao contextual dependem do Gemini.
- Video convertido/remuxado e copiado para o cache (`~/.cache/dub-work`), o que
  usa espaco em disco proporcional ao arquivo original.
- O alinhamento automatico de SRT assume deslocamento + escala linear (intro ou
  creditos diferentes); edicoes com cortes no meio do episodio podem exigir
  ajuste manual do SRT antes.
- Uso pessoal apenas para conteudo que voce tem direito de processar.
