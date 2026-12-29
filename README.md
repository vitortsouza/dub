# dub — Dublagem local gratuita (EN -> pt-BR)

Pipeline proprio para dublar videos localmente sem pagar API: transcricao com
faster-whisper ou legenda `.srt` fornecida pelo usuario (com alinhamento
automatico de tempo e traducao se estiver em ingles), traducao com Gemini
(opcional, gratuito, com fallback de modelos) ou Google Translate, voz neural
do edge-tts (uma voz ou masculina/feminina por pitch), separacao de voz/trilha
com Demucs e mixagem alinhada ao tempo original com volume dinamico do fundo.
Agentes de IA devem seguir o `SKILL.md` deste projeto.

## Requisitos

- WSL (Ubuntu) com Python 3.12, `ffmpeg` e `ffprobe` (com filtro `rubberband`).
- ~5 GB livres no disco do Linux (`~/.venvs`) e ~3 GB em `~/.cache` para modelos/work.
- GPU NVIDIA opcional (testado em GTX 1650 4 GB); se faltar memoria, cai para CPU.
- Internet para edge-tts (voz), Gemini/Google Translate e download dos modelos.

## Instalacao

```bash
cd /mnt/c/Scripts/dub
bash setup.sh
# edite .env e cole sua GEMINI_API_KEY (gratuita em https://aistudio.google.com/apikey)
.venv/bin/python dub.py --doctor
```

O `setup.sh` cria o venv em `~/.venvs/dub` (ext4, rapido; copiar torch/CUDA para
`/mnt/c` e muito lento), aponta o symlink `.venv` para ele, instala
`requirements.txt`, cria o cache `work/` em `~/.cache/dub-work` (symlink) e
copia `.env.example` para `.env` se ainda nao existir.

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
.venv/bin/python dub.py --doctor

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

# mesmo teste com fundo em 50% durante a dublagem e 100% nas pausas (default; ajuste livre)
.venv/bin/python dub.py "C:\Users\vitor\Downloads\IASiP.S17E03.mp4" --clip 0-60 --orig-volume 0.5 --orig-gap-volume 1.0

# saida explicita
.venv/bin/python dub.py "C:\Users\vitor\Downloads\IASiP.S17E03.mp4" -o "C:\Users\vitor\Downloads\IASiP.S17E03.pt-BR.mp4"

# depois de adicionar a chave Gemini (refaz a traducao; o TTS das falas alteradas e refeito sozinho)
.venv/bin/python dub.py "C:\Users\vitor\Downloads\IASiP.S17E03.mp4" --clip 0-90 --force-translate
```

Aceita caminhos do Windows (`C:\...`) ou do WSL (`/mnt/c/...`).

## Como funciona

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
   `lines.json`; Google Translate so e usado sem chave Gemini (e pode ser
   bloqueado por excesso de requisicoes). A lista de modelos e `GEMINI_MODEL`
   seguido de `GEMINI_MODELS` (fallback); 404 aposenta o modelo, 429/5xx/
   timeout passa para o proximo e, se todos falharem na rodada, tenta de novo
   com pausa. Se o SRT fornido estiver em pt-BR, esta etapa e pulada; se
   estiver em ingles, o texto do SRT e traduzido normalmente.
3. **Voz** — `edge-tts` (vozes neurais pt-BR: `pt-BR-AntonioNeural` e
   `pt-BR-FranciscaNeural`) com sintese concorrente, retry e cache por
   (texto, voz, rate). Falas que comecam < 0,5 s depois da anterior sao fundidas
   na transcricao. Com `--voice-mode gender`, o pitch (F0 via Praat
   `parselmouth`, com fallback YIN) de cada fala e medido no stem vocal do
   Demucs (44,1 kHz -> 16 kHz mono): F0 mediana >= `--gender-threshold`
   (default 220 Hz, pois vozes masculinas nao graves passam de 165 Hz) usa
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
   `loudnorm` (-16 LUFS) no final.
5. **Saida** — legenda `.srt` (pt-BR) ao lado do MP4; video copiado sem
   re-encode (`-c:v copy`), audio AAC 192 kbps. Opcoes `--embed-subs` ou
   `--burn-subs`.

Tudo e retomavel: `work/<video>/` (symlink para `~/.cache/dub-work`) guarda
`lines.json`, clipes `tts/*.mp3`, trilha separada e WAVs intermediarios. Apague
a pasta ou use `--force-*` para refazer etapas. O `.srt` e o `.mp4` finais sao
gravados ao lado do video original.

## Flags principais

| Flag | Efeito |
| --- | --- |
| `--clip START-END` | Processa so o trecho (ex.: `0-90`, `0:30-2:00`). |
| `--srt ARQUIVO.srt` | Usa um SRT existente em vez de transcrever; alinha tempo automaticamente e traduz se estiver em ingles. |
| `-o/--output` | MP4 de saida. |
| `--voice` | Voz edge-tts principal/masculina (default `pt-BR-AntonioNeural`). |
| `--voice-mode single\|gender` | `single` (default) usa uma voz; `gender` usa Francisca nas falas femininas. |
| `--female-voice` | Voz feminina (default `pt-BR-FranciscaNeural`). |
| `--gender-threshold HZ` | Limiar de F0 entre masculino/feminino (default 220 Hz). |
| `--list-voices` | Lista vozes pt-BR disponiveis. |
| `--model` | Modelo Whisper (default `large-v3-turbo`; ex.: `medium`, `small`). |
| `--device auto\|cuda\|cpu` | Device do Whisper. |
| `--base-rate N` | Rate base do edge-tts em % (default 8). |
| `--concurrency N` | Chamadas simultaneas ao edge-tts (default 4; 5+ aumenta erros 1006). |
| `--no-gemini` | Ignora a chave e usa so Google Translate. |
| `--no-demucs` | Nao separa trilha; usa o audio original completo como fundo (com o envelope). |
| `--demucs-device auto\|cuda\|cpu` | Device do Demucs. |
| `--orig-volume V` | Volume do fundo durante a dublagem (default 0.50). |
| `--orig-gap-volume V` | Volume do fundo nas pausas (default 1.0). |
| `--orig-attack-ms` / `--orig-release-ms` | Tempo de descida/subida do fundo (default 150/350 ms). |
| `--bg-volume` | Alias antigo de `--orig-volume` (se ambos forem passados, `--orig-volume` vence). |
| `--burn-subs` / `--embed-subs` | Queima / embute a legenda no MP4. |
| `--force-transcribe` / `--force-translate` / `--force-tts` | Refaz a etapa. |
| `--doctor` | Diagnostico do ambiente. |

Variaveis aceitas no `.env`: `GEMINI_API_KEY`, `GEMINI_MODEL` (default
`gemini-3.5-flash-lite`), `GEMINI_MODELS` (lista de fallback separada por
virgula/espaco), `DUB_MODEL`, `DUB_VOICE`, `DUB_BASE_RATE`, `DUB_CONCURRENCY`.

Vozes pt-BR disponiveis hoje no edge-tts: `pt-BR-AntonioNeural` (masculina,
default) e `pt-BR-FranciscaNeural` (feminina). Confirme com `--list-voices`.

## Solucao de problemas

- **`edge-tts` com 403 / NoAudioReceived**: ha retry com backoff; se a Microsoft
  bloquear o IP temporariamente, tente de novo mais tarde ou outra rede.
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
  O default agora e 220 Hz (vozes masculinas nao graves podem passar de 165 Hz).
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
- A traducao ainda nao recebe o genero do falante (concordancia pode sair no
  masculino em falas femininas).
- O encurtamento de falas longas e a traducao contextual dependem do Gemini.
- O alinhamento automatico de SRT assume deslocamento + escala linear (intro ou
  creditos diferentes); edicoes com cortes no meio do episodio podem exigir
  ajuste manual do SRT antes.
- Uso pessoal apenas para conteudo que voce tem direito de processar.
