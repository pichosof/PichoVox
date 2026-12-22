# Inferência local por arquivo

## Instalação e modelos

O provisionamento é uma etapa explícita que usa Python 3.12 e baixa somente os arquivos permitidos no [catálogo](../models/manifest.json). As revisões são fixadas e os downloads são comparados com o tamanho e SHA-256 LFS ou hash de objeto Git publicados pelo Hugging Face. Os modelos Marian são convertidos localmente para CTranslate2 INT8. Cada diretório contém `verified.json` com as revisões, tamanhos e SHA-256 efetivamente calculados. Os arquivos grandes permanecem em `models/artifacts/` (ignorado pelo Git).

```powershell
.\scripts\provision-models.ps1
# Alternativa com bibliotecas CUDA para reconhecimento e revisão
.\scripts\provision-models.ps1 -Cuda
```

| Etapa | Implementação |
|---|---|
| Detecção de fala (VAD) | Silero ONNX incluído no pacote Faster Whisper 1.2.1 |
| Reconhecimento (ASR) | Faster Whisper Tiny, Base ou Small multilíngue |
| Tradução (MT) | OPUS-MT PT→EN e EN→PT (`>>pob<<`) com CTranslate2 INT8 em CPU |
| Síntese (TTS) | Piper 1.9.2 em CPU com as vozes `en_US-joe-medium` e `pt_BR-cadu-medium`. Os arquivos `MODEL_CARD` acompanham as vozes. |

O PyTorch CPU é dependência do provisionamento para a conversão dos pesos originais. O motor usa CTranslate2 e ONNX Runtime para a inferência.

As bibliotecas CUDA opcionais ficam na `.tools/inference` (cuBLAS 12.9.2.10, cuDNN 9.29.0.40 e NVRTC 12.9.86), sem instalação de um novo driver NVIDIA. O PyAV está fixado em 15.1.0 devido a uma incompatibilidade verificada na API de decodificação da versão 19.1.0 com Faster Whisper 1.2.1.

## Traduzir arquivo WAV

```powershell
$dotnet = '.\.tools\dotnet\dotnet.exe'
& $dotnet run --project src/PichoVox.Cli -c Release -- translate-file --input 'entrada.wav' --output 'traduzido.wav' --direction pt-en --model small --device auto
```

Use `--direction en-pt` para o sentido contrário. O modo `cascade` é o padrão e fornece a transcrição e tradução. `--mode whisper-translate` compara a tradução nativa do Whisper para inglês.

`--device auto` tenta CUDA com `int8_float16`, faz uma inferência de aquecimento e usa CPU INT8 de forma explícita em caso de falha de CUDA. `--device cpu` e `--device cuda` selecionam um recurso diretamente. `--compute` permite experimentar as precisões suportadas. A resposta JSON inclui perfil real, motivo de fallback, duração, RTF e tempos das etapas. O comando recebe somente caminhos locais WAV PCM de até 300 segundos, recusa substituir arquivos existentes e deixa a saída ausente se o VAD não detectar fala.

## Worker persistente

O processo Python permanece ativo enquanto o cliente executa solicitações. O protocolo JSON por stdin/stdout v1 usa um handshake `hello`, `initialize`, `translate` e `shutdown`. As mensagens têm ID, versão, resposta estruturada e limite de 64 KiB. O cliente encerra o processo em cancelamento ou timeout. Os caminhos WAV são explícitos e nenhum buffer PCM é enviado pelo JSON. A [tradução ao vivo](live-setup.md) usa o modo binário pelo mesmo par de canais do subprocesso, com cabeçalho JSON e PCM delimitado por tamanho.

O ambiente de inferência define `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, carrega somente diretórios previamente verificados e bloqueia conexões Python por audit hook. Não há provisionamento implícito durante a tradução. O texto resultante é disponibilizado na resposta local, sem logs persistentes de conteúdo do usuário. A saída WAV é criada apenas no caminho expressamente solicitado.

## Testes e benchmarks

```powershell
$python = '.\.tools\inference\Scripts\python.exe'
& $python -m pytest tests/inference -q
& $python workers/inference-python/benchmark.py --profiles tiny:cpu:int8 base:cpu:int8 small:cpu:int8 --compare-whisper
& $python workers/inference-python/benchmark.py --profiles small:cuda:int8_float16 small:cuda:float16 --compare-whisper
```

Os benchmarks geram WAVs sintéticos autorizados a partir das frases versionadas em `tests/inference/fixtures.json`, arquivos de saída, JSON, CSV e relatório Markdown em `benchmarks/local/<data-hora>`. As frases são iguais entre perfis no mesmo benchmark. Os tempos medem as etapas da tradução após o carregamento/aquecimento e não incluem transporte ao cabo, segmentação ao vivo ou reprodução. A VRAM corresponde ao uso global medido via `nvidia-smi`. O RSS refere-se ao processo Python.
