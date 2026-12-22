# ADR 002 — Processo local persistente

Decisão implementada para arquivo e áudio ao vivo.

O processo .NET controla captura, reprodução e interação. O subprocesso Python carrega os modelos uma vez por execução. Na chamada, as duas direções compartilham os pesos e mantêm estados separados de detecção de voz, reconhecimento e tradução. A comunicação usa stdin e stdout, sem abrir porta de rede. O canal de erro fica disponível para o progresso da inicialização.

| Modo | Transporte | Limites |
|---|---|---|
| Arquivo | JSON por linha com versão, ID e caminhos locais explícitos | 64 KiB por mensagem |
| Ao vivo | Prefixo de oito bytes com dois tamanhos em little-endian, cabeçalho JSON e PCM binário | 64 KiB para o cabeçalho e 2 MiB para o áudio |

A CLI confirma a versão no `hello`, verifica a capacidade `binary-stream-v1` para o modo ao vivo e serializa os pedidos. Cada fluxo tem sequência própria. Há cancelamento e limites de espera para encerrar o processo se ele parar de responder.

O núcleo Rust é uma biblioteca dinâmica acessada pelo processo Python via ABI C. O reconhecedor Nemotron fornece texto incremental, enquanto os tradutores Marian e as vozes Piper rodam em CPU. Com os modelos disponíveis, Whisper Small pode revisar trechos sensíveis na GPU. Essa divisão permite usar a mesma implementação de tradução e síntese com os dois reconhecedores.
